"""Scores SpliceVI's predicted PSI at known splicing switches across the cell groups of the AB TEST cells (Figure 2a-b).

Each ATSE of evaluation.known_switches is scored by one inclusion junction and decoded with its ATSE fold hidden from
the encoder, so the prediction never sees the cell's own reads on that ATSE. A cell group is the cell_ontology_class
without its cluster number.

Per cell (cells with at least min_reads_per_cell reads on the ATSE), for four predictors (the decoder, the TRAIN
pseudobulk of the cell group, the TRAIN pseudobulk of the tissue | cell type, the TRAIN population PSI): the mean
absolute error, r of (predicted - population PSI) with (observed - population PSI), and the within-group r of
(predicted - its group mean) with (observed - the leave-one-out TEST group mean), for all cells and by group size.

Across cell groups, in random halves of the TEST animals: for each group with enough observing cells in both halves,
the decoder's read-weighted mean and the raw read-pooled PSI of half A are compared with the read-pooled PSI of half B
(r across groups after centering, sign agreement over group pairs, and mean absolute error).

Inputs: a saved SpliceVI model and the AB TRAIN and TEST MuData. Outputs in out_dir, for replicate <rep>:
    switch_percell_rep<rep>.tsv            the per-cell measures
    s111_subclass_rep<rep>.tsv           the across-group measures per split (Figure 2a)
    s111_subclass_values_rep<rep>.tsv    the group values per split: decoder (dec), raw half A (raw), half B (truth)
    s111_cells_rep<rep>.npz              per cell: decoded PSI, reads, predictors, group, animal and joint latent
    run_info_score_switches_rep<rep>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/known_switches/score_switches.py --model_dir <AB replicate> --replicate 1 \\
        --test_mdata <AB test .h5mu> --train_mdata <AB train .h5mu> --out_dir <dir>
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_layer
from common.celltypes import tissue_cell_types
from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import (decode_with_folds_hidden, junction_folds, load_splicevi,
                                    read_model_mudata)
from evaluate.known_switches.switches import OPTIONS, atse_table, cell_groups, donor_halves, qualifying_groups

TAG = "KNOWN SWITCHES"
SETTINGS = setting("evaluation.known_switches")
PREDICTORS = ["decoder", "TRAIN subclass pseudobulk", "TRAIN tissue-cell-type pseudobulk", "population psi"]


def size_bin(group_size: int, settings) -> str:
    """The size bin of a cell group from its number of TRAIN + TEST cells."""
    small, large = settings["size_bins"]
    if group_size < small:
        return f"< {small} cells"
    return f"{small}-{large:,} cells" if group_size <= large else f"> {large:,} cells"


def read_train(train_mdata: str, junctions) -> dict:
    """TRAIN reads of the scored junctions and their ATSEs, the TRAIN cell table and the junction table."""
    with h5py.File(train_mdata, "r") as handle:
        junction_reads = read_layer(handle, "cell_by_junction_matrix")
        atse_reads = read_layer(handle, "cell_by_cluster_matrix")
        obs, var = read_elem(handle["obs"]), read_elem(handle["mod"]["splicing"]["var"])

    # The scored junctions' columns
    column_of = {junction: i for i, junction in enumerate(var.index.astype(str))}
    columns = np.array([column_of[junction] for junction in junctions])

    return dict(obs=obs,
                columns=columns,
                junction_reads=junction_reads[:, columns].toarray(),
                atse_reads=atse_reads[:, columns].toarray())


def pseudobulk(train_reads, train_atse_reads, train_labels, test_labels, population_psi) -> np.ndarray:
    """Per TEST cell: the read-pooled TRAIN PSI of its label, or the population PSI where the label has no TRAIN
    reads."""
    # Read-pooled TRAIN PSI per label
    pooled_reads = pd.DataFrame(train_reads).groupby(train_labels).sum()
    pooled_atse_reads = pd.DataFrame(train_atse_reads).groupby(train_labels).sum()
    pooled = (pooled_reads / pooled_atse_reads.where(pooled_atse_reads > 0)).reindex(np.unique(test_labels))

    # Each TEST cell takes its label's value, else the population PSI
    out = np.zeros((len(test_labels), train_reads.shape[1]))
    for i, label in enumerate(test_labels):
        out[i] = pooled.loc[label].values if label in pooled.index else np.full(train_reads.shape[1], np.nan)
    return np.where(np.isfinite(out), out, population_psi[None, :])


def leave_one_out_group_psi(junction_reads, atse_reads, groups, observing) -> np.ndarray:
    """For each observing cell: the read-pooled PSI of the other observing TEST cells of its group (NaN if none)."""
    # Reads of the cell's group, minus its own
    group_reads = pd.Series(junction_reads[observing]).groupby(groups[observing]).transform("sum").values
    group_atse_reads = pd.Series(atse_reads[observing]).groupby(groups[observing]).transform("sum").values
    others_atse_reads = group_atse_reads - atse_reads[observing]
    has_others = others_atse_reads > 0

    # PSI of the other cells, where there are any
    values = np.full(observing.sum(), np.nan)
    values[has_others] = ((group_reads - junction_reads[observing])
                          / np.where(has_others, others_atse_reads, 1))[has_others]

    out = np.full(len(junction_reads), np.nan)
    out[observing] = values
    return out


def per_cell_measures(atse, data, predictors: dict, settings) -> list:
    """The per-cell rows of one ATSE (column e of the TEST reads): MAE, centered r and within-group r per predictor and
    size bin."""
    e, junction_reads, atse_reads = (atse["index"],
                                     data["junction_reads"],
                                     data["atse_reads"])
    groups, population_psi = data["groups"], data["population_psi"][atse["index"]]

    # Cells with enough reads, their observed PSI, and the PSI of the other cells of their group
    observing = atse_reads[:, e] >= settings["min_reads_per_cell"]
    observed = junction_reads[:, e] / np.maximum(atse_reads[:, e], 1e-12)
    leave_one_out = leave_one_out_group_psi(junction_reads[:, e], atse_reads[:, e], groups, observing)

    # Each cell's group size bin
    bins = np.array([size_bin(data["group_sizes"].get(group, 0), settings) for group in groups])
    small, large = settings["size_bins"]
    min_cells = settings["min_cells_per_correlation"]

    rows = []
    for name, predicted in predictors.items():
        # Departure of the prediction from its own group mean, for the within-group r
        own_mean = pd.Series(predicted[observing]).groupby(groups[observing]).transform("mean").values
        within = np.full(len(predicted), np.nan)
        within[observing] = predicted[observing] - own_mean

        for size in ("all", f"< {small} cells", f"{small}-{large:,} cells", f"> {large:,} cells"):
            cells = observing & ((bins == size) if size != "all" else True)
            with_others = cells & np.isfinite(leave_one_out)

            # r of the departures from the population PSI
            r_centred = (float(np.corrcoef(predicted[cells] - population_psi, observed[cells] - population_psi)[0, 1])
                         if cells.sum() >= min_cells and np.std(predicted[cells]) > 0 else np.nan)

            # r of the departures from the cell's own group (prediction) and from the other cells (observed)
            observed_departure = observed[with_others] - leave_one_out[with_others]
            r_within = (float(np.corrcoef(within[with_others], observed_departure)[0, 1])
                        if with_others.sum() >= min_cells and np.std(within[with_others]) > 0 else np.nan)

            rows.append(dict(rep=data["replicate"],
                             set=atse["set"],
                             event=atse["name"],
                             predictor=name,
                             size_bin=size,
                             n_cells=int(cells.sum()),
                             mae=float(np.abs(predicted[cells] - observed[cells]).mean()) if cells.sum() else np.nan,
                             r_centred=r_centred,
                             r_within_subclass=r_within))
    return rows


def sign_agreement(predicted: pd.Series, truth: pd.Series, min_difference: float):
    """Share of group pairs whose half-B difference is at least min_difference where the prediction has the same sign,
    and the number of such pairs."""
    agree, total = 0, 0
    for i in range(len(predicted)):
        for k in range(i + 1, len(predicted)):
            truth_difference = truth.iloc[i] - truth.iloc[k]
            if abs(truth_difference) < min_difference:
                continue
            total += 1
            agree += int(np.sign(predicted.iloc[i] - predicted.iloc[k]) == np.sign(truth_difference))
    return (agree / total if total else np.nan), total


def across_group_measures(atse, data, halves, settings):
    """The group values and the across-group rows of one ATSE, one per split and method (decoder, raw half A)."""
    e, junction_reads, atse_reads = (atse["index"],
                                     data["junction_reads"],
                                     data["atse_reads"])
    groups, decoded = data["groups"], data["decoded"]
    small = settings["size_bins"][0]
    value_rows, measure_rows = [], []

    for split, half_a_animals in enumerate(halves):
        # Group values: decoder read-weighted over half A, raw read-pooled half A, truth read-pooled half B
        in_half_a = np.isin(data["mice"], list(half_a_animals))
        rows = []
        for group, half_a, half_b in qualifying_groups(groups, in_half_a, atse_reads[:, e] > 0,
                                                       settings["min_cells_per_half"]):
            rows.append(dict(sub=group,
                             bin=size_bin(data["group_sizes"].get(group, 0), settings),
                             dec=(atse_reads[half_a, e] * decoded[half_a, e]).sum() / atse_reads[half_a, e].sum(),
                             raw=junction_reads[half_a, e].sum() / atse_reads[half_a, e].sum(),
                             truth=junction_reads[half_b, e].sum() / atse_reads[half_b, e].sum()))

        values = pd.DataFrame(rows)
        value_rows += [dict(rep=data["replicate"], set=atse["set"], event=atse["name"], split=split, **row)
                       for row in rows]
        if len(values) < settings["min_groups"]:
            continue

        # Centered r across groups, sign agreement and MAE against half B, for each method
        rare = values[values.bin == f"< {small} cells"]
        for column, method in (("dec", "decoder"), ("raw", "raw half-A pseudobulk")):
            x, y = (values[column] - values[column].mean(),
                    values.truth - values.truth.mean())
            r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else np.nan
            agreement, n_pairs = sign_agreement(values[column], values.truth, settings["min_sign_difference"])
            measure_rows.append(dict(
                rep=data["replicate"],
                set=atse["set"],
                event=atse["name"],
                split=split,
                method=method,
                n_subclasses=len(values),
                n_rare=len(rare),
                r_across_subclasses=r,
                sign_agreement=agreement,
                n_pairs=n_pairs,
                mae_vs_halfB=float(np.abs(values[column] - values.truth).mean()),
                mae_vs_halfB_rare=float(np.abs(rare[column] - rare.truth).mean()) if len(rare) else np.nan))
    return value_rows, measure_rows


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", required=True, help="saved SpliceVI model (an AB replicate)")
    parser.add_argument("--replicate", type=int, required=True, help="replicate number, used in the output names")
    parser.add_argument("--test_mdata", required=True, help="AB TEST MuData (.h5mu)")
    parser.add_argument("--train_mdata", required=True, help="AB TRAIN MuData (.h5mu)")
    parser.add_argument("--out_dir", required=True)
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.known_switches")
    return parser.parse_args()


def read_test_data(arguments, atses: pd.DataFrame) -> dict:
    """TEST and TRAIN reads of the scored junctions, cell groups, animals, group sizes and the TRAIN predictors."""
    train = read_train(arguments.train_mdata, atses.junction.values)
    mdata = read_model_mudata(arguments.test_mdata)
    splicing = mdata["splicing"]
    columns = train["columns"]

    # Cell groups and tissue cell types of both splits
    train_groups, test_groups = cell_groups(train["obs"]), cell_groups(mdata.obs)
    train_types, test_types = tissue_cell_types(train["obs"]), tissue_cell_types(mdata.obs)

    # TRAIN population PSI of each scored junction
    population_psi = train["junction_reads"].sum(0) / np.maximum(train["atse_reads"].sum(0), 1e-12)
    log(TAG, f"{mdata.n_obs:,} TEST cells, {len(np.unique(test_groups))} cell groups")

    return dict(
        mdata=mdata,
        columns=columns,
        replicate=arguments.replicate,
        groups=test_groups,
        types=test_types,
        mice=mdata.obs["mouse.id"].astype(str).values,
        population_psi=population_psi,
        group_sizes=pd.Series(np.concatenate([train_groups, test_groups])).value_counts(),
        junction_reads=sp.csr_matrix(splicing.layers["cell_by_junction_matrix"])[:, columns].toarray(),
        atse_reads=sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"])[:, columns].toarray(),
        group_pseudobulk=pseudobulk(train["junction_reads"], train["atse_reads"], train_groups, test_groups,
                                    population_psi),
        type_pseudobulk=pseudobulk(train["junction_reads"], train["atse_reads"], train_types, test_types,
                                   population_psi))


def write_outputs(out_dir: str, data: dict, atses: pd.DataFrame, latent, rows: dict) -> None:
    """The per-cell file and the three tables of one replicate."""
    replicate, mdata = data["replicate"], data["mdata"]

    # The per-cell file (the original array names)
    np.savez_compressed(
        f"{out_dir}/s111_cells_rep{replicate}.npz",
        DEC=data["decoded"].astype(np.float32),
        K=data["junction_reads"].astype(np.float32),
        N=data["atse_reads"].astype(np.float32),
        PB_sub=data["group_pseudobulk"].astype(np.float32),
        PB_typ=data["type_pseudobulk"].astype(np.float32),
        pbar=data["population_psi"],
        sub=data["groups"],
        typ=data["types"],
        mouse=data["mice"],
        cells=mdata.obs_names.values.astype(str),
        ZJ=latent.astype(np.float32),
        events=np.array(atses.name.tolist()),
        sets=np.array(atses.set.tolist()),
        size_sub=np.array([data["group_sizes"].get(group, 0) for group in data["groups"]]))

    # The three tables, and a short summary in the log
    pd.DataFrame(rows["values"]).to_csv(f"{out_dir}/s111_subclass_values_rep{replicate}.tsv", sep="\t", index=False)
    per_cell, across = pd.DataFrame(rows["per_cell"]), pd.DataFrame(rows["across"])
    per_cell.to_csv(f"{out_dir}/switch_percell_rep{replicate}.tsv", sep="\t", index=False)
    across.to_csv(f"{out_dir}/s111_subclass_rep{replicate}.tsv", sep="\t", index=False)
    log(TAG, "MAE per cell:\n" + per_cell[per_cell.size_bin == "all"].pivot_table(
        index=["set", "event"], columns="predictor", values="mae").round(3).to_string())
    log(TAG, "across groups, medians over splits:\n" + across.groupby(["set", "event", "method"])[
        ["r_across_subclasses", "sign_agreement", "mae_vs_halfB", "mae_vs_halfB_rare"]].median().round(3).to_string())


def main():
    """Reads the data, decodes the scored junctions, computes the measures and writes the outputs."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_score_switches_rep{arguments.replicate}.json", settings=settings,
                     splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))
    atses = atse_table(settings)

    # Reads, cell groups and the TRAIN predictors
    data = read_test_data(arguments, atses)

    # Decoded PSI of the scored junctions, each with its ATSE fold hidden
    import torch
    mdata = data["mdata"]
    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    data["decoded"] = decode_with_folds_hidden(model, mdata, data["columns"],
                                               junction_folds(mdata["splicing"].var, **settings["atse_folds"]),
                                               settings["decode_batch"], TAG)

    # Per-cell and across-group measures for every ATSE
    halves = donor_halves(data["mice"], settings)
    rows = dict(per_cell=[], values=[], across=[])
    for index, atse in enumerate(atses.to_dict("records")):
        atse["index"] = index
        predictors = dict(zip(PREDICTORS, (data["decoded"][:, index],
                                           data["group_pseudobulk"][:, index],
                                           data["type_pseudobulk"][:, index],
                                           np.full(mdata.n_obs, data["population_psi"][index]))))
        rows["per_cell"] += per_cell_measures(atse, data, predictors, settings)
        value_rows, measure_rows = across_group_measures(atse, data, halves, settings)
        rows["values"] += value_rows
        rows["across"] += measure_rows
        log(TAG, f"{atse['name']}: done")

    # The joint latent space of the TEST cells (posterior mean), kept with the per-cell values
    with torch.no_grad():
        latent = np.asarray(model.get_latent_representation(adata=mdata, modality="joint", give_mean=True,
                                                            batch_size=None))
    write_outputs(arguments.out_dir, data, atses, latent, rows)
    log(TAG, "done")


if __name__ == "__main__":
    main()

"""Scores how well SpliceVI predicts the splicing of a tissue-cell type population it never saw in training (Figure 2c),
for one held-out population and one training seed (TMS).

The model trained without the population decodes the population's TEST cells, with every ATSE's fold hidden from the
encoder, and its read-weighted mean per junction is compared with the population's read-pooled TEST PSI. A junction
is scored when its ATSE has at least min_test_reads TEST reads in the population. The comparators are TRAIN
pseudobulks of other populations:
    the nearest population in the held-out model's expression latent space
    the nearest population in the matched scVI model's latent space
    the populations of the same broad cell type in other tissues, together
    the related population named in advance
Scored beside them are the population PSI of the TRAIN cells without the population, the population's own TRAIN
pseudobulk (oracle) and the model trained with the population (type seen).

The score is r of (predicted - p_bar) with (observed - p_bar) across junctions, p_bar = the population PSI without the
held-out population. It is computed for all scored junctions, by TEST-read group and per observed entry, and again
without the junctions whose TRAIN reads all come from the held-out population. SpliceVI minus each comparator has a
95% interval from resampling ATSEs and one from resampling the population's TEST cells.

Inputs: the model trained without the population, the TMS model trained with it (same seed), the TMS scVI model, and
the TMS TRAIN and TEST MuData. Outputs in out_dir/rep<seed>/:
    loco_<key>.tsv          one row per junction set and predictor, then the differences with their intervals
    loco_<key>_meta.tsv     the nearest populations, the junctions with held-out-only TRAIN reads, the model check
    run_info_score_held_out_<key>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/held_out_populations/score_held_out.py --population spleenB --seed 1 \\
        --model_dir <model without the population> --full_model_dir <TMS replicate 1> --scvi_dir <TMS scVI> \\
        --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.scvi_models import scvi_expression_latent, scvi_setup
from common.splicevi_models import (decode_with_folds_hidden, junction_folds, load_splicevi, read_model_mudata,
                                    register_mudata)
from evaluate.held_out_populations.populations import (CELL_DIFFERENCE_PREFIX, COMPARATOR_PREFIXES, DECODER,
                                                       DIFFERENCE_PREFIX, FULL_DECODER, ORACLE, POPULATION_PSI,
                                                       SCORING_OPTIONS, atse_bootstrap_samples, atse_sums,
                                                       bootstrap_r, cell_bootstrap, entry_values, pseudobulk_of,
                                                       r_of_sums, read_groups, read_held_out_entries,
                                                       read_train_pseudobulks, read_weighted_mean,
                                                       same_cell_type_elsewhere, scored_junctions)

TAG = "HELD-OUT POPULATIONS"
SETTINGS = setting("evaluation.held_out_populations")


def decode_held_out(model_dir: str, mdata, entries: dict, settings, with_latent: bool) -> dict:
    """A SpliceVI model's decoded PSI at the population's observed TEST entries (every ATSE's fold hidden) and its
    population PSI, and with with_latent the model and the expression latent of the population's TEST cells."""
    import torch
    model = load_splicevi(model_dir, mdata, setting("evaluation.splicevi_setup"), setting("evaluation.splicevi_load"))

    # Decode every junction of the population's TEST cells, each with its ATSE's fold hidden
    n_junctions = mdata["splicing"].n_vars
    folds = junction_folds(mdata["splicing"].var, **settings["atse_folds"])
    decoded = decode_with_folds_hidden(model, mdata, np.arange(n_junctions), folds, settings["decode_batch"], TAG,
                                       cells=entries["cells"])

    # The decoded PSI at the observed entries, and the model's population PSI
    result = dict(values=entry_values(decoded, entries),
                  population_psi=model.module.z_encoder_splicing.pop_psi.detach().cpu().numpy().astype(np.float64))

    # Optionally the model and the population's expression latent
    if with_latent:
        with torch.no_grad():
            result["latent"] = np.asarray(model.get_latent_representation(adata=mdata, indices=entries["cells"],
                                                                          modality="expression"))
        result["model"] = model
    return result


def nearest_population(train: dict, train_cells, train_latent, held_out_latent, population: str):
    """The population (other than the held-out one) whose TRAIN centroid is closest to the held-out population's TEST
    centroid, and the five closest with their distances."""
    centroid = held_out_latent.mean(0)
    type_of_cell = train["type_of_cell"][train_cells]

    # Distance from the held-out centroid to every other population's TRAIN centroid
    best, best_distance, distances = None, np.inf, {}
    for index in np.unique(type_of_cell):
        name = train["types"][index]
        if name == population:
            continue
        distance = float(np.linalg.norm(train_latent[type_of_cell == index].mean(0) - centroid))
        distances[name] = distance
        if distance < best_distance:
            best, best_distance = name, distance
    return best, sorted(distances.items(), key=lambda item: item[1])[:5]


def nearest_populations(arguments, train: dict, held_out: dict, population: str, settings) -> dict:
    """The nearest population in the held-out model's expression latent (its TRAIN cells of the other populations)
    and in the scVI model's (all TRAIN cells), each with the five closest."""
    import torch

    # The held-out model's expression latent of the TRAIN cells it kept
    train_mdata = register_mudata(held_out["model"], read_model_mudata(arguments.train_mdata),
                                  setting("evaluation.splicevi_setup"))
    train_cells = np.flatnonzero(train["kept"])
    with torch.no_grad():
        train_latent = np.asarray(held_out["model"].get_latent_representation(adata=train_mdata, indices=train_cells,
                                                                              modality="expression"))
    del train_mdata

    # The nearest population in that latent
    splicevi, top_splicevi = nearest_population(train, train_cells, train_latent, held_out["latent"], population)
    log(TAG, f"nearest (held-out model's expression latent): {top_splicevi}")

    # The same in the matched scVI model's latent (all TRAIN cells)
    scvi_train = scvi_expression_latent(arguments.scvi_dir, arguments.train_mdata, scvi_setup("tms"))
    scvi_held_out = scvi_expression_latent(arguments.scvi_dir, arguments.test_mdata, scvi_setup("tms"),
                                           held_out["cells"])
    scvi, top_scvi = nearest_population(train, np.arange(len(train["labels"])), scvi_train, scvi_held_out, population)
    log(TAG, f"nearest (matched scVI): {top_scvi}")
    return dict(splicevi=splicevi, scvi=scvi, top_splicevi=top_splicevi, top_scvi=top_scvi)


def predictors(train: dict, entries: dict, decoders: dict, nearest: dict, population: str, named_relative) -> dict:
    """{predictor name: (prediction per junction, prediction per observed entry or None)}, in the order of the
    output table. Only the decoders have per-entry values of their own."""
    # The decoders: per junction (read-weighted mean over entries) and per entry
    table = {name: (read_weighted_mean(entries, values), values) for name, values in decoders.items()}

    # The comparators: TRAIN pseudobulks of related populations, the population PSI and the oracle
    relatives = same_cell_type_elsewhere(train, population)
    pseudobulks = [
        (f"nearest type, LOCO expression latent ({nearest['splicevi']})", pseudobulk_of(train, [nearest["splicevi"]])),
        (f"nearest type, matched scVI ({nearest['scvi']})", pseudobulk_of(train, [nearest["scvi"]])),
        (f"sibling pool: same broad type, other tissues ({len(relatives)} types)", pseudobulk_of(train, relatives)),
        (POPULATION_PSI, train["population_psi"]),
        (ORACLE, pseudobulk_of(train, [population]))]
    if named_relative:
        pseudobulks.append((f"named sibling ({named_relative})", pseudobulk_of(train, [named_relative])))

    # Comparators have one value per junction only
    for name, profile in pseudobulks:
        table[name] = (profile, None)
    return table


def score_rows(train: dict, entries: dict, table: dict, population: str, settings) -> list:
    """The output rows: r per predictor and junction set, then SpliceVI minus each comparator with its ATSE-bootstrap
    interval, then the cell-bootstrap differences and the number of junctions per TEST-read group."""
    population_psi = train["population_psi"]
    scored = scored_junctions(entries, settings)
    groups = read_groups(entries, scored, settings)
    resamples = atse_bootstrap_samples(entries, scored, settings)
    columns = entries["columns"]
    rows = []

    # r of every predictor, for all scored junctions and without the held-out-only ones, then the differences
    for junction_set, junctions in (("all junctions", scored),
                                    ("excluding held-out-only junctions", scored & ~train["held_out_only"])):
        sums = {}
        for name, (by_junction, by_entry) in table.items():
            # r over junctions (ATSE sums), and r over the observed entries
            sums[name] = atse_sums(entries, population_psi, by_junction, junctions)
            per_entry = by_entry if by_entry is not None else by_junction[columns]
            used = junctions[columns] & np.isfinite(per_entry)
            row = dict(heldout=population,
                       junctions=junction_set,
                       predictor=name,
                       n_junctions=int(junctions.sum()),
                       r_junction=r_of_sums(sums[name]),
                       r_percell_entries=float(np.corrcoef(entries["psi"][used] - population_psi[columns[used]],
                                                           per_entry[used] - population_psi[columns[used]])[0, 1]),
                       n_entries=int(used.sum()))

            # r within each TEST-read group
            for group in range(settings["read_groups"]):
                row[f"r_fifth{group + 1}"] = r_of_sums(atse_sums(entries, population_psi, by_junction,
                                                                 junctions & (groups == group)))
            rows.append(row)

        # SpliceVI minus each comparator, with its ATSE-bootstrap interval
        for comparator in [name for name in table if name.startswith(COMPARATOR_PREFIXES)]:
            differences = np.array([r_of_sums(sums[DECODER][sample]) - r_of_sums(sums[comparator][sample])
                                    for sample in resamples])
            rows.append(dict(heldout=population,
                             junctions=junction_set,
                             predictor=DIFFERENCE_PREFIX + comparator,
                             r_junction=r_of_sums(sums[DECODER]) - r_of_sums(sums[comparator]),
                             ci_lo=float(np.nanpercentile(differences, 2.5)),
                             ci_hi=float(np.nanpercentile(differences, 97.5))))

    # Cell bootstrap: the population's TEST cells resampled, the observed PSI and the decoders' means recomputed
    by_resample = pd.DataFrame([{name: bootstrap_r(entries, population_psi, by_junction, by_entry, resample)
                                 for name, (by_junction, by_entry) in table.items()}
                                for resample in cell_bootstrap(entries, settings)])
    n_cells = len(np.unique(entries["rows"]))
    for comparator in [name for name in table if name not in (DECODER, POPULATION_PSI)]:
        differences = by_resample[DECODER] - by_resample[comparator]
        rows.append(dict(heldout=population,
                         junctions="all junctions",
                         predictor=CELL_DIFFERENCE_PREFIX + comparator,
                         r_junction=float(differences.mean()),
                         ci_lo=float(np.nanpercentile(differences, 2.5)),
                         ci_hi=float(np.nanpercentile(differences, 97.5)),
                         n_entries=n_cells))

    # The number of junctions per TEST-read group
    per_group = pd.Series(groups[scored]).value_counts().sort_index()
    log(TAG, f"cells {n_cells}, junctions per TEST-read group {per_group.to_dict()}")
    rows.append(dict(heldout=population,
                     junctions="n per fifth",
                     predictor="junctions per TEST-read fifth",
                     r_junction=np.nan,
                     n_junctions=int(scored.sum()),
                     n_entries=n_cells,
                     **{f"r_fifth{group + 1}": float(count) for group, count in per_group.items()}))
    return rows


def write_meta(path: str, train: dict, entries: dict, nearest: dict, check: dict, population: str, settings) -> None:
    """The nearest populations, the junctions whose TRAIN reads all come from the population, and the model check."""
    scored = scored_junctions(entries, settings)
    pd.DataFrame([dict(heldout=population,
                       near_loco=nearest["splicevi"],
                       near_scvi=nearest["scvi"],
                       top5_loco=str(nearest["top_splicevi"]),
                       top5_scvi=str(nearest["top_scvi"]),
                       n_orphan_junctions=int(train["held_out_only"].sum()),
                       n_orphan_in_scored=int((train["held_out_only"] & scored).sum()),
                       n_test_cells=len(entries["cells"]),
                       **check)]).to_csv(path, sep="\t", index=False)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--population", required=True, choices=list(SETTINGS["populations"]),
                        help="key of the held-out population (evaluation.held_out_populations.populations)")
    parser.add_argument("--seed", type=int, required=True, choices=SETTINGS["seeds"], help="training seed")
    parser.add_argument("--model_dir", required=True, help="the SpliceVI model trained without the population")
    parser.add_argument("--full_model_dir", required=True, help="the TMS SpliceVI model of the same seed")
    parser.add_argument("--scvi_dir", required=True, help="the TMS scVI model")
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--out_dir", required=True, help="the evaluation's folder (writes into rep<seed>/)")
    add_setting_options(parser, SETTINGS, SCORING_OPTIONS, "evaluation.held_out_populations")
    return parser.parse_args()


def main():
    """Reads the data, decodes with both models, finds the nearest populations, scores and writes the tables."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, SCORING_OPTIONS, arguments)
    key = arguments.population
    population = settings["populations"][key]["population"]
    out_dir = os.path.join(arguments.out_dir, f"rep{arguments.seed}")
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_score_held_out_{key}.json", settings=settings,
                     splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # TRAIN pseudobulks, and the population's TEST entries
    train = read_train_pseudobulks(arguments.train_mdata, population)
    log(TAG, f"{population}: {(~train['kept']).sum()} TRAIN cells held out of {len(train['labels'])}")
    mdata = read_model_mudata(arguments.test_mdata)
    entries = read_held_out_entries(mdata, population)
    log(TAG, f"TEST cells of the held-out population: {len(entries['cells'])}")

    # The model trained without the population. Its population PSI must be the TRAIN PSI without the population.
    held_out = decode_held_out(arguments.model_dir, mdata, entries, settings, with_latent=True)
    held_out["cells"] = entries["cells"]
    check = dict(pop_psi_vs_reduced_maxdiff=float(np.abs(held_out["population_psi"] - train["population_psi"]).max()),
                 pop_psi_vs_full_maxdiff=float(np.abs(held_out["population_psi"]
                                                      - train["full_population_psi"]).max()))
    log(TAG, f"population PSI check: {check}")

    # The nearest populations in the held-out model's and scVI's expression latents
    nearest = nearest_populations(arguments, train, held_out, population, settings)
    del held_out["model"]

    # The model trained with the population, then the scores and the tables
    full = decode_held_out(arguments.full_model_dir, mdata, entries, settings, with_latent=False)
    table = predictors(train, entries, {DECODER: held_out["values"], FULL_DECODER: full["values"]}, nearest,
                       population, settings["populations"][key]["named_relative"])
    scores = pd.DataFrame(score_rows(train, entries, table, population, settings))
    scores.to_csv(f"{out_dir}/loco_{key}.tsv", sep="\t", index=False)
    write_meta(f"{out_dir}/loco_{key}_meta.tsv", train, entries, nearest, check, population, settings)
    log(TAG, "\n" + scores[["junctions", "predictor", "r_junction", "r_percell_entries", "ci_lo", "ci_hi"]]
        .round(4).to_string())
    log(TAG, "done")


if __name__ == "__main__":
    main()

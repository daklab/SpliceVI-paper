#!/usr/bin/env python3
"""Whether the PSI prior reduces real differences between cell types (PSI prior supplementary figure, panel c), for
one setting and PSI prior strength (kappa).

Per cell type and junction, SpliceVI's prediction is the mean decoded PSI over the type's TEST cells with no reads on
the junction's ATSE, and the truth is the read-weighted PSI (sum of junction reads / sum of ATSE reads) of the type's
TEST cells with reads: two disjoint sets of cells. Cell types need at least min_type_cells TEST cells, and a (type,
junction) needs at least min_predicted_cells cells without reads and min_truth_reads reads in the others. The measures
are r, the mean absolute error and the between-type r (prediction and truth both centered on their mean over types per
junction), on all junctions and on the top decile of between-type variance of the TRAIN pseudobulk (types with at least
train_min_reads ATSE reads, junctions with at least train_min_types such types). The 95% intervals resample animals.

In the thinned setting (ABthin), "with reads" and "without reads" refer to the thinned counts, and the truth uses the
full-depth reads of the cells that have thinned reads.

Inputs: the setting's TEST file, the TRAIN file (cell table), the TRAIN junction reads and junction table of the
count matrices export_latents.py writes (--model_kind counts: <atlas>_TRAIN_counts.npz, <atlas>_var.tsv).
Outputs in out_dir/shrinkage/ (the original folder name):
    <setting>_k<kappa>.tsv                  the measures, with the job's own intervals
                                            (summarize.py between_type_differences recomputes them on a fixed set of
                                            junctions)
    <setting>_k<kappa>_accumulators.npz     the per (animal, type) sums, for summarize.py between_type_differences

Usage:
    export PYTHONPATH=$PWD
    python evaluate/psi_prior/between_type_differences.py --setting TMS --kappa 0 --model_dir <model> \\
        --test_mdata <test .h5mu> --train_mdata <train .h5mu> --counts_dir <export_latents.py counts folder> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.arrays import read_h5mu_element
from common.celltypes import tissue_cell_types
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import read_model_mudata
from evaluate.psi_prior.psi_prior import SETTING_ATLAS, SETTINGS, apply_setting, setting_model

TAG = "BETWEEN-TYPE DIFFERENCES"


def accumulate(model, mdata, full_reads: dict, selection_atse_reads, cell_type, cell_animal, settings) -> dict:
    """Per (animal, type) combination: the sum of decoded PSI over cells without reads (PS) and their number (PC), and
    the junction (TK) and ATSE (TN) reads of the cells with reads, with the combinations' animal (cm) and type (ct)."""
    rule = settings["between_type_differences"]
    n_junctions = full_reads["junctions"].shape[1]

    # The (animal, type) combinations of the cells of kept types, and empty sums for each
    combinations = sorted({(cell_animal[c], cell_type[c]) for c in range(len(cell_type)) if cell_type[c] >= 0})
    index = {key: i for i, key in enumerate(combinations)}
    sums = {name: np.zeros((len(combinations), n_junctions), np.float32) for name in ("PS", "PC", "TK", "TN")}

    cells = np.flatnonzero(cell_type >= 0)
    junction_names = np.asarray(mdata["splicing"].var_names)
    for start in range(0, len(cells), rule["cell_batch"]):
        batch = cells[start:start + rule["cell_batch"]]

        # The model's PSI for the batch, and which (cell, junction) entries have reads
        predicted = model.get_normalized_splicing(adata=mdata, indices=batch, return_numpy=False)[junction_names] \
            .to_numpy(np.float32)
        seen = selection_atse_reads[batch].toarray() > 0
        junctions, atses = full_reads["junctions"][batch].toarray(), full_reads["atses"][batch].toarray()

        # A matrix summing the batch's cells into their combinations
        rows = np.array([index[(cell_animal[c], cell_type[c])] for c in batch])
        to_combination = sp.csr_matrix((np.ones(len(batch)), (rows, np.arange(len(batch)))),
                                       shape=(len(combinations), len(batch)))

        # Predictions where there are no reads, reads where there are
        sums["PS"] += to_combination @ np.where(~seen, predicted, 0)
        sums["PC"] += to_combination @ (~seen).astype(np.float32)
        sums["TK"] += to_combination @ np.where(seen, junctions, 0)
        sums["TN"] += to_combination @ np.where(seen, atses, 0)
        log(TAG, f"{start + len(batch)} / {len(cells)} cells")

    # Each combination's animal and type
    sums["cm"] = np.array([key[0] for key in combinations])
    sums["ct"] = np.array([key[1] for key in combinations])
    return sums


def high_variance_junctions(train_mdata: str, counts_dir: str, atlas: str, junction_names, settings) -> np.ndarray:
    """The junctions in the top decile of between-type variance of the TRAIN pseudobulk PSI (types with enough ATSE
    reads, junctions with enough such types)."""
    rule = settings["between_type_differences"]

    # The TRAIN cells' types and junction reads
    train_types = tissue_cell_types(read_h5mu_element(train_mdata, "obs"))
    train_reads = sp.load_npz(os.path.join(counts_dir, f"{atlas}_TRAIN_counts.npz")).tocsr()
    var = pd.read_csv(os.path.join(counts_dir, f"{atlas}_var.tsv"), sep="\t")

    assert np.array_equal(var.iloc[:, 0].astype(str).values, junction_names), "the counts' junctions differ"

    # Junction -> ATSE membership, and cell -> type summing
    n_junctions = len(junction_names)
    atse_codes = var.event_id.astype("category").cat.codes.values
    membership = sp.csr_matrix((np.ones(n_junctions), (np.arange(n_junctions), atse_codes)),
                               shape=(n_junctions, atse_codes.max() + 1))
    types, type_of_cell = np.unique(train_types, return_inverse=True)
    by_type = sp.csr_matrix((np.ones(len(type_of_cell)), (type_of_cell, np.arange(len(type_of_cell)))),
                            shape=(len(types), len(type_of_cell)))

    # Pseudobulk PSI per type, where the type has enough ATSE reads
    junction_sums = (by_type @ train_reads).toarray()
    atse_sums = ((by_type @ train_reads) @ membership @ membership.T).toarray()
    pseudobulk = np.where(atse_sums >= rule["train_min_reads"], junction_sums / np.maximum(atse_sums, 1), np.nan)

    # Variance across types, for junctions with enough types, and its top decile
    n_types = np.isfinite(pseudobulk).sum(0)
    variance = np.where(n_types >= rule["train_min_types"], np.nanvar(pseudobulk, axis=0), np.nan)
    return variance >= np.nanquantile(variance, rule["high_variance_quantile"])


def measures(sums: dict, weights, n_types: int, high_variance, settings) -> dict:
    """r, MAE and between-type r on all junctions and on the high between-type variance ones, with the animals weighted
    by weights (all 1, or a bootstrap draw). The (type, junction) filter is applied to the weighted sums."""
    rule = settings["between_type_differences"]
    n_junctions = sums["PS"].shape[1]

    # The combinations' sums added up per type, each animal weighted
    to_type = sp.csr_matrix((weights[sums["cm"]], (sums["ct"], np.arange(len(sums["cm"])))),
                            shape=(n_types, len(sums["cm"])))
    ps, pc, tk, tn = (np.asarray(to_type @ sums[name], np.float64) for name in ("PS", "PC", "TK", "TN"))

    # Predicted and observed PSI per (type, junction), where both are well enough supported
    kept = (pc >= rule["min_predicted_cells"]) & (tn >= rule["min_truth_reads"])
    predicted = np.divide(ps, pc, out=np.full_like(ps, np.nan), where=kept)
    truth = np.divide(tk, tn, out=np.full_like(ps, np.nan), where=kept)

    # Centered on each junction's mean over types, for the between-type r
    predicted_centered, truth_centered = predicted - np.nanmean(predicted, 0), truth - np.nanmean(truth, 0)

    out = {}
    for name, junctions in (("all", np.ones(n_junctions, bool)), ("high_between_type_variance", high_variance)):
        chosen = kept & junctions[None, :]
        x, y = predicted[chosen], truth[chosen]
        xc, yc = predicted_centered[chosen], truth_centered[chosen]
        finite = np.isfinite(xc) & np.isfinite(yc)
        out[name] = dict(units=int(chosen.sum()),
                         r=np.corrcoef(x, y)[0, 1],
                         mae=np.abs(x - y).mean(),
                         between_type_r=np.corrcoef(xc[finite], yc[finite])[0, 1])
    return out


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--setting", required=True, choices=list(SETTINGS["settings"]))
    parser.add_argument("--kappa", required=True, help="the model's PSI prior strength, as in the file names (0, 0.02)")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--test_mdata", required=True, help="the TEST file of the setting's atlas")
    parser.add_argument("--train_mdata", required=True, help="the TRAIN file of the setting's atlas (cell table)")
    parser.add_argument("--counts_dir", required=True, help="export_latents.py --model_kind counts output folder")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Accumulates the predictions and truths per animal and type, then writes the measures and the sums."""
    arguments = parse_arguments()
    settings, rule = SETTINGS, SETTINGS["between_type_differences"]
    out_dir = os.path.join(arguments.out_dir, "shrinkage")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{arguments.setting}_k{arguments.kappa}"
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_{stem}.json", settings=settings)

    # The full-depth reads, then the setting's cells (thinned in ABthin: its reads say which cells have reads)
    mdata = read_model_mudata(arguments.test_mdata)
    full_reads = {"junctions": sp.csr_matrix(mdata["splicing"].layers["cell_by_junction_matrix"]).astype(np.float64),
                  "atses": sp.csr_matrix(mdata["splicing"].layers["cell_by_cluster_matrix"]).astype(np.float64)}
    apply_setting(mdata, arguments.setting, settings)
    selection = (sp.csr_matrix(mdata["splicing"].layers["cell_by_cluster_matrix"]).astype(np.float64)
                 if settings["settings"][arguments.setting].get("thinned") else full_reads["atses"])

    # Cell types with enough TEST cells, and each cell's animal
    labels = tissue_cell_types(mdata.obs)
    counts = pd.Series(labels).value_counts()
    types = np.array(sorted(counts[counts >= rule["min_type_cells"]].index))
    type_index = {t: i for i, t in enumerate(types)}
    cell_type = np.array([type_index.get(t, -1) for t in labels])
    mice, cell_animal = np.unique(mdata.obs["mouse.id"].astype(str).values, return_inverse=True)

    # The sums per (animal, type), and the high-variance junctions
    model = setting_model(arguments.model_dir, mdata, arguments.setting, settings)
    sums = accumulate(model, mdata, full_reads, selection, cell_type, cell_animal, settings)
    high_variance = high_variance_junctions(arguments.train_mdata, arguments.counts_dir,
                                            SETTING_ATLAS[arguments.setting],
                                            np.asarray(mdata["splicing"].var_names), settings)

    # The measures and their animal-bootstrap intervals
    base = measures(sums, np.ones(len(mice)), len(types), high_variance, settings)
    rng = np.random.default_rng(rule["bootstrap"]["seed"])
    draws = [measures(sums, np.bincount(rng.integers(0, len(mice), len(mice)), minlength=len(mice)).astype(float),
                      len(types), high_variance, settings) for _ in range(rule["bootstrap"]["n"])]

    # One row per subset and measure, with its interval
    rows = []
    for subset in base:
        for metric in ("r", "mae", "between_type_r"):
            values = np.array([draw[subset][metric] for draw in draws])
            rows.append(dict(setting=arguments.setting,
                             kappa=float(arguments.kappa),
                             subset=subset,
                             units=base[subset]["units"],
                             metric=metric,
                             value=base[subset][metric],
                             ci_lo=np.nanpercentile(values, 2.5),
                             ci_hi=np.nanpercentile(values, 97.5)))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{stem}.tsv"), sep="\t", index=False)

    # The sums, for summarize.py
    np.savez_compressed(os.path.join(out_dir, f"{stem}_accumulators.npz"), PS=sums["PS"], PC=sums["PC"],
                        TK=sums["TK"], TN=sums["TN"], cm=sums["cm"], ct=sums["ct"], types=types, mice=mice,
                        hi=high_variance)
    log(TAG, "done")


if __name__ == "__main__":
    main()

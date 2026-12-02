#!/usr/bin/env python3
"""Checks SpliceVI's DS junctions between EasySci cell types against the raw reads of the unseen nuclei.

For each cell-type pair and FDR level, the DS junctions are split into those LeafCutter could and could not test
(LeafCutter run of --leafcutter_pairs_dir, the training nuclei) and compared with the pooled raw dPSI of
--pseudobulk_dir. Junctions enter validation with >= --min_reads ATSE reads in each cell type. Reported per group
(testable, untestable, a depth-matched baseline of junctions SpliceVI did not find, and all junctions): sign
agreement, the share validated at --confirm_delta (raw dPSI at least 0.1 in SpliceVI's direction, columns
"*_confirmed"), agreement across animals, and Pearson r with the pooled and per-animal raw dPSI. n_lc_confirmed counts
the DS junctions LeafCutter also finds. --min_support K keeps only junctions with reads in >= K metacells of both
cell types.

Outputs in --out_dir:
    ds_validation.tsv                  per pair and FDR level
    ds_validation_by_obs.tsv           the same by read support
    ds_junctions_and_baseline.tsv.gz   one row per DS junction and per baseline junction drawn, for every pair and FDR
                                       level (column group: ds_junction or baseline). Baseline junctions are drawn with
                                       replacement, so one can appear more than once. Figure-level measures over
                                       junctions (pooled r, other thresholds) are computed from it.
    ds_calls_fdr0.05.tsv.gz            with --junction_table: one row per DS junction at FDR 0.05, with agreement
                                       across animals

Usage:
    python evaluate/easysci/validate_ds_junctions.py --splicevi_dir <run> --pseudobulk_dir <unseen nuclei pairs> \
        --leafcutter_pairs_dir <training nuclei pairs> --mdata <EasySci training nuclei .h5mu> --out_dir <dir> \
        [--min_support 3 --junction_table]
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

from common.config import setting
from common.leafcutter import (junction_to_intron, leafcutter_significant, read_leafcutter_counts,
                               read_leafcutter_results)
from common.messages import log
from common.run_records import write_run_record
from common.significance import FDR_THRESHOLDS, significant_at_fdr
from common.stats import pearson_r
from evaluate.easysci.baseline import depth_matched_baseline
from evaluate.pseudobulk.raw_effects import pooled_psi_differences
from evaluate.splicevi_de_ds.tables import read_splicevi_ds

TAG = "VALIDATE DS"
# Means over junctions without animal reads are NaN by design: numpy's warnings about them are not shown
warnings.filterwarnings("ignore", category=RuntimeWarning)
DEFAULTS = setting("evaluation.easysci_validation")
OBS_BINS = ([-1, 0, 2, 9, np.inf], ["0", "1-2", "3-9", "10+"])   # metacells with reads in the less-observed cell type
JUNCTION_ROW_COLUMNS = ["junction_id", "gene_name", "intron", "dpsi", "raw_dpsi", "nA", "nB", "n_obs_group1",
                        "n_obs_group2", "checkable", "lc_tested"]
JUNCTION_TABLE_COLUMNS = ["junction_id", "gene_name", "intron", "proba_ds", "dpsi", "est_prob1", "est_prob2",
                          "raw_dpsi", "nA", "nB", "n_obs_group1", "n_obs_group2", "checkable", "lc_tested"]


# ----------------------------------------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------------------------------------

def animal_agreement(mouse_dpsi: pd.DataFrame, junctions: pd.DataFrame) -> np.ndarray:
    """Per junction, the share of animals whose own dPSI has SpliceVI's sign (animals without reads left out)."""
    per_animal = mouse_dpsi.reindex(junctions.intron.values).values
    same_sign = (np.sign(per_animal) == np.sign(junctions.dpsi.values)[:, None]).astype(float)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(np.isnan(per_animal), np.nan, same_sign), axis=1)


def check_junctions(junctions: pd.DataFrame, mouse_dpsi: pd.DataFrame, mouse_mean: pd.Series, confirm_delta: float):
    """The checks over the junctions that enter validation, as a dictionary (NaN values when none does)."""
    entered = junctions[junctions.checkable]
    if not len(entered):
        return dict(n_checkable=0, sign_agree=np.nan, median_abs_raw_dpsi=np.nan, median_mouse_agree=np.nan,
                    r_raw=np.nan, r_mouse=np.nan, confirmed=np.nan)

    return dict(
        n_checkable=len(entered),
        sign_agree=float((np.sign(entered.raw_dpsi) == np.sign(entered.dpsi)).mean()),
        median_abs_raw_dpsi=float(np.nanmedian(np.abs(entered.raw_dpsi))),
        median_mouse_agree=float(np.nanmedian(animal_agreement(mouse_dpsi, entered))),
        r_raw=pearson_r(entered.dpsi.values, entered.raw_dpsi.values),
        r_mouse=pearson_r(entered.dpsi.values, mouse_mean.reindex(entered.intron.values).values),
        confirmed=float((np.sign(entered.dpsi) * entered.raw_dpsi >= confirm_delta).mean()))


# ----------------------------------------------------------------------------------------------------------------------
# One pair
# ----------------------------------------------------------------------------------------------------------------------

def pair_data(ds: pd.DataFrame, pair_dir: str, lc_dir: str, type_a: str, type_b: str, arguments):
    """SpliceVI's table of a pair with the pooled raw effects of the checked reads and LeafCutter testability, the
    per-animal dPSI and its mean over animals, and the introns LeafCutter finds at each FDR level."""
    # SpliceVI's dPSI, and the pooled raw effects of the checked reads
    ds["dpsi"] = ds.est_prob1 - ds.est_prob2
    counts = read_leafcutter_counts(os.path.join(pair_dir, "leafcutter_counts.txt.gz"))
    raw, atse_reads, columns_a, columns_b = pooled_psi_differences(counts, type_a, type_b)

    # Per animal, paired across the two cell types
    psi_a = counts[columns_a].values / atse_reads[columns_a].replace(0, np.nan).values
    psi_b = counts[columns_b].values / atse_reads[columns_b].replace(0, np.nan).values
    mouse_dpsi = pd.DataFrame(psi_a - psi_b, index=counts.index)

    # The raw effects per junction, and whether each enters validation
    ds = ds.join(raw, on="intron")
    ds["checkable"] = (ds.nA >= arguments.min_reads) & (ds.nB >= arguments.min_reads)

    # LeafCutter testability (on the training nuclei for the unseen-nuclei checks)
    results = read_leafcutter_results(lc_dir)
    lc_found = {label: leafcutter_significant(results, level, arguments.delta_psi)
                for label, _, level in FDR_THRESHOLDS}
    ds["lc_tested"] = ds.intron.isin(set(results.index))
    ds["logdepth"] = np.log10(ds.nA.fillna(0) + ds.nB.fillna(0) + 1)
    return ds, mouse_dpsi, mouse_dpsi.mean(axis=1), lc_found


def validate_level(pair, label, level, ds, mouse_dpsi, mouse_mean, lc_found, rng, arguments):
    """The rows of one pair and FDR level: the summary row, the read-support rows, the rows of the DS and baseline
    junctions, and (at FDR 0.05 with --junction_table) the per-junction table."""
    # DS junctions at this level (over all junctions), then the read-supported ones when asked
    significant = significant_at_fdr(ds.proba_ds, level)
    if arguments.min_support > 0:
        supported = (np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= arguments.min_support).values
        found, pool = ds[significant & supported], ds[~significant & ds.checkable.values & supported]
    else:
        supported = np.ones(len(ds), dtype=bool)
        found, pool = ds[significant], ds[~significant & ds.checkable]

    # A depth-matched baseline of junctions SpliceVI did not find
    baseline = depth_matched_baseline(found, pool, rng)
    lc_found_here = lc_found.get(label, set())

    # The summary row: the checks of each group, then the validated shares
    row = dict(pair=pair,
               threshold=label,
               n_called=len(found),
               n_lc_testable=int(found.lc_tested.sum()),
               n_lc_confirmed=int(found.intron.isin(lc_found_here).sum()))
    confirmed = {}
    for group, junctions in (("testable", found[found.lc_tested]),
                             ("untestable", found[~found.lc_tested]),
                             ("baseline", baseline),
                             ("all", ds[supported])):
        checks = check_junctions(junctions, mouse_dpsi, mouse_mean, arguments.confirm_delta)
        confirmed[f"{group}_confirmed"] = checks.pop("confirmed")
        row.update({f"{group}_{name}": value for name, value in checks.items()})
    row["lc_sig_total"] = len(lc_found_here)
    row.update(confirmed)

    # One row per DS junction and per baseline junction drawn
    columns = [c for c in JUNCTION_ROW_COLUMNS if c in found.columns]
    junction_rows = pd.concat([found[columns].assign(group="ds_junction"), baseline[columns].assign(group="baseline")])
    junction_rows.insert(0, "pair", pair)
    junction_rows.insert(1, "threshold", label)
    junction_rows.insert(2, "group", junction_rows.pop("group"))

    # The per-junction table
    junction_table = None
    if arguments.junction_table and label == "FDR 0.05":
        n_animals = np.isfinite(mouse_dpsi.reindex(found.intron.values).values).sum(1)
        columns = [c for c in JUNCTION_TABLE_COLUMNS if c in found.columns]
        junction_table = found[columns].assign(pair=pair,
                                               mouse_agree=animal_agreement(mouse_dpsi, found),
                                               n_mice=n_animals)

    # The DS junctions by read support
    obs_rows = []
    obs_bin = pd.cut(np.minimum(found.n_obs_group1, found.n_obs_group2), OBS_BINS[0], labels=OBS_BINS[1])
    for bin_label, junctions in found.groupby(obs_bin, observed=False):
        checks = check_junctions(junctions, mouse_dpsi, mouse_mean, arguments.confirm_delta)
        obs_rows.append(dict(pair=pair,
                             threshold=label,
                             obs_bin=bin_label,
                             n_called=len(junctions),
                             n_lc_testable=int(junctions.lc_tested.sum()),
                             n_lc_confirmed=int(junctions.intron.isin(lc_found_here).sum()),
                             n_checkable=checks["n_checkable"],
                             sign_agree=checks["sign_agree"],
                             r_raw=checks["r_raw"],
                             confirmed=checks["confirmed"]))
    return row, obs_rows, junction_rows, junction_table


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments. Defaults are in config/settings.yaml (evaluation.easysci_validation)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Inputs and output
    parser.add_argument("--splicevi_dir", required=True, help="SpliceVI DS run (<A>__vs__<B>/DS.csv.gz)")
    parser.add_argument("--pseudobulk_dir", required=True,
                        help="pair folders whose reads the DS junctions are checked on")
    parser.add_argument("--leafcutter_pairs_dir", default=None,
                        help="pair folders whose LeafCutter results decide testability (default --pseudobulk_dir). "
                             "For the checks against the unseen nuclei, the training nuclei's pair folders")
    parser.add_argument("--mdata", required=True,
                        help="the EasySci training-nuclei MuData, for the junction -> intron map")
    parser.add_argument("--out_dir", required=True)

    # Thresholds (settings) and options
    parser.add_argument("--min_reads", type=int, default=DEFAULTS["min_reads"],
                        help="ATSE reads per cell type for a junction to enter validation")
    parser.add_argument("--delta_psi", type=float, default=setting("differential_testing.delta_psi"),
                        help="LeafCutter's |intron dPSI| threshold")
    parser.add_argument("--confirm_delta", type=float, default=DEFAULTS["confirm_delta"],
                        help="raw dPSI a junction needs in SpliceVI's direction to count as validated")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--min_support", type=int, default=0)
    parser.add_argument("--junction_table", action="store_true", help="also write the per-junction table at FDR 0.05")
    return parser.parse_args()


def main():
    """Validate every pair of the SpliceVI run."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments))
    intron_of = junction_to_intron(arguments.mdata)
    rng = np.random.default_rng(arguments.seed)   # one generator, used in pair and FDR-level order
    rows, obs_rows, junction_rows, junction_tables = [], [], [], []

    for pair in sorted(os.listdir(arguments.splicevi_dir)):
        pair_dir = os.path.join(arguments.pseudobulk_dir, pair)
        if not (os.path.exists(os.path.join(arguments.splicevi_dir, pair, "DS.csv.gz"))
                and os.path.exists(os.path.join(pair_dir, "leafcutter_counts.txt.gz"))):
            continue

        # The pair's DS table with the raw effects and LeafCutter testability
        type_a, type_b = pair.split("__vs__")
        lc_dir = os.path.join(arguments.leafcutter_pairs_dir, pair) if arguments.leafcutter_pairs_dir else pair_dir
        ds = read_splicevi_ds(arguments.splicevi_dir, pair, intron_of)
        ds, mouse_dpsi, mouse_mean, lc_found = pair_data(ds, pair_dir, lc_dir, type_a, type_b, arguments)

        # The rows of each FDR level
        for label, _, level in FDR_THRESHOLDS:
            row, level_obs_rows, level_junction_rows, junction_table = validate_level(
                pair, label, level, ds, mouse_dpsi, mouse_mean, lc_found, rng, arguments)
            rows.append(row)
            obs_rows += level_obs_rows
            junction_rows.append(level_junction_rows)
            if junction_table is not None:
                junction_tables.append(junction_table)
        log(TAG, f"{pair} done")

    # The four outputs
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(arguments.out_dir, "ds_validation.tsv"), sep="\t", index=False)
    pd.DataFrame(obs_rows).to_csv(os.path.join(arguments.out_dir, "ds_validation_by_obs.tsv"), sep="\t", index=False)
    pd.concat(junction_rows).to_csv(os.path.join(arguments.out_dir, "ds_junctions_and_baseline.tsv.gz"), sep="\t",
                                    index=False)
    if junction_tables:
        pd.concat(junction_tables).to_csv(os.path.join(arguments.out_dir, "ds_calls_fdr0.05.tsv.gz"), sep="\t",
                                          index=False)

    # The medians over pairs, logged
    pd.set_option("display.width", 250)
    columns = ["n_called", "n_lc_testable", "n_lc_confirmed", "untestable_n_checkable", "untestable_sign_agree",
               "untestable_confirmed", "untestable_r_raw", "baseline_sign_agree", "baseline_confirmed", "all_r_raw"]
    log(TAG, "medians over pairs:\n" + table.groupby("threshold")[columns].median().round(3).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Whether SpliceVI's posterior expected FDR is calibrated (the FDR calibration supplementary figure and its numbers).
No model is run: this script reads the DS tables of the SpliceVI DE / DS step (evaluate/splicevi_de_ds) and the
pseudobulk of the reference cells.

DS junctions at expected FDR level L are those of significant_at_fdr(proba_ds, L) over all junctions of a pair, kept
when their read support (the smaller of n_obs_group1 and n_obs_group2: cells with reads on the ATSE in the less-observed
cell type) is at least k. The expected FDR of a set of DS junctions is the mean of 1 - proba_ds over them.

Two data sets, each with the DM posterior sample (the original setting) and the posterior mean:
    downsampled AB   the 45 pairs of Figure 3, DS on the downsampled data, references from the full-depth pseudobulk.
                     Reference A: full-depth LeafCutter finds the junction, among the junctions in introns it tested.
                     Reference B: the full-depth pooled dPSI is at least delta_psi in the direction of SpliceVI's dPSI,
                     among junctions with at least min_full_reads full-depth ATSE reads in each cell type.
    EasySci          the pairs of Figure 4, DS of the transfer model with fine-tuned decoders on the training metacells.
                     Reference B: the unseen nuclei's pooled dPSI, with at least min_unseen_reads unseen reads.

Steps:
    junctions   every junction with proba_ds >= 0.5 or significant at any level -> junctions_p50.tsv.gz. Checks that
                reference A reproduces ds_precision_by_read_support.tsv of the downsampled AB scoring. Writes
                calls_table.tsv (DS junctions, expected and observed false share by level and read support),
                per_pair.tsv and reliability.tsv (observed share true by proba_ds bin, read support >= 0 and 3)
    subsets     from junctions_p50.tsv.gz as written: reliability_v2.tsv (read support >= 0, 3 and 10),
                restore_support.tsv (read-support minimums at FDR 0.05), restore_pcut.tsv (proba_ds cutoffs),
                reference_noise.tsv (stricter full-depth read minimums) and rare_easysci.tsv (EasySci pairs with a
                rare cell type)

The DS runs are read from --splicevi_de_ds_dir (evaluate/splicevi_de_ds) as <run>/<setting>: the run folder of each
data set (settings de_ds_runs) and the setting folder of each DS setting (settings runs).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/fdr_calibration/calibration_tables.py junctions --splicevi_de_ds_dir <splicevi_de_ds> \\
        --full_depth_pairs <pairs_full> --figure_tables_dir <paper_tables> --downsampled_mdata <downsampled .h5mu> \\
        --unseen_pseudobulk_dir <unseen nuclei pairs> --easysci_mdata <training metacells .h5mu> --out_dir <dir>
    python evaluate/fdr_calibration/calibration_tables.py subsets --cell_type_groups <cell_type_groups.tsv> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.leafcutter import (junction_to_intron, read_leafcutter_counts, read_leafcutter_results,
                               leafcutter_significant)
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.downsampled_allen.full_depth_truth import junction_psi_differences, list_pairs
from evaluate.pseudobulk.raw_effects import pooled_psi_differences

TAG = "FDR CALIBRATION"
SETTINGS = setting("evaluation.fdr_calibration")
AB, EASYSCI = "downsampled AB", "EasySci"


# ----------------------------------------------------------------------------------------------------------------------
# The junctions
# ----------------------------------------------------------------------------------------------------------------------
def junction_rows(ds: pd.DataFrame, pair: str, setting_name: str, data: str, settings) -> pd.DataFrame:
    """Per junction of a DS table: proba_ds, dPSI, read support and whether it is significant at each level."""
    out = pd.DataFrame({"data": data,
                        "setting": setting_name,
                        "pair": pair,
                        "intron": ds.intron.values,
                        "p": ds.proba_ds.values,
                        "dpsi": (ds.est_prob1 - ds.est_prob2).values,
                        "support": np.minimum(ds.n_obs_group1, ds.n_obs_group2).values})

    # Significant at each expected FDR level
    for level in settings["levels"]:
        out[f"call_{level}"] = np.asarray(significant_at_fdr(ds.proba_ds, level))
    return out


def kept_rows(junctions: pd.DataFrame, settings) -> pd.DataFrame:
    """The junctions with proba_ds >= 0.5 or significant at some level."""
    return junctions[(junctions.p >= settings["min_proba"])
                     | junctions[[f"call_{level}" for level in settings["levels"]]].any(axis=1)]


def with_reference(junctions: pd.DataFrame, reference: pd.DataFrame, min_reads: int) -> pd.DataFrame:
    """Adds the reference dPSI and reads per cell type, and whether the junction is scored under reference B."""
    matched = reference.reindex(junctions.intron)
    junctions["ref_dpsi"], junctions["ref_nA"], junctions["ref_nB"] = (matched.raw_dpsi.values,
                                                                       matched.nA.values,
                                                                       matched.nB.values)

    # Scored under reference B: enough reference reads in each cell type and a finite reference dPSI
    junctions["scored_B"] = ((junctions.ref_nA >= min_reads)
                             & (junctions.ref_nB >= min_reads)
                             & np.isfinite(junctions.ref_dpsi))
    return junctions


def ds_runs(splicevi_de_ds_dir: str, data: str, settings) -> dict:
    """The DS run folder of each DS setting of one data set: <splicevi_de_ds_dir>/<run>/<setting>."""
    run_dir = os.path.join(splicevi_de_ds_dir, settings["de_ds_runs"][data])
    return {name: os.path.join(run_dir, folder) for name, folder in settings["runs"].items()}


def downsampled_junctions(arguments, settings) -> list:
    """The kept junctions of every downsampled AB pair and DS setting, with references A and B. Reads
    --downsampled_mdata, --splicevi_de_ds_dir and --full_depth_pairs."""
    intron_of = junction_to_intron(arguments.downsampled_mdata)

    # The DS runs (one per setting) and the pairs every run finished
    runs = ds_runs(arguments.splicevi_de_ds_dir, AB, settings)
    pairs_dir = arguments.full_depth_pairs
    pairs = list_pairs(pairs_dir, runs.values())

    assert len(pairs) == settings["downsampled_pairs"], len(pairs)

    rows = []
    for pair in pairs:
        type_a, type_b = pair.split("__vs__")

        # Reference A: what full-depth LeafCutter tested and found
        leafcutter = read_leafcutter_results(os.path.join(pairs_dir, pair))
        tested = set(leafcutter.index)
        found = leafcutter_significant(leafcutter, settings["leafcutter_fdr"], settings["delta_psi"])

        # Reference B: the full-depth pooled dPSI
        full_depth = junction_psi_differences(os.path.join(pairs_dir, pair), type_a, type_b)

        # Each setting's junctions, with both references
        for name, run_dir in runs.items():
            ds = pd.read_csv(os.path.join(run_dir, pair, "DS.csv.gz"))
            ds["intron"] = ds.junction_id.astype(str).map(intron_of)
            junctions = junction_rows(ds, pair, name, AB, settings)
            junctions["lc_tested"], junctions["lc_true"] = (junctions.intron.isin(tested).values,
                                                            junctions.intron.isin(found).values)
            rows.append(kept_rows(with_reference(junctions, full_depth, settings["min_full_reads"]), settings))
        log(TAG, f"downsampled AB {pair}")
    return rows


def easysci_junctions(arguments, settings) -> list:
    """The kept junctions of every EasySci pair with unseen-nuclei pseudobulk and DS setting, with reference B. Reads
    --easysci_mdata, --splicevi_de_ds_dir and --unseen_pseudobulk_dir."""
    intron_of = junction_to_intron(arguments.easysci_mdata)
    runs = ds_runs(arguments.splicevi_de_ds_dir, EASYSCI, settings)
    rows = []
    for pair in sorted(os.listdir(runs["posterior sample"])):
        # Only pairs with unseen-nuclei pseudobulk
        counts = os.path.join(arguments.unseen_pseudobulk_dir, pair, "leafcutter_counts.txt.gz")
        if not os.path.exists(counts):
            continue

        # Reference B: the unseen nuclei's pooled dPSI
        type_a, type_b = pair.split("__vs__")
        unseen = pooled_psi_differences(read_leafcutter_counts(counts), type_a, type_b)[0]

        # Each setting's junctions (no reference A for EasySci)
        for name, run_dir in runs.items():
            ds = pd.read_csv(os.path.join(run_dir, pair, "DS.csv.gz"))
            ds["intron"] = ds.junction_id.astype(str).map(intron_of)
            junctions = with_reference(junction_rows(ds, pair, name, EASYSCI, settings), unseen,
                                       settings["min_unseen_reads"])
            junctions["lc_tested"] = junctions["lc_true"] = False
            rows.append(kept_rows(junctions, settings))
        log(TAG, f"EasySci {pair}")
    return rows


def check_reference_a(junctions: pd.DataFrame, figure_tables_dir: str, settings) -> None:
    """Reference A must reproduce the downsampled AB scoring's precision by read support (DM posterior sample)."""
    scoring = pd.read_csv(os.path.join(figure_tables_dir, "ds_precision_by_read_support.tsv"), sep="\t")
    scoring = scoring[scoring.run == settings["reference_a_check_run"]]

    # The same DS junctions as the scoring
    found = junctions[(junctions.data == AB) & (junctions.setting == "posterior sample") & junctions["call_0.05"]]
    assert len(found) == int(scoring["calls"].sum()), (len(found), scoring["calls"].sum())

    # The same precision per read-support bin
    bins = pd.cut(found.support, [-1, 0, 2, 9, 49, np.inf], labels=["0", "1-2", "3-9", "10-49", "50+"]).astype(str)
    precision = found[found.lc_tested].assign(bin=bins).groupby("bin").lc_true.mean().round(3)
    assert (precision.reindex(scoring.bin).values == scoring.precision.values).all(), (precision, scoring)

    log(TAG, "check: reference A reproduces ds_precision_by_read_support.tsv")


# ----------------------------------------------------------------------------------------------------------------------
# The tables
# ----------------------------------------------------------------------------------------------------------------------
def share_false(junctions: pd.DataFrame, column: str) -> float:
    """1 - the share of True in column (NaN when there are no junctions)."""
    return float(1 - junctions[column].mean()) if len(junctions) else np.nan


def expected_fdr(junctions: pd.DataFrame) -> float:
    """Mean 1 - proba_ds (NaN when there are no junctions)."""
    return float((1 - junctions.p).mean()) if len(junctions) else np.nan


def calls_table(junctions: pd.DataFrame, settings) -> tuple:
    """DS junctions by level and read support: their number, expected FDR and observed false shares (overall and the
    median over pairs with at least 10 scored junctions), and the per-pair rows."""
    rows, per_pair = [], []
    for (data, setting_name), group in junctions.groupby(["data", "setting"], sort=False):
        for level in settings["levels"]:
            for minimum in settings["support"]:
                # The DS junctions at this level with enough read support, and their expected FDR
                found = group[group[f"call_{level}"] & (group.support >= minimum)]
                row = dict(data=data,
                           setting=setting_name,
                           level=level,
                           support_min=minimum,
                           calls=len(found),
                           expected_fdr=expected_fdr(found),
                           pairs_with_calls=found.pair.nunique())

                # Observed false shares: reference A (AB only) and reference B
                if data == AB:
                    scored = found[found.lc_tested]
                    row.update(scored_A=len(scored), false_A=share_false(scored, "lc_true"))
                scored = found[found.scored_B]
                row.update(scored_B=len(scored), false_B=share_false(scored, "true_B"))

                # The median over pairs with enough scored junctions, and the per-pair rows
                for reference, subset, column in (("A", found[found.lc_tested], "lc_true"),
                                                  ("B", found[found.scored_B], "true_B")):
                    if data == EASYSCI and reference == "A":
                        continue
                    pairs = subset.groupby("pair")[column].agg(["size", "mean"])
                    pairs = pairs[pairs["size"] >= settings["min_scored_per_pair"]]
                    row[f"pairs_scored10_{reference}"] = len(pairs)
                    row[f"false_{reference}_median_pair"] = float(1 - pairs["mean"].median()) if len(pairs) else np.nan
                    per_pair.append(pairs.reset_index().assign(data=data, setting=setting_name, level=level,
                                                               support_min=minimum, ref=reference))
                rows.append(row)
    return pd.DataFrame(rows), pd.concat(per_pair)


def reliability(junctions: pd.DataFrame, supports, settings) -> pd.DataFrame:
    """The observed share true (reference B, and A where scored) per proba_ds bin, at each read-support minimum."""
    rows = []
    for (data, setting_name), group in junctions.groupby(["data", "setting"], sort=False):
        for minimum in supports:
            subset = group[(group.support >= minimum) & group.scored_B]
            for interval, junctions_in_bin in subset.groupby(pd.cut(subset.p, settings["p_bins"], right=False),
                                                              observed=True):
                tested = junctions_in_bin[junctions_in_bin.lc_tested]
                rows.append(dict(data=data,
                                 setting=setting_name,
                                 support_min=minimum,
                                 p_bin=f"{interval.left:.2f}-{min(interval.right, 1):.2f}",
                                 junctions=len(junctions_in_bin),
                                 mean_p=float(junctions_in_bin.p.mean()),
                                 observed_true=float(junctions_in_bin.true_B.mean()),
                                 lc_scored=int(junctions_in_bin.lc_tested.sum()),
                                 observed_true_A=float(tested.lc_true.mean()) if len(tested) else np.nan))
    return pd.DataFrame(rows)


def restore_tables(junctions: pd.DataFrame, settings) -> tuple:
    """At FDR 0.05, by read-support minimum (restore_support), read-supported junctions by proba_ds cutoff
    (restore_pcut), and AB reference B with stricter full-depth read minimums (reference_noise)."""
    restore = settings["restore"]
    by_support, by_cutoff, noise = [], [], []
    for (data, setting_name), group in junctions.groupby(["data", "setting"], sort=False):
        at_005 = group[group["call_0.05"]]

        # restore_support: the DS junctions at FDR 0.05 by read-support minimum
        for minimum in restore["support_minimums"]:
            found = at_005[at_005.support >= minimum]
            scored = found[found.scored_B]
            row = dict(data=data,
                       setting=setting_name,
                       support_min=minimum,
                       calls=len(found),
                       expected_fdr=expected_fdr(found),
                       scored_B=len(scored),
                       false_B=share_false(scored, "true_B"))
            if data == AB:
                tested = found[found.lc_tested]
                row.update(scored_A=len(tested), false_A=share_false(tested, "lc_true"))
            by_support.append(row)

        # restore_pcut: read-supported junctions by proba_ds cutoff instead of the FDR rule
        for cutoff in restore["proba_cutoffs"]:
            found = group[(group.p >= cutoff) & (group.support >= restore["cutoff_support"])]
            scored = found[found.scored_B]
            row = dict(data=data,
                       setting=setting_name,
                       p_min=cutoff,
                       support_min=restore["cutoff_support"],
                       calls=len(found),
                       scored_B=len(scored),
                       false_B=share_false(scored, "true_B"),
                       expected_false=expected_fdr(found))
            if data == AB:
                tested = found[found.lc_tested]
                row.update(scored_A=len(tested), false_A=share_false(tested, "lc_true"))
            by_cutoff.append(row)

        # reference_noise (AB): reference B with stricter full-depth read minimums
        if data == AB:
            for minimum in restore["noise_support_minimums"]:
                found = at_005[at_005.support >= minimum]
                for reads in restore["noise_full_reads"]:
                    scored = found[(found.ref_nA >= reads)
                                   & (found.ref_nB >= reads)
                                   & np.isfinite(found.ref_dpsi)]
                    noise.append(dict(setting=setting_name,
                                      support_min=minimum,
                                      min_full_reads=reads,
                                      scored=len(scored),
                                      false_B=share_false(scored, "true_B"),
                                      false_B_sign=(
                                          float((np.sign(scored.dpsi) != np.sign(scored.ref_dpsi)).mean())
                                          if len(scored) else np.nan),
                                      median_abs_full_dpsi=(
                                          float(scored.ref_dpsi.abs().median())
                                          if len(scored) else np.nan)))
    return pd.DataFrame(by_support), pd.DataFrame(by_cutoff), pd.DataFrame(noise)


def rare_easysci(junctions: pd.DataFrame, cell_type_groups: str, settings) -> pd.DataFrame:
    """EasySci, DM posterior sample: DS junctions on all pairs and on pairs with one or two rare cell types (fewer
    than rare_metacells training metacells)."""
    rare = settings["rare"]

    # Training metacells per cell type, and each pair's number of rare cell types
    groups = pd.read_csv(cell_type_groups, sep="\t")
    training_metacells = groups.set_index("cell_type")["units"]
    easysci = junctions[(junctions.data == EASYSCI) & (junctions.setting == "posterior sample")].copy()
    types = easysci.pair.str.split("__vs__", expand=True)
    easysci["rare_types"] = ((types[0].map(training_metacells) < rare["rare_metacells"]).astype(int).values
                             + (types[1].map(training_metacells) < rare["rare_metacells"]).astype(int).values)
    # Per group of pairs: the DS junctions by level and read support, and by proba_ds cutoff
    rows = []
    for label, subset in (("any pair", easysci),
                          ("1 or 2 rare types", easysci[easysci.rare_types >= 1]),
                          ("2 rare types", easysci[easysci.rare_types == 2])):
        def row(level, minimum, found):
            """One row: the DS junctions found and their observed false share against the unseen nuclei."""
            scored = found[found.scored_B]
            return dict(pairs=label,
                        level=level,
                        support_min=minimum,
                        calls=len(found),
                        expected_fdr=expected_fdr(found),
                        checkable=len(scored),   # the original column name: junctions that entered validation
                        false_unseen=share_false(scored, "true_B"),
                        pairs_n=subset.pair.nunique())

        for level in settings["levels"]:
            for minimum in rare["support"]:
                rows.append(row(level, minimum, subset[subset[f"call_{level}"] & (subset.support >= minimum)]))
        for cutoff in rare["proba_cutoffs"]:
            rows.append(row(f"p>={cutoff}", rare["cutoff_support"],
                            subset[(subset.p >= cutoff) & (subset.support >= rare["cutoff_support"])]))
    return pd.DataFrame(rows)


def write_junction_tables(junctions: pd.DataFrame, out_dir: str, settings) -> None:
    """The tables made with the junctions in memory: calls_table.tsv, per_pair.tsv and reliability.tsv."""
    by_level, per_pair = calls_table(junctions, settings)
    by_level.to_csv(os.path.join(out_dir, "calls_table.tsv"), sep="\t", index=False)
    per_pair.to_csv(os.path.join(out_dir, "per_pair.tsv"), sep="\t", index=False)
    reliability(junctions, settings["reliability_support"], settings).to_csv(
        os.path.join(out_dir, "reliability.tsv"), sep="\t", index=False)


def write_subset_tables(out_dir: str, cell_type_groups: str, settings) -> None:
    """The tables made from junctions_p50.tsv.gz as written (pandas' default float parsing, as the original): the
    reliability with read support >= 10 too, the read-support and proba_ds subsets, and the rare cell types."""
    junctions = pd.read_csv(os.path.join(out_dir, "junctions_p50.tsv.gz"), sep="\t")

    reliability(junctions, settings["reliability_v2_support"], settings).to_csv(
        os.path.join(out_dir, "reliability_v2.tsv"), sep="\t", index=False)
    for name, table in zip(("restore_support", "restore_pcut", "reference_noise"), restore_tables(junctions, settings)):
        table.to_csv(os.path.join(out_dir, f"{name}.tsv"), sep="\t", index=False)
    rare = rare_easysci(junctions, cell_type_groups, settings)
    rare.to_csv(os.path.join(out_dir, "rare_easysci.tsv"), sep="\t", index=False)
    log(TAG, f"subset tables written from {len(junctions):,} junctions")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["junctions", "subsets"])
    parser.add_argument("--splicevi_de_ds_dir",
                        help="junctions: the SpliceVI DE / DS runs (evaluate/splicevi_de_ds), holding the DS runs")
    parser.add_argument("--full_depth_pairs", help="junctions: the downsampled AB pair folders at full depth")
    parser.add_argument("--figure_tables_dir",
                        help="junctions: the Figure 3 tables of the downsampled AB scoring (paper_tables)")
    parser.add_argument("--downsampled_mdata", help="junctions: the downsampled AB data (its junction table)")
    parser.add_argument("--unseen_pseudobulk_dir", help="junctions: the pair folders of the EasySci unseen nuclei")
    parser.add_argument("--easysci_mdata", help="junctions: the EasySci training metacells (its junction table)")
    parser.add_argument("--cell_type_groups", help="subsets: cell_type_groups.tsv of figure4_tables.py")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"junctions": ["splicevi_de_ds_dir", "full_depth_pairs", "figure_tables_dir", "downsampled_mdata",
                            "unseen_pseudobulk_dir", "easysci_mdata"],
              "subsets": ["cell_type_groups"]}
    missing = [f"--{name}" for name in needed[arguments.step] if not getattr(arguments, name)]
    if missing:
        parser.error(f"{arguments.step} needs {' '.join(missing)}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_calibration_{arguments.step}.json",
                     settings=SETTINGS)

    # subsets: the tables made from the written junction table
    if arguments.step == "subsets":
        write_subset_tables(arguments.out_dir, arguments.cell_type_groups, SETTINGS)
        return

    # junctions: every kept junction of both data sets, with reference B's verdict
    rows = downsampled_junctions(arguments, SETTINGS) + easysci_junctions(arguments, SETTINGS)
    junctions = pd.concat(rows, ignore_index=True)
    junctions["true_B"] = np.sign(junctions.dpsi) * junctions.ref_dpsi >= SETTINGS["delta_psi"]
    junctions.to_csv(os.path.join(arguments.out_dir, "junctions_p50.tsv.gz"), sep="\t", index=False)

    # The check of reference A, then the tables made with the junctions in memory
    check_reference_a(junctions, arguments.figure_tables_dir, SETTINGS)
    write_junction_tables(junctions, arguments.out_dir, SETTINGS)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Scores SpliceVI's DS junctions on the downsampled AB data by their read support.

Read support is the number of metacells with reads on the junction's ATSE in the less-observed cell type. The DS
junctions at --fdr, pooled over pairs, are binned by read support (0, 1-2, 3-9, 10-49, 50+), and each bin is scored
against full depth: precision (share found by full-depth LeafCutter, among the junctions it tested), and sign agreement
and Pearson r with the full-depth pooled raw dPSI (junctions with >= --min_full_reads full-depth ATSE reads).

Outputs in --out_dir: ds_precision_by_read_support.tsv, ds_precision_by_read_support_by_pair.tsv and
ds_real_calls_by_pair.tsv (real DS junctions found per pair with >= 3 and >= 10 metacells of read support).

A retrained model gives scores that differ from those of the original one, most for the model with the PSI prior (238
against 137 DS junctions with read support of at least 3 metacells), without changing the conclusions drawn from them
(README.md of this folder).

Usage:
    python evaluate/downsampled_allen/score_ds_by_read_support.py --full_depth_pairs <dir> --thinned_pairs <dir> \
        --mdata <downsampled data.h5mu> --out_dir <dir> --splicevi LABEL=DIR [LABEL=DIR ...]
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.celltypes import neuron_glia_pair_group
from common.leafcutter import junction_to_intron, leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from common.stats import pearson_r
from evaluate.downsampled_allen.full_depth_truth import (DELTA_PSI, FDR, SCORING, junction_psi_differences,
                                                         list_pairs, parse_runs)
from evaluate.splicevi_de_ds.tables import read_splicevi_ds

TAG = "READ SUPPORT"


def score_run(ds, real, tested, full_effects, pair, label, arguments) -> tuple:
    """One run's DS junctions of one pair: a row per junction (read-support bin, LeafCutter-tested, real, whether its
    full-depth effect can be measured, the two dPSIs) and the real-junction counts at each read-support cutoff."""
    bins = SCORING["read_support_bins"]

    # The run's DS junctions and their read support
    significant = ds[significant_at_fdr(ds.proba_ds, arguments.fdr)]
    support = np.minimum(significant.n_obs_group1, significant.n_obs_group2)

    # Their full-depth dPSI, where the full-depth reads are enough to measure it
    effects = full_effects.reindex(significant.intron)
    full_dpsi = effects.raw_dpsi.values
    measurable = (np.isfinite(full_dpsi)
                  & (full_dpsi != 0)
                  & (effects.nA.values >= arguments.min_full_reads)
                  & (effects.nB.values >= arguments.min_full_reads))

    # One row per DS junction
    dpsi = (significant.est_prob1 - significant.est_prob2).values
    junctions = pd.DataFrame({"run": label,
                              "pair": pair,
                              "bin": pd.cut(support, bins["edges"], labels=bins["labels"]).astype(str),
                              "tested": significant.intron.isin(tested).values,
                              "real": significant.intron.isin(real).values,
                              "measurable": measurable,
                              "same_sign": np.sign(dpsi) == np.sign(full_dpsi),
                              "dpsi": dpsi,
                              "full_dpsi": full_dpsi})

    # Real DS junctions found with enough read support
    real_rows = []
    for cutoff in SCORING["read_support_cutoffs"]:
        supported = set(significant.intron[support >= cutoff])
        real_rows.append(dict(pair=pair,
                              grp=neuron_glia_pair_group(pair),
                              run=f"{label} >={cutoff}",
                              calls=len(supported),
                              real=len(supported & real),
                              tested=len(supported & tested),
                              pairs=int(bool(supported & real))))
    return junctions, real_rows


def pooled_table(junctions: pd.DataFrame) -> pd.DataFrame:
    """Per run and read-support bin, pooled over pairs: DS junctions, their share, precision, sign agreement and r."""
    # DS junctions per bin and their share of the run's
    table = junctions.groupby(["run", "bin"]).size().to_frame("calls")
    table["share"] = (table.calls / table.groupby(level=0).calls.transform("sum")).round(3)

    # Precision among the LeafCutter-tested ones
    table["precision"] = junctions[junctions.tested].groupby(["run", "bin"]).real.mean().round(3)

    # Sign agreement and r among the measurable ones
    measurable = junctions[junctions.measurable].groupby(["run", "bin"])
    table["sign"] = measurable.same_sign.mean().round(3)
    table["r"] = measurable[["dpsi", "full_dpsi"]].apply(
        lambda group: pearson_r(group.dpsi, group.full_dpsi, drop_nonfinite=False)).round(3)
    return table


def per_pair_table(junctions: pd.DataFrame) -> pd.DataFrame:
    """The same precision per pair, for figures that show the spread over pairs behind the pooled value."""
    table = junctions.groupby(["run", "pair", "bin"]).size().to_frame("calls")
    tested = junctions[junctions.tested].groupby(["run", "pair", "bin"])
    table["tested"] = tested.size()
    table["precision"] = tested.real.mean().round(3)
    table["tested"] = table.tested.fillna(0).astype(int)
    return table


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full_depth_pairs", required=True, help="pair folders of the full-depth pseudobulk")
    parser.add_argument("--thinned_pairs", required=True, help="pair folders of the downsampled pseudobulk")
    parser.add_argument("--mdata", required=True, help="the downsampled data (.h5mu), for the junction -> intron map")
    parser.add_argument("--splicevi", nargs="+", required=True, help="LABEL=DIR of SpliceVI DS runs")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--fdr", type=float, default=FDR)
    parser.add_argument("--min_full_reads", type=int, default=SCORING["min_full_reads"])
    arguments = parser.parse_args()
    return arguments


def main():
    """Score every run's DS junctions by read support."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_score_ds_by_read_support.json")
    os.makedirs(arguments.out_dir, exist_ok=True)

    # The runs and the pairs every run finished
    runs = parse_runs(arguments.splicevi)
    intron_of = junction_to_intron(arguments.mdata)
    pairs = list_pairs(arguments.full_depth_pairs, runs.values())
    log(TAG, f"{len(pairs)} pairs finished in every run")

    junction_tables, real_rows = [], []
    for pair in pairs:
        type_a, type_b = pair.split("__vs__")

        # Full-depth truth and effects, and downsampled LeafCutter for reference
        full_depth = read_leafcutter_results(os.path.join(arguments.full_depth_pairs, pair))
        tested, real = set(full_depth.index), leafcutter_significant(full_depth, arguments.fdr, DELTA_PSI)
        full_effects = junction_psi_differences(os.path.join(arguments.full_depth_pairs, pair), type_a, type_b)

        thinned_results = read_leafcutter_results(os.path.join(arguments.thinned_pairs, pair))
        thinned_leafcutter = leafcutter_significant(thinned_results, arguments.fdr, DELTA_PSI)
        real_rows.append(dict(pair=pair,
                              grp=neuron_glia_pair_group(pair),
                              run="LeafCutter thinned",
                              calls=len(thinned_leafcutter),
                              real=len(thinned_leafcutter & real),
                              tested=len(thinned_leafcutter & tested),
                              pairs=int(bool(thinned_leafcutter & real))))

        # Every SpliceVI run's DS junctions
        for label, run_dir in runs.items():
            junctions, rows = score_run(read_splicevi_ds(run_dir, pair, intron_of), real, tested, full_effects, pair,
                                        label, arguments)
            junction_tables.append(junctions)
            real_rows += rows

    # The three tables
    junctions = pd.concat(junction_tables)
    table = pooled_table(junctions)
    table.to_csv(os.path.join(arguments.out_dir, "ds_precision_by_read_support.tsv"), sep="\t")
    per_pair_table(junctions).to_csv(os.path.join(arguments.out_dir, "ds_precision_by_read_support_by_pair.tsv"),
                                     sep="\t")
    pd.DataFrame(real_rows).to_csv(os.path.join(arguments.out_dir, "ds_real_calls_by_pair.tsv"), sep="\t", index=False)

    # The pooled table and the totals per run, on screen
    pd.set_option("display.width", 200)
    print(table.to_string())
    totals = pd.DataFrame(real_rows).drop(columns=["pair", "grp"]).groupby("run").sum()
    totals["precision"] = (totals.real / totals.tested).round(2)
    log(TAG, "real (full-depth LeafCutter) DS junctions summed over pairs, pairs = pairs with at least one")
    print(totals.to_string())


if __name__ == "__main__":
    main()

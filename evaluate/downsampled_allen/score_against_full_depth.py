#!/usr/bin/env python3
"""Scores DE and DS on the downsampled AB data against the same metacells at full depth.

The truth per cell-type pair is DESeq2 and LeafCutter on the full-depth pseudobulk (DS also needs |intron dPSI| >= 0.1)
and the pooled raw effects of the full-depth reads. Scored are the SpliceVI runs given with --splicevi and DESeq2 /
LeafCutter on the downsampled pseudobulk, at FDR 0.05, 0.1 and 0.2: number significant, precision, recall (also for
features observable / not observable at the downsampled depth, >= --min_reads reads in each cell type), and sign
agreement and Pearson r of the effects with the full-depth effects.

Output: <out_dir>/thinning_scores.tsv (one row per pair, test, FDR level and method).

Usage:
    python evaluate/downsampled_allen/score_against_full_depth.py --full_depth_pairs <dir> --thinned_pairs <dir> \
        --mdata <downsampled data.h5mu> --out_dir <dir> --splicevi LABEL=DIR [LABEL=DIR ...]
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

from common.leafcutter import junction_to_intron, leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import FDR_THRESHOLDS, significant_at_fdr
from common.stats import pearson_r
from evaluate.downsampled_allen.full_depth_truth import (DELTA_PSI, SCORING, gene_log_fold_changes,
                                                         junction_psi_differences, list_pairs, parse_runs,
                                                         sign_agreement)
from evaluate.pseudobulk.read_deseq2_results import read_deseq2
from evaluate.splicevi_de_ds.tables import read_splicevi_ds

TAG = "SCORE FULL DEPTH"
# Means and correlations over empty sets (a pair without significant features) are NaN by design: numpy's warnings
# about them are not shown
warnings.filterwarnings("ignore", category=RuntimeWarning)


def share(numerator: set, denominator: set) -> float:
    """len(numerator) / len(denominator), or NaN for an empty denominator."""
    return len(numerator) / len(denominator) if denominator else np.nan


def score(significant, effects, truth_tested, truth_significant, observable, full_depth_effects) -> dict:
    """Scores of one method's significant features (a set) and effects (a Series over every feature it reports)."""
    def agreement(features):
        """Sign agreement and Pearson r with the full-depth effects over these features, in sorted order (a set's
        order changes between Python processes, so the original tables, made without sorting, differ from a rerun by
        up to 2e-15 in r and r_obs)."""
        features = sorted(f for f in features if f in full_depth_effects.index)
        values, truth = effects.reindex(features).values, full_depth_effects.reindex(features).values
        return sign_agreement(values, truth), pearson_r(values, truth)

    def precision(features):
        """Share of the features the full-depth test covers that are significant at full depth."""
        tested = features & truth_tested
        return share(tested & truth_significant, tested)

    truth, significant_observable = truth_significant, significant & observable

    # Agreement with the full-depth effects: all significant features, and the observable ones
    sign, r = agreement(significant)
    sign_obs, r_obs = agreement(significant_observable)

    # Every feature both depths report, for r over all features
    reported = effects.index.intersection(full_depth_effects.index)

    return dict(
        n_calls=len(significant),
        n_calls_obs=len(significant_observable),
        n_truth=len(truth),
        precision=precision(significant),
        precision_obs=precision(significant_observable),
        recall=share(significant & truth, truth),
        recall_observable=share(significant & truth & observable, truth & observable),
        recall_unobservable=share(significant & (truth - observable), truth - observable),
        sign=sign,
        sign_obs=sign_obs,
        r=r,
        r_obs=r_obs,
        r_all=pearson_r(effects.reindex(reported).values, full_depth_effects.reindex(reported).values))


def read_splicevi_runs(runs: dict, pair: str, intron_of: dict) -> dict:
    """{(label, "DE" / "DS"): (feature names, effects, probabilities)} for the runs that have this pair."""
    tables = {}
    for label, run_dir in runs.items():
        pair_dir = os.path.join(run_dir, pair)

        # DE: one row per gene name
        if os.path.exists(os.path.join(pair_dir, "DE.csv.gz")):
            de = pd.read_csv(os.path.join(pair_dir, "DE.csv.gz")).drop_duplicates("gene_name").reset_index(drop=True)
            tables[(label, "DE")] = (de.gene_name.values, de.set_index("gene_name").lfc_mean, de.proba_de)

        # DS: one row per LeafCutter intron
        if os.path.exists(os.path.join(pair_dir, "DS.csv.gz")):
            ds = read_splicevi_ds(run_dir, pair, intron_of)
            ds = ds.dropna(subset=["intron"]).drop_duplicates("intron").reset_index(drop=True)
            dpsi = pd.Series((ds.est_prob1 - ds.est_prob2).values, index=ds.intron)
            tables[(label, "DS")] = (ds.intron.values, dpsi, ds.proba_ds)
    return tables


def observable_features(effects: pd.DataFrame, min_reads: int) -> set:
    """Features with at least min_reads reads in each cell type (columns nA, nB)."""
    return set(effects.index[(effects.nA >= min_reads) & (effects.nB >= min_reads)])


def score_pair(pair, full_dir, thinned_dir, splicevi, arguments) -> list:
    """The rows of one pair: every method, test and FDR level."""
    type_a, type_b = pair.split("__vs__")

    # Full-depth effects, and which features are observable at the downsampled depth
    full_lfc = gene_log_fold_changes(full_dir, type_a, type_b).raw_lfc
    observable_genes = observable_features(gene_log_fold_changes(thinned_dir, type_a, type_b), arguments.min_reads)
    full_dpsi = junction_psi_differences(full_dir, type_a, type_b).raw_dpsi
    observable_junctions = observable_features(junction_psi_differences(thinned_dir, type_a, type_b),
                                               arguments.min_reads)

    # Pseudobulk test results at both depths
    full_de, full_ds = read_deseq2(full_dir), read_leafcutter_results(full_dir)
    thinned_de, thinned_ds = read_deseq2(thinned_dir), read_leafcutter_results(thinned_dir)

    rows = []
    for threshold_label, _, threshold in FDR_THRESHOLDS:
        # The full-depth truth per test: (tested, significant, observable, effects)
        truth = {"DE": (set(full_de.index),
                        set(full_de.index[full_de.padj < threshold]),
                        observable_genes,
                        full_lfc),
                 "DS": (set(full_ds.index),
                        leafcutter_significant(full_ds, threshold, arguments.delta_psi),
                        observable_junctions,
                        full_dpsi)}

        # Every method's significant features and effects on the downsampled data
        methods = {("DESeq2 thinned", "DE"): (set(thinned_de.index[thinned_de.padj < threshold]),
                                              thinned_de.log2FoldChange),
                   ("LeafCutter thinned", "DS"): (leafcutter_significant(thinned_ds, threshold, arguments.delta_psi),
                                                  thinned_ds.deltapsi)}
        for (label, test), (names, effects, probabilities) in splicevi.items():
            methods[(f"SpliceVI {label}", test)] = (set(names[significant_at_fdr(probabilities, threshold)]), effects)

        # One row per method
        for (method, test), (significant, effects) in methods.items():
            rows.append(dict(pair=pair, kind=test, threshold=threshold_label, method=method,
                             **score(significant, effects, *truth[test])))
    return rows


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full_depth_pairs", required=True, help="pair folders of the full-depth pseudobulk")
    parser.add_argument("--thinned_pairs", required=True, help="pair folders of the downsampled pseudobulk")
    parser.add_argument("--mdata", required=True, help="the downsampled data (.h5mu), for the junction -> intron map")
    parser.add_argument("--splicevi", nargs="+", required=True, help="LABEL=DIR of SpliceVI DE / DS runs")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_reads", type=int, default=SCORING["min_reads"],
                        help="reads per cell type for a feature to count as observable")
    parser.add_argument("--delta_psi", type=float, default=DELTA_PSI)
    arguments = parser.parse_args()
    return arguments


def main():
    """Score every pair the full-depth and downsampled pseudobulk both have."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_score_against_full_depth.json")
    os.makedirs(arguments.out_dir, exist_ok=True)

    # Every pair with DESeq2 and LeafCutter results at both depths
    intron_of = junction_to_intron(arguments.mdata)
    runs = parse_runs(arguments.splicevi)
    needed = ("deseq2.tsv.gz", "leafcutter_cluster_significance.txt")
    rows = []
    for pair in list_pairs(arguments.full_depth_pairs):
        full_dir, thinned_dir = (os.path.join(d, pair) for d in (arguments.full_depth_pairs, arguments.thinned_pairs))
        if not all(os.path.exists(os.path.join(d, f)) for d in (full_dir, thinned_dir) for f in needed):
            continue
        rows += score_pair(pair, full_dir, thinned_dir, read_splicevi_runs(runs, pair, intron_of), arguments)
        log(TAG, f"{pair} done")

    # The table, and its medians over pairs on screen
    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(arguments.out_dir, "thinning_scores.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    columns = ["n_calls", "n_calls_obs", "n_truth", "precision", "precision_obs", "recall", "recall_observable",
               "sign", "sign_obs", "r", "r_obs", "r_all"]
    print(scores.groupby(["kind", "threshold", "method"])[columns].median().round(3).to_string())


if __name__ == "__main__":
    main()

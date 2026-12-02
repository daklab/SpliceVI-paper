#!/usr/bin/env python3
"""Compares DE fold changes on the downsampled AB data with the full-depth fold changes.

The truth per cell-type pair is the pooled raw log2((CPM_A + 0.5) / (CPM_B + 0.5)) at full depth, over genes with >= 100
full-depth counts. For DESeq2 at both depths, each SpliceVI DE run given with --splicevi, and the raw group means of
the downsampled data, the script reports the slope of the method's log2 fold change on the truth (1 = true scale,
< 1 = shrunk toward zero), Pearson r, sign agreement and the number of genes.

Output: <out_dir>/de_fold_change_scores.tsv (one row per pair and method).

Usage:
    python evaluate/downsampled_allen/score_de_fold_changes.py --full_depth_pairs <dir> --thinned_pairs <dir> \
        --out_dir <dir> --splicevi LABEL=DIR [LABEL=DIR ...]
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.celltypes import neuron_glia_pair_group
from common.messages import log
from common.run_records import write_run_record
from common.stats import pearson_r
from evaluate.downsampled_allen.full_depth_truth import (SCORING, gene_log_fold_changes, list_pairs, parse_runs,
                                                         sign_agreement, slope)
from evaluate.pseudobulk.read_deseq2_results import read_deseq2

TAG = "DE FOLD CHANGES"


def agreement(truth, values) -> dict:
    """Genes with both values, Pearson r, sign agreement and slope of a method's fold changes against the truth."""
    truth, values = np.asarray(truth, float), np.asarray(values, float)
    finite = np.isfinite(truth) & np.isfinite(values)
    return dict(n_genes=int(finite.sum()),
                r=pearson_r(values, truth),
                sign=sign_agreement(values, truth),
                slope=slope(truth, values))


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full_depth_pairs", required=True, help="pair folders of the full-depth pseudobulk")
    parser.add_argument("--thinned_pairs", required=True, help="pair folders of the downsampled pseudobulk")
    parser.add_argument("--splicevi", nargs="+", required=True,
                        help="LABEL=DIR of SpliceVI DE runs on the downsampled data")
    parser.add_argument("--raw_means_from", default=None, help="run label whose DE table gives the raw group means")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    return arguments


def main():
    """Score every DE run's fold changes against full depth."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_score_de_fold_changes.json")
    os.makedirs(arguments.out_dir, exist_ok=True)

    # The runs, the one that gives the raw group means, and the pairs every run finished
    runs = parse_runs(arguments.splicevi)
    raw_means_from = arguments.raw_means_from or next(iter(runs))
    pair_dirs = {"full": arguments.full_depth_pairs, "thinned": arguments.thinned_pairs}
    pairs = list_pairs(arguments.full_depth_pairs, runs.values(), table="DE")
    log(TAG, f"{len(pairs)} pairs finished in every run")

    rows = []
    for pair in pairs:
        type_a, type_b = pair.split("__vs__")

        # Full-depth truth over genes with enough full-depth counts
        full_depth = gene_log_fold_changes(os.path.join(arguments.full_depth_pairs, pair), type_a, type_b)
        genes = full_depth.index[(full_depth.nA + full_depth.nB) >= SCORING["min_full_depth_counts"]]
        truth = full_depth.raw_lfc.reindex(genes).values

        # Each method's log2 fold changes
        methods = {f"DESeq2 {depth}": read_deseq2(os.path.join(pair_dirs[depth], pair), tested_only=False)
                   .log2FoldChange for depth in ("full", "thinned")}
        for label, run_dir in runs.items():
            de = pd.read_csv(os.path.join(run_dir, pair, "DE.csv.gz"))
            de = de.drop_duplicates("gene_name").set_index("gene_name")
            methods[f"SpliceVI {label}"] = de.lfc_mean
            if label == raw_means_from:
                ratio = (de.raw_normalized_mean1 + 1e-3) / (de.raw_normalized_mean2 + 1e-3)
                methods["Raw group means"] = np.log2(ratio)

        # One row per method
        for method, lfc in methods.items():
            rows.append(dict(pair=pair, grp=neuron_glia_pair_group(pair), method=method,
                             **agreement(truth, lfc.reindex(genes).values)))

    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(arguments.out_dir, "de_fold_change_scores.tsv"), sep="\t", index=False)

    # Medians per pair group and overall, on screen
    columns = ["n_genes", "r", "sign", "slope"]
    per_group = scores.groupby(["grp", "method"])[columns].median()
    overall = scores.groupby("method")[columns].median().assign(grp="all").set_index("grp", append=True).swaplevel()
    summary = pd.concat([per_group, overall])
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()

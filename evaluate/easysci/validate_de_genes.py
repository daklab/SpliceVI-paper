#!/usr/bin/env python3
"""Checks SpliceVI's DE genes between EasySci cell types against pseudobulk DESeq2 and the raw counts of the unseen
nuclei.

For each cell-type pair and FDR level, SpliceVI's DE genes are compared with DESeq2 on the same pseudobulk ("confirmed"
= share of SpliceVI's DE genes, among those DESeq2 tested, that DESeq2 also finds, and "recovered" = share of DESeq2's
genes that SpliceVI finds) and with the raw counts directly. Genes enter validation with >= --min_reads counts summed
over the animals in each cell type. Reported for SpliceVI's DE genes and for a depth-matched baseline of genes it did
not find: sign agreement with the pooled raw log2 fold change, agreement across animals (a tie counts as disagreement),
and Pearson r with the pooled and the mean per-animal log2 fold change. Both the DE genes at the FDR cutoff (ties kept
in table order) and the baseline draws follow the row order of the DE tables, so DE tables with tied genes in another
order give slightly different results (evaluate/splicevi_de_ds/README.md).

Output: <out_dir>/de_validation.tsv (one row per pair and FDR level).

Usage:
    python evaluate/easysci/validate_de_genes.py --splicevi_dir <run> --pseudobulk_dir <unseen nuclei pairs> \
        --out_dir <dir>
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from common.significance import FDR_THRESHOLDS, significant_at_fdr
from common.stats import pearson_r
from evaluate.easysci.baseline import depth_matched_baseline
from evaluate.pseudobulk.raw_effects import pooled_log_fold_changes
from evaluate.pseudobulk.read_deseq2_results import read_deseq2

TAG = "VALIDATE DE"
# Means over genes without counts are NaN by design: numpy's warnings about them are not shown
warnings.filterwarnings("ignore", category=RuntimeWarning)
DEFAULTS = setting("evaluation.easysci_validation")
DE_GENES_PREFIX = "calls"   # column prefix of SpliceVI's DE genes in de_validation.tsv (the original name)


def pair_data(de: pd.DataFrame, pair_dir: str, type_a: str, type_b: str, arguments):
    """SpliceVI's DE table of a pair joined with the pooled raw effects of the checked counts, and the per-animal CPM
    differences (genes x animals, rows in the order of the count table)."""
    gene_counts = pd.read_csv(os.path.join(pair_dir, "gene_counts.tsv.gz"), sep="\t")
    raw, cpm, columns_a, columns_b = pooled_log_fold_changes(gene_counts, type_a, type_b, arguments.pseudocount_cpm)

    # Per animal: the CPM difference, and the log2 fold change averaged over animals
    mouse_difference = cpm[columns_a].values - cpm[columns_b].values
    per_animal_ratio = ((cpm[columns_a].values + arguments.pseudocount_cpm)
                        / (cpm[columns_b].values + arguments.pseudocount_cpm))
    raw["mouse_mean_lfc"] = np.log2(per_animal_ratio).mean(1)
    raw["row"] = np.arange(len(gene_counts))
    raw = raw.drop_duplicates("gene_name")

    # SpliceVI's genes with the raw effects, and whether each enters validation
    de = de.merge(raw, on="gene_name", how="left")
    de["checkable"] = (de.nA >= arguments.min_reads) & (de.nB >= arguments.min_reads)
    de["logdepth"] = np.log10(de.nA.fillna(0) + de.nB.fillna(0) + 1)
    return de, mouse_difference


def check_genes(genes: pd.DataFrame, mouse_difference: np.ndarray) -> dict:
    """The checks over the genes that enter validation (NaN values when none does)."""
    entered = genes[genes.checkable]
    if not len(entered):
        return dict(n_checkable=0, sign_agree=np.nan, r_raw=np.nan, r_mouse=np.nan, median_mouse_agree=np.nan)

    # Per gene, the share of animals whose own difference has SpliceVI's sign
    per_animal = mouse_difference[entered.row.astype(int).values]
    agreement = np.mean(np.sign(per_animal) == np.sign(entered.lfc_mean.values)[:, None], axis=1)

    return dict(n_checkable=len(entered),
                sign_agree=float(np.mean(np.sign(entered.raw_lfc.values) == np.sign(entered.lfc_mean.values))),
                r_raw=pearson_r(entered.lfc_mean, entered.raw_lfc),
                r_mouse=pearson_r(entered.lfc_mean, entered.mouse_mean_lfc),
                median_mouse_agree=float(np.median(agreement)))


def validate_level(pair, label, level, de, mouse_difference, deseq2, rng) -> dict:
    """The row of one pair and FDR level."""
    # SpliceVI's DE genes at this level, the genes left for the baseline, and DESeq2's
    significant = significant_at_fdr(de.proba_de, level)
    found, pool = de[significant], de[~significant & de.checkable]
    deseq2_found = set(deseq2.index[deseq2.padj < level])
    found_tested = found[found.gene_name.isin(set(deseq2.index))]

    # Agreement with DESeq2
    row = dict(pair=pair,
               threshold=label,
               n_called=int(significant.sum()),
               deseq2_sig=len(deseq2_found),
               n_deseq2_testable=len(found_tested),
               n_confirmed=int(found_tested.gene_name.isin(deseq2_found).sum()))
    row["confirmed"] = row["n_confirmed"] / len(found_tested) if len(found_tested) else np.nan
    row["recovered"] = row["n_confirmed"] / len(deseq2_found) if deseq2_found else np.nan

    # The checks against the raw counts, for SpliceVI's DE genes and for the baseline (output prefixes kept as in the
    # original tables)
    baseline = depth_matched_baseline(found, pool, rng)
    for group, genes in ((DE_GENES_PREFIX, found), ("baseline", baseline)):
        row.update({f"{group}_{name}": value for name, value in check_genes(genes, mouse_difference).items()})
    return row


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splicevi_dir", required=True, help="SpliceVI DE run (<A>__vs__<B>/DE.csv.gz)")
    parser.add_argument("--pseudobulk_dir", required=True, help="pair folders whose counts the DE genes are checked on")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_reads", type=int, default=DEFAULTS["min_reads"],
                        help="counts per cell type for a gene to enter validation")
    parser.add_argument("--pseudocount_cpm", type=float, default=setting("evaluation.pseudobulk.pseudocount_cpm"))
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    arguments = parser.parse_args()
    return arguments


def main():
    """Validate every pair of the SpliceVI run."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments))
    rng = np.random.default_rng(arguments.seed)   # one generator, used in pair and FDR-level order

    rows = []
    for pair in sorted(os.listdir(arguments.splicevi_dir)):
        de_path = os.path.join(arguments.splicevi_dir, pair, "DE.csv.gz")
        pair_dir = os.path.join(arguments.pseudobulk_dir, pair)
        if not (os.path.exists(de_path) and os.path.exists(os.path.join(pair_dir, "gene_counts.tsv.gz"))):
            continue

        # The pair's DE table with the raw effects, and DESeq2 on the same pseudobulk
        type_a, type_b = pair.split("__vs__")
        de = pd.read_csv(de_path).drop_duplicates("gene_name").reset_index(drop=True)
        de, mouse_difference = pair_data(de, pair_dir, type_a, type_b, arguments)
        deseq2 = read_deseq2(pair_dir, tested_only=False)

        # One row per FDR level
        for label, _, level in FDR_THRESHOLDS:
            rows.append(validate_level(pair, label, level, de, mouse_difference, deseq2, rng))
        log(TAG, f"{pair} done")

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(arguments.out_dir, "de_validation.tsv"), sep="\t", index=False)

    # The medians over pairs, logged
    pd.set_option("display.width", 250)
    columns = (["n_called", "deseq2_sig", "confirmed", "recovered"]
               + [f"{DE_GENES_PREFIX}_{name}" for name in ("sign_agree", "r_raw", "r_mouse", "median_mouse_agree")]
               + ["baseline_sign_agree", "baseline_r_raw", "baseline_median_mouse_agree"])
    log(TAG, "medians over pairs:\n" + table.groupby("threshold")[columns].median().round(3).to_string())


if __name__ == "__main__":
    main()

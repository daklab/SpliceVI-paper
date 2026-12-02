"""Shared helper functions for the downsampled AB evaluations: the cell-type pairs and SpliceVI runs, the pooled raw
effects of the full-depth pseudobulk, and the agreement measures (DESeq2 results are read with
evaluate/pseudobulk/read_deseq2_results.py).

A pair folder is <pairs dir>/<A>__vs__<B>/ as written by evaluate/pseudobulk/ (gene_counts.tsv.gz, deseq2.tsv.gz,
leafcutter_counts.txt.gz and the LeafCutter outputs, read with common.leafcutter). A SpliceVI run folder is
<run>/<A>__vs__<B>/{DE,DS}.csv.gz as written by evaluate/splicevi_de_ds/run_cell_type_pairs.py.
"""
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.leafcutter import read_leafcutter_counts
from evaluate.pseudobulk.raw_effects import pooled_log_fold_changes, pooled_psi_differences

FDR = setting("differential_testing.fdr")                   # LeafCutter and DESeq2 significance in the truth
DELTA_PSI = setting("differential_testing.delta_psi")       # a LeafCutter junction also needs |intron dPSI| >= this
SCORING = setting("evaluation.downsampled_allen.scoring")   # the scoring constants


def list_pairs(pairs_dir: str, run_dirs=(), table: str = "DS") -> list:
    """The pair folders of pairs_dir, sorted. With run_dirs, only the pairs every run has finished
    (<run>/<pair>/<table>.csv.gz)."""
    return [pair for pair in sorted(os.listdir(pairs_dir))
            if "__vs__" in pair
            and all(os.path.exists(os.path.join(run, pair, f"{table}.csv.gz")) for run in run_dirs)]


def parse_runs(specs) -> dict:
    """["LABEL=DIR", ...] -> {LABEL: DIR}, in the order given."""
    return dict(spec.split("=", 1) for spec in specs)


def gene_log_fold_changes(pair_dir: str, type_a: str, type_b: str) -> pd.DataFrame:
    """Pooled raw log2((CPM_A + pseudocount) / (CPM_B + pseudocount)) per gene of a pair folder, with the counts in A
    and B (nA, nB). The pseudocount is evaluation.pseudobulk.pseudocount_cpm."""
    gene_counts = pd.read_csv(os.path.join(pair_dir, "gene_counts.tsv.gz"), sep="\t")
    effects = pooled_log_fold_changes(gene_counts, type_a, type_b)[0]
    return effects.drop_duplicates("gene_name").set_index("gene_name")


def junction_psi_differences(pair_dir: str, type_a: str, type_b: str) -> pd.DataFrame:
    """Pooled raw PSI_A - PSI_B per intron of a pair folder, with the ATSE reads in A and B (nA, nB)."""
    junction_counts = read_leafcutter_counts(os.path.join(pair_dir, "leafcutter_counts.txt.gz"))
    return pooled_psi_differences(junction_counts, type_a, type_b)[0]


def sign_agreement(values, truth) -> float:
    """Share of finite pairs where values and truth have the same sign (NaN when there is none)."""
    values, truth = np.asarray(values, float), np.asarray(truth, float)
    finite = np.isfinite(values) & np.isfinite(truth)
    return float(np.mean(np.sign(values[finite]) == np.sign(truth[finite]))) if finite.any() else np.nan


def slope(truth, values) -> float:
    """Least-squares slope of values on the truth over finite pairs (1 = effects on the true scale, < 1 = shrunk)."""
    truth, values = np.asarray(truth, float), np.asarray(values, float)
    finite = np.isfinite(truth) & np.isfinite(values)
    return float(np.polyfit(truth[finite], values[finite], 1)[0]) if finite.sum() > 2 else np.nan


def ranked_cuts(score, real, ascending: bool = True):
    """Junctions ranked by score (stable sort, ascending or descending), cut only where the score changes (ties taken
    together): the junctions ranked, the real ones and the precision at each cut, the ranking, and the score at each
    cut."""
    score, real = np.asarray(score), np.asarray(real)

    # Rank, then cut at the last junction of every run of equal scores
    order = np.argsort(score if ascending else -score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])

    # Real junctions and junctions ranked down to each cut
    real_at = np.cumsum(real[order])[ends]
    n_ranked = ends + 1
    return n_ranked, real_at, real_at / n_ranked, order, ranked[ends]


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (capped at 1)."""
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    n = len(p_values)

    # p * n / rank in rank order, made monotone from the largest p down
    adjusted = np.minimum.accumulate((p_values[order] * n / np.arange(1, n + 1))[::-1])[::-1]

    # Back to the input order
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1)
    return out

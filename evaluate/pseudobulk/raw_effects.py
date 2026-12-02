"""Model-free effects between two cell types from a pair folder's pseudobulk counts (build_cell_type_pairs.py): the
pooled log2 fold change of every gene and the pooled PSI difference of every junction. These are what SpliceVI's
effects are checked against, for the downsampled AB data and for EasySci.

Samples are named "<cell type>|<animal>", and only animals with samples of both cell types are in a pair folder.
"""
import numpy as np
import pandas as pd

from common.config import setting

PSEUDOCOUNT_CPM = setting("evaluation.pseudobulk.pseudocount_cpm")


def paired_sample_columns(columns, type_a: str, type_b: str):
    """The sample columns of cell type A, and the columns of the same animals in cell type B (in the same order)."""
    columns_a = [c for c in columns if c.startswith(type_a + "|")]
    return columns_a, [f"{type_b}|{c.split('|', 1)[1]}" for c in columns_a]


def pooled_log_fold_changes(gene_counts: pd.DataFrame, type_a: str, type_b: str,
                            pseudocount: float = PSEUDOCOUNT_CPM):
    """Per gene of a pair's gene count table: log2((CPM_A + pseudocount) / (CPM_B + pseudocount)), with counts pooled
    over the animals and CPM over all genes of the table.

    Returns the table (gene_name, raw_lfc and the pooled counts nA, nB), the per-sample CPM, and the sample columns
    of A and of B.
    """
    counts = gene_counts.drop(columns=["gene_id", "gene_name"])
    columns_a, columns_b = paired_sample_columns(counts.columns, type_a, type_b)

    # CPM of the counts pooled over each cell type's animals
    library_sizes = counts.sum(0)
    cpm_a = counts[columns_a].sum(1) / library_sizes[columns_a].sum() * 1e6
    cpm_b = counts[columns_b].sum(1) / library_sizes[columns_b].sum() * 1e6

    # The pooled log2 fold change, with the pooled counts beside it
    log_fold_change = np.log2((cpm_a + pseudocount) / (cpm_b + pseudocount))
    effects = pd.DataFrame({"gene_name": gene_counts.gene_name,
                            "raw_lfc": log_fold_change.values,
                            "nA": counts[columns_a].sum(1).values,
                            "nB": counts[columns_b].sum(1).values})
    return effects, counts / library_sizes * 1e6, columns_a, columns_b


def pooled_psi_differences(junction_counts: pd.DataFrame, type_a: str, type_b: str):
    """Per junction of a pair's LeafCutter count table (rows chrom:start:end:cluster): PSI_A - PSI_B from reads pooled
    over the animals, where a junction's PSI is its reads over its ATSE's (LeafCutter cluster's) reads.

    Returns the table (raw_dpsi and the pooled ATSE reads nA, nB), the per-sample ATSE reads repeated for every
    junction, and the sample columns of A and of B. raw_dpsi is NaN where an ATSE has no reads in a cell type.
    """
    # Each sample's ATSE reads (the LeafCutter cluster is the fourth field of the intron name)
    atse_reads = junction_counts.groupby(junction_counts.index.str.split(":").str[3].values).transform("sum")
    columns_a, columns_b = paired_sample_columns(junction_counts.columns, type_a, type_b)

    # PSI from the reads pooled over each cell type's animals
    reads_a, reads_b = atse_reads[columns_a].sum(1), atse_reads[columns_b].sum(1)
    effects = pd.DataFrame({"raw_dpsi": (junction_counts[columns_a].sum(1) / reads_a.replace(0, np.nan)
                                         - junction_counts[columns_b].sum(1) / reads_b.replace(0, np.nan)),
                            "nA": reads_a,
                            "nB": reads_b})
    return effects, atse_reads, columns_a, columns_b

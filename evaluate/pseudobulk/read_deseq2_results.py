"""Reads the DESeq2 results of a pair folder (LeafCutter's results are read with common.leafcutter)."""
import os

import numpy as np
import pandas as pd


def read_deseq2(pair_dir: str, tested_only: bool = True) -> pd.DataFrame:
    """DESeq2 results of a pair folder, indexed by gene name (the first row of each name). tested_only drops the genes
    without an adjusted p-value (removed by DESeq2's filtering). Without it, every gene with a result row is kept."""
    gene_names = pd.read_csv(os.path.join(pair_dir, "gene_counts.tsv.gz"), sep="\t", usecols=["gene_id", "gene_name"])
    results = pd.read_csv(os.path.join(pair_dir, "deseq2.tsv.gz"), sep="\t")

    # Gene names from the pair's gene table, one row per name
    results = results.merge(gene_names, on="gene_id").drop_duplicates("gene_name")

    # Optionally only the genes DESeq2 tested
    return (results[np.isfinite(results.padj)] if tested_only else results).set_index("gene_name")

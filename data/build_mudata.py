#!/usr/bin/env python
"""Build a SpliceVI MuData file from a splicing AnnData and a gene expression AnnData, optionally with a stratified
train / test split.

Inputs (model-ready AnnData with the same cells in the same order):
    splicing AnnData   layers cell_by_junction_matrix (junction reads) and cell_by_cluster_matrix (reads of each
                       junction's ATSE), var junction_id and event_id, obs with the cell metadata
    expression AnnData layer length_norm (counts divided by transcript length) and var mean_transcript_length, or
                       layer raw only (then raw is used as length_norm, as for data without transcript lengths)

Output: a MuData with modalities "rna" and "splicing" in the layout SPLICEVI.setup_mudata expects. Added layers:
    rna.length_norm          rescaled by the median mean transcript length, so values stay on a count-like scale
    obsm X_library_size      row sum of rna.length_norm
    splicing.junc_ratio      junction reads / ATSE reads (PSI), 0 where the ATSE has no reads (stored dense)
    splicing.psi_mask        1 where the ATSE has reads in the cell
With --split, also train_<train %>_<test %>_<name> and test_<test %>_<train %>_<name> next to the output, split by
cell with stratification on the given obs columns.

Usage:
    python data/build_mudata.py --splicing splice.h5ad --expression ge.h5ad --output out/TMS_ONLY_<name>.h5mu \
        --dataset_filter tabula_muris_senis --split
    (the split settings are in config/settings.yaml, data.split)
"""
import argparse
import os
from pathlib import Path

import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pandas.api.types import is_integer_dtype
from sklearn.model_selection import train_test_split

from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "MUDATA"


# ----------------------------------------------------------------------------------------------------------------------
# Preparing the two modalities
# ----------------------------------------------------------------------------------------------------------------------

def keep_datasets(splicing: ad.AnnData, expression: ad.AnnData, datasets: list[str]):
    """Only the cells whose splicing obs["dataset"] is one of `datasets`, in both modalities."""
    if "dataset" not in splicing.obs.columns:
        raise KeyError("--dataset_filter needs a 'dataset' column in the splicing AnnData's obs")
    available = sorted(splicing.obs["dataset"].dropna().unique().tolist())
    unknown = [name for name in datasets if name not in available]
    if unknown:
        raise ValueError(f"dataset(s) {unknown} not found in obs['dataset']; available: {available}")

    keep = splicing.obs_names[splicing.obs["dataset"].isin(datasets)]
    log(TAG, f"keeping datasets {datasets}: {splicing.n_obs} -> {len(keep)} cells")
    return splicing[keep].copy(), expression[keep].copy()


def prepare_expression(expression: ad.AnnData) -> None:
    """Rescale the length-normalized counts by the median transcript length and store the library size (in place)."""
    if "length_norm" not in expression.layers:
        log(TAG, "no length_norm layer: using the raw counts as length_norm")
        expression.layers["length_norm"] = expression.layers["raw"].copy()
    elif "mean_transcript_length" in expression.var.columns:
        median_length = np.median(expression.var["mean_transcript_length"])
        expression.layers["length_norm"] = expression.layers["length_norm"] * median_length
    else:
        log(TAG, "no mean_transcript_length in var: length_norm used without rescaling")

    expression.obsm["X_library_size"] = expression.layers["length_norm"].sum(axis=1)
    expression.var["ID"] = expression.var["gene_id"]
    expression.var["modality"] = "Gene_Expression"


def junction_ratio_and_mask(junction_reads, atse_reads, rows_per_block: int = 5000):
    """PSI as a dense float64 matrix (junction reads / ATSE reads, 0 where the ATSE has no reads), and the observed
    mask (1 at every stored ATSE entry) as a sparse uint8 matrix.

    The division is done one block of cells at a time, so only the output and one block are dense in memory at once
    (instead of three full dense matrices). Each block uses the same formula as dividing the full matrices.
    """
    junction_reads = junction_reads if sp.issparse(junction_reads) else sp.csr_matrix(junction_reads)
    atse_reads = atse_reads if sp.issparse(atse_reads) else sp.csr_matrix(atse_reads)

    mask = atse_reads.copy()
    mask.data = np.ones_like(mask.data, dtype=np.uint8)

    # Divide block by block. Entries whose ATSE has no reads keep the 0 they start with.
    junction_reads, atse_reads = junction_reads.tocsr(), atse_reads.tocsr()
    ratio = np.zeros(atse_reads.shape, dtype=float)
    for start in range(0, atse_reads.shape[0], rows_per_block):
        block = slice(start, start + rows_per_block)
        junction_block = junction_reads[block].toarray()
        atse_block = atse_reads[block].toarray()
        np.divide(junction_block, atse_block, out=ratio[block], where=(atse_block != 0))
    return ratio, mask


def prepare_splicing(splicing: ad.AnnData) -> None:
    """Add the PSI and observed-mask layers and the var bookkeeping columns (in place)."""
    splicing.var["ID"] = splicing.var["junction_id"]
    splicing.var["modality"] = "Splicing"
    ratio, mask = junction_ratio_and_mask(splicing.layers["cell_by_junction_matrix"],
                                          splicing.layers["cell_by_cluster_matrix"])
    splicing.layers["psi_mask"] = mask
    splicing.layers["junc_ratio"] = ratio


def assemble(expression: ad.AnnData, splicing: ad.AnnData) -> mu.MuData:
    """The MuData, with the splicing AnnData's cell metadata in both modalities and at the MuData level."""
    # Both modalities and the MuData share one cell table, taken from the splicing AnnData
    cell_metadata = splicing.obs.copy()
    shared = pd.DataFrame(index=expression.obs_names, columns=cell_metadata.columns)
    for column in cell_metadata.columns:
        shared[column] = cell_metadata[column]
    expression.obs = shared
    splicing.obs = shared

    mdata = mu.MuData({"rna": expression, "splicing": splicing})
    mdata.obsm["X_library_size"] = expression.obsm["X_library_size"]
    mdata.obs = shared
    return mdata


# ----------------------------------------------------------------------------------------------------------------------
# Train / test split
# ----------------------------------------------------------------------------------------------------------------------

def numeric_age(obs: pd.DataFrame) -> pd.Series:
    """Age in months as an integer: the "age" column itself if it is integer, else the number in strings like "3m"."""
    age = obs["age"]
    if is_integer_dtype(age):
        return age.astype("Int64")

    # Otherwise the number in strings like "3m"
    number = age.astype("string").str.strip().str.extract(r"(?i)^\s*(\d+)\s*m?\s*$")[0]
    return pd.to_numeric(number, errors="coerce").astype("Int64")


def stratification_labels(obs: pd.DataFrame, columns: list[str], age_labels: pd.Series) -> pd.Series:
    """One label per cell joining the values of `columns` with "|" ("age" uses the numeric age)."""
    # Each column's values as strings ("NA" for missing values)
    parts = []
    for column in columns:
        if column == "age":
            parts.append(age_labels.astype("string"))
        elif column == "age_numeric":
            parts.append(obs["age_numeric"].astype("Int64").astype(object).fillna("NA").astype("string"))
        elif column == "age_group":
            parts.append(obs["age_group"].fillna("NA").astype("string"))
        else:
            if column not in obs.columns:
                raise KeyError(f"stratification column {column!r} not in obs")
            parts.append(obs[column].astype("string").fillna("NA"))

    # Joined with "|"
    labels = parts[0].copy()
    for part in parts[1:]:
        labels = (labels + "|" + part).astype("string")
    return labels


def split_cells(mdata: mu.MuData, test_size: float, random_state: int, stratify_columns: list[str]):
    """Train and test cell names. Labels seen once are pooled as "OTHER", and a single "OTHER" cell goes to train.

    Also adds age_numeric and age_group (always "NA" for the mouse data) to mdata.obs, so they are in every output file.
    """
    # Numeric age, used for stratification and stored with the data
    age = numeric_age(mdata.obs)
    unparsed = int((mdata.obs["age"].notna() & age.isna()).sum())
    if unparsed:
        log(TAG, f"warning: {unparsed} age values could not be read as numbers")
    mdata.obs["age_numeric"] = age
    mdata.obs["age_group"] = pd.Series("NA", index=age.index, dtype=object)
    age_labels = age.astype("Int64").astype(object).where(age.notna(), "NA")

    cells = mdata.obs_names.to_numpy()
    if not stratify_columns:
        return train_test_split(cells, test_size=test_size, random_state=random_state, stratify=None)

    # One label per cell (for example "NEURON|18"). Labels held by a single cell cannot be split, so they are pooled.
    labels = stratification_labels(mdata.obs, stratify_columns, age_labels)
    counts = labels.value_counts()
    labels = labels.mask(labels.isin(counts[counts < 2].index), "OTHER")

    # A pool of one cell still cannot be split: that cell goes to the training set
    if (labels == "OTHER").sum() == 1:
        log(TAG, "one cell has a label seen only once: it goes to the training set")
        keep = (labels != "OTHER").to_numpy()
        train_rest, test_cells = train_test_split(cells[keep], test_size=test_size, random_state=random_state,
                                                  stratify=labels[keep])
        return np.concatenate([cells[~keep], train_rest]), test_cells

    return train_test_split(cells, test_size=test_size, random_state=random_state, stratify=labels)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments. The split defaults are in config/settings.yaml (data.split)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splicing", required=True, help="splicing AnnData (.h5ad)")
    parser.add_argument("--expression", required=True, help="gene expression AnnData (.h5ad), same cells")
    parser.add_argument("--output", required=True, help="output MuData (.h5mu); split files are written next to it")
    parser.add_argument("--dataset_filter", nargs="+", help="keep only cells whose obs['dataset'] is one of these")
    parser.add_argument("--split", action="store_true", help="also write the train / test split")
    parser.add_argument("--test_size", type=float, default=setting("data.split.test_size"))
    parser.add_argument("--random_state", type=int, default=setting("data.split.random_state"))
    parser.add_argument("--stratify_cols", nargs="*", default=setting("data.split.stratify_columns"),
                        help="obs columns the split is stratified on (none = no stratification)")
    return parser.parse_args()


def main():
    """Build the MuData and, with --split, the train / test files."""
    arguments = parse_arguments()
    write_run_record(os.path.dirname(os.path.abspath(arguments.output)), vars(arguments),
                     file_name=f"run_info_{os.path.basename(arguments.output).split('.')[0]}.json")
    output = Path(arguments.output).with_suffix(".h5mu")

    # Stratification columns given as "none" switch stratification off
    stratify_columns = [c for c in arguments.stratify_cols if c.lower() not in {"none", "null"}]

    # Read both modalities, keep the requested datasets, add the derived layers and assemble the MuData
    log(TAG, f"reading {arguments.splicing}")
    splicing = ad.read_h5ad(arguments.splicing)
    log(TAG, f"reading {arguments.expression}")
    expression = ad.read_h5ad(arguments.expression)

    if arguments.dataset_filter:
        splicing, expression = keep_datasets(splicing, expression, arguments.dataset_filter)
    prepare_expression(expression)
    prepare_splicing(splicing)
    mdata = assemble(expression, splicing)
    log(TAG, f"MuData: {mdata.n_obs} cells, {mdata['rna'].n_vars} genes, {mdata['splicing'].n_vars} junctions")

    # Train / test split, written next to the combined file (train_70_30_<name>, test_30_70_<name>)
    if arguments.split:
        train_cells, test_cells = split_cells(mdata, arguments.test_size, arguments.random_state, stratify_columns)
        test_percent = int(round(arguments.test_size * 100))
        train_percent = 100 - test_percent
        train_path = output.with_name(f"train_{train_percent}_{test_percent}_{output.name}")
        test_path = output.with_name(f"test_{test_percent}_{train_percent}_{output.name}")
        log(TAG, f"split: {len(train_cells)} train, {len(test_cells)} test cells")
        mdata[train_cells, :].copy().write(train_path)
        mdata[test_cells, :].copy().write(test_path)
        log(TAG, f"wrote {train_path} and {test_path}")

    mdata.write(output)
    log(TAG, f"wrote {output}")


if __name__ == "__main__":
    main()

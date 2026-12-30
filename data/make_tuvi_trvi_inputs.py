#!/usr/bin/env python3
"""The input files of tuVI and TRVI (the crecerelle package) for one dataset, made from the TMS or AB training and
test MuData.

Cells: the cell types with at least min_type_cells training cells (TMS: "tissue | cell ontology class", AB: the cell
classes of data.tuvi_trvi_inputs.allen_cell_classes, with the dentate gyrus cells as their own class). The training
cells of those types are split at random into a training and a validation part, and the test cells of those types are
kept whole.

Genes and junctions: the n_top_genes most variable genes (scanpy highly_variable_genes with its default
flavor="seurat", on the log-normalized expression of the kept training cells) and the junctions of those genes.

Outputs in out_dir, for part in train, val and test:
    adata_GE_3000_<part>.h5ad   expression counts of the genes (layers["counts"]), X = log1p(normalize_total)
    adata_TU_3000_<part>.h5ad   junction read counts (layers["counts"]), X = log1p(counts / cell total x the median
                                training cell total), layers["psi"] = counts / ATSE total, var["intron_group"] = the
                                junction's ATSE
    cell_types.tsv              the kept cell types
    full_3000_hvg_annotation.npy   which genes of the MuData are the most variable genes
Every file's obs holds cell_type, tissue, mouse.id and data_partition.

Hardware: the single-precision X (numpy's log1p) and the order of cell types with the same number of cells differ
between CPUs with and without AVX-512 instructions. X differs by at most one unit in the last place (about 1e-6) and
tied cell types are listed in another order in cell_types.tsv, while the counts, PSI, cells, genes and junctions are
the same. The original TMS files were made on an Intel Xeon E5-2690 v4 (no AVX-512) and its AB files on an Intel Xeon
Gold 6226R (with AVX-512, config/settings.yaml data.tuvi_trvi_inputs.cpu_constraint). Each is reproduced exactly only
on a CPU of the same kind (the AB files also on an AMD EPYC 9254).

Usage:
    export PYTHONPATH=$PWD
    python data/make_tuvi_trvi_inputs.py --dataset TMS --train_mdata <train .h5mu> --test_mdata <test .h5mu> \\
        --out_dir <run>/data/tuvi_trvi_inputs/TMS
    (settings: config/settings.yaml, data.tuvi_trvi_inputs and training.splicing_baselines.input_split_seed)
"""
import argparse
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_csr_group
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "TUVI TRVI INPUTS"
SETTINGS = setting("data.tuvi_trvi_inputs")


def cell_types(obs, dataset: str, settings) -> np.ndarray:
    """The cell type of each cell ("" for AB cells outside the listed cell classes)."""
    if dataset == "TMS":
        return (obs["tissue"].astype(str) + " | " + obs["cell_ontology_class"].astype(str)).values

    # AB: the cell class of the broad cell type, and the dentate gyrus subclass as its own class
    classes = obs["broad_cell_type"].astype(str).map(settings["allen_cell_classes"]).fillna("").values.astype(object)
    subclass = obs["cell_ontology_class"].astype(str).str.split("_", n=1).str[1].values
    classes[subclass == settings["allen_dentate_gyrus_subclass"]] = settings["allen_dentate_gyrus_subclass"]
    return classes.astype(str)


def load_split(mdata_path: str, dataset: str, settings) -> dict:
    """The cell table, gene and junction tables, expression counts, junction read counts (both single precision),
    cell types and tissues of one MuData file."""
    with h5py.File(mdata_path, "r") as handle:
        obs = read_elem(handle["obs"])
        gene_var = read_elem(handle["mod/rna/var"])
        junction_var = read_elem(handle["mod/splicing/var"])
        expression = read_csr_group(handle["mod/rna/X"], dtype=None)
        junction_reads = read_csr_group(handle["mod/splicing/layers/cell_by_junction_matrix"], dtype=None)

    # AB has no tissue column: every cell is from the brain
    tissue = obs["tissue"].astype(str).values if "tissue" in obs else np.array(["brain"] * len(obs))

    return dict(obs=obs,
                gene_var=gene_var,
                junction_var=junction_var,
                expression=expression.astype(np.float32),
                junction_reads=junction_reads.astype(np.float32),
                cell_type=cell_types(obs, dataset, settings),
                tissue=tissue)


def choose_features(train: dict, kept_cells: np.ndarray, settings) -> tuple:
    """The most variable genes (over the kept training cells), the junctions of those genes, and the median read
    total of a kept training cell over those junctions."""
    adata = ad.AnnData(X=train["expression"][kept_cells].copy())
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=settings["n_top_genes"])
    variable_genes = adata.var.highly_variable.values

    # The junctions of those genes
    gene_ids = set(train["gene_var"].gene_id.astype(str).values[variable_genes])
    kept_junctions = train["junction_var"].gene_id.astype(str).isin(gene_ids).values

    # The median junction read total of a kept training cell
    reads = train["junction_reads"][kept_cells][:, kept_junctions]
    median_total = float(np.median(np.asarray(reads.sum(1)).ravel()))
    return variable_genes, kept_junctions, median_total


def split_training_cells(kept_cells: np.ndarray, seed: int, validation_fraction: float) -> dict:
    """The kept training cells split at random into a training and a validation part (each in file order)."""
    permuted = np.random.default_rng(seed).permutation(np.flatnonzero(kept_cells))
    n_validation = int(round(validation_fraction * len(permuted)))
    return {"train": np.sort(permuted[n_validation:]), "val": np.sort(permuted[:n_validation])}


def expression_file(split: dict, rows: np.ndarray, obs: pd.DataFrame, variable_genes: np.ndarray) -> ad.AnnData:
    """The expression input of some cells: counts in layers["counts"], log1p(normalize_total) in X."""
    genes = ad.AnnData(X=split["expression"][rows][:, variable_genes].copy(), obs=obs,
                       var=split["gene_var"][variable_genes].copy())
    genes.layers["counts"] = genes.X.copy()
    sc.pp.normalize_total(genes)
    sc.pp.log1p(genes)
    return genes


def junction_file(split: dict, rows: np.ndarray, obs: pd.DataFrame, kept_junctions: np.ndarray,
                  median_total: float) -> ad.AnnData:
    """The junction input of some cells: read counts, log1p of the depth-scaled counts, and PSI within each ATSE."""
    reads = split["junction_reads"][rows][:, kept_junctions].tocsr()

    # X: log1p of the reads scaled to the median training cell total
    totals = np.asarray(reads.sum(1)).ravel()
    scaled = (sp.diags(median_total / np.maximum(totals, 1)) @ reads).tocsr()
    scaled.data = np.log1p(scaled.data)

    # PSI: reads / ATSE total on the stored entries (0 elsewhere)
    atses = split["junction_var"].event_id.astype(str).values[kept_junctions]
    atse_index = pd.factorize(atses)[0]
    junction_to_atse = sp.csr_matrix((np.ones(len(atses)), (np.arange(len(atses)), atse_index)))
    atse_totals = (reads @ junction_to_atse).tocsr()
    entries = reads.tocoo()
    denominators = np.asarray(atse_totals[entries.row, atse_index[entries.col]]).ravel()
    psi = sp.csr_matrix((entries.data / np.maximum(denominators, 1), (entries.row, entries.col)), shape=reads.shape)

    # The AnnData, with the junction's ATSE as its intron group
    var = pd.DataFrame({"intron_group": atses,
                        "gene_id": split["junction_var"].gene_id.astype(str).values[kept_junctions]},
                       index=split["junction_var"].index.astype(str)[kept_junctions])
    junctions = ad.AnnData(X=scaled, obs=obs.copy(), var=var)
    junctions.layers["counts"] = reads
    junctions.layers["psi"] = psi
    return junctions


def write_part(name: str, split: dict, rows: np.ndarray, features: tuple, out_dir: str) -> None:
    """Write the expression and junction files of one part of the cells."""
    variable_genes, kept_junctions, median_total = features
    obs = pd.DataFrame({"cell_type": split["cell_type"][rows],
                        "tissue": split["tissue"][rows],
                        "mouse.id": split["obs"]["mouse.id"].astype(str).values[rows],
                        "data_partition": name},
                       index=split["obs"].index.astype(str)[rows])

    genes = expression_file(split, rows, obs, variable_genes)
    junctions = junction_file(split, rows, obs, kept_junctions, median_total)
    genes.write_h5ad(os.path.join(out_dir, f"adata_GE_3000_{name}.h5ad"))
    junctions.write_h5ad(os.path.join(out_dir, f"adata_TU_3000_{name}.h5ad"))
    log(TAG, f"{name}: expression {genes.shape}, junctions {junctions.shape}")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--train_mdata", required=True, help="the dataset's training MuData (.h5mu)")
    parser.add_argument("--test_mdata", required=True, help="the dataset's test MuData (.h5mu)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=setting("training.splicing_baselines.input_split_seed"),
                        help="the random split of the training cells into training and validation")
    return parser.parse_args()


def main():
    """Choose the cells, genes and junctions, then write the three parts and the tables."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_tuvi_trvi_inputs.json")

    # The cell types with enough training cells, the genes and junctions
    train = load_split(arguments.train_mdata, arguments.dataset, SETTINGS)
    type_counts = pd.Series(train["cell_type"]).value_counts()
    kept_types = [name for name, n in type_counts.items() if n >= SETTINGS["min_type_cells"] and name != ""]
    kept_cells = np.isin(train["cell_type"], kept_types)
    features = choose_features(train, kept_cells, SETTINGS)
    variable_genes, kept_junctions, median_total = features
    log(TAG, f"{arguments.dataset}: {len(kept_types)} cell types, {variable_genes.sum()} genes, "
             f"{kept_junctions.sum():,} junctions in {train['junction_var'].event_id[kept_junctions].nunique():,} "
             f"ATSEs, median junction reads per cell {median_total:.0f}")

    # The training and validation parts, then the test cells of the kept types
    parts = split_training_cells(kept_cells, arguments.seed, SETTINGS["validation_fraction"])
    for name, rows in parts.items():
        write_part(name, train, rows, features, arguments.out_dir)
    del train
    test = load_split(arguments.test_mdata, arguments.dataset, SETTINGS)
    write_part("test", test, np.flatnonzero(np.isin(test["cell_type"], kept_types)), features, arguments.out_dir)

    # The kept cell types and the gene selection
    pd.Series(kept_types).to_csv(os.path.join(arguments.out_dir, "cell_types.tsv"), sep="\t", index=False)
    np.save(os.path.join(arguments.out_dir, "full_3000_hvg_annotation.npy"), variable_genes)


if __name__ == "__main__":
    main()

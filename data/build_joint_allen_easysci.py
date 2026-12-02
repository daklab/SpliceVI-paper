#!/usr/bin/env python3
"""The training files of the joint AB + EasySci model and of the EasySci-only model.

The joint file stacks the AB training cells (single-cell, full length) and the EasySci training-nuclei metacells
(single-nucleus, 3' end) in one MuData, with the technology as the batch covariate of the joint model. Both inputs
share the same genes and junctions in the same order (checked). The joint file keeps:
- rna: the length_norm layer (AB: length-normalized counts, EasySci: UMI counts), also stored as X, with AB's genes
- splicing: the junc_ratio (also stored as X), cell_by_junction_matrix, cell_by_cluster_matrix and psi_mask layers
- obs: technology, dataset, broad_cell_type and condition (the EasySci condition, "AB" for the AB cells), with cell
  names prefixed by the dataset ("AB:<cell>", "EasySci:<metacell>")
- obsm X_library_size: the row sums of length_norm, in the MuData and in its rna modality

The EasySci-only file is the joint file restricted to its EasySci metacells, read back from the written joint file, so
the EasySci-only model sees exactly the joint model's EasySci data and differs only by never seeing AB.

Inputs: the AB training MuData (train_70_30_AB_ONLY_....h5mu, data/build_mudata.py --split) and the EasySci
training-nuclei MuData (easysci_v2_mdata_in80_1000_2026-10-24.h5mu, data/build_mudata.py).
Outputs: the joint file, the EasySci-only file and a run record per output file.

Usage:
    python data/build_joint_allen_easysci.py --allen <train_70_30_AB_ONLY_....h5mu> \\
        --easysci <easysci_v2_mdata_in80_1000_2026-10-24.h5mu> \\
        --output <run>/data/joint_allen_easysci/joint_allen_easysci.h5mu \\
        --easysci_only_output <run>/data/joint_allen_easysci/easysci_only.h5mu
"""
import argparse
import os

import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.celltypes import set_easysci_cell_types
from common.messages import log
from common.run_records import write_run_record

TAG = "JOINT FILE"

# The splicing layers the models read, and the technology label of each atlas (the joint model's batch covariate)
SPLICING_LAYERS = ["junc_ratio", "cell_by_junction_matrix", "cell_by_cluster_matrix", "psi_mask"]
ALLEN_TECHNOLOGY = "scRNA_SmartSeq_AB"
EASYSCI_TECHNOLOGY = "snRNA_EasySci"


def slim_modality(adata: ad.AnnData, layers: list, var: pd.DataFrame, obs: pd.DataFrame, x_layer: str) -> ad.AnnData:
    """A copy of one modality with only the given layers (sparse), the given cell and feature tables, and X set to
    the layer x_layer."""
    slim = ad.AnnData(X=sp.csr_matrix(adata.layers[x_layer]),
                      obs=obs.copy(),
                      var=var.copy(),
                      layers={name: sp.csr_matrix(adata.layers[name]) for name in layers})
    return slim


def cell_table(names, technology: str, dataset: str, cell_types, conditions) -> pd.DataFrame:
    """The joint file's cell table for one atlas, with cell names prefixed by the dataset."""
    return pd.DataFrame({"technology": technology,
                         "dataset": dataset,
                         "broad_cell_type": cell_types,
                         "condition": conditions},
                        index=pd.Index([f"{dataset}:{name}" for name in names]))


def read_inputs(allen_path: str, easysci_path: str):
    """Both training MuData files, with the EasySci cell types made from Main_cluster_name and the shared feature
    order checked."""
    log(TAG, "reading AB ...")
    allen = mu.read_h5mu(allen_path)
    log(TAG, f"AB: {allen.n_obs} cells")

    # EasySci cell types (common/celltypes.py) and conditions, as plain strings
    log(TAG, "reading EasySci ...")
    easysci = mu.read_h5mu(easysci_path)
    assert (easysci.obs["Main_cluster_name"].astype(str).str.strip() != "").all(), "EasySci metacells without a type"

    set_easysci_cell_types(easysci)
    for column in ("broad_cell_type", "Type"):
        easysci.obs[column] = easysci.obs[column].astype(str)
    log(TAG, f"EasySci: {easysci.n_obs} metacells")

    # The same genes and junctions in the same order
    allen_genes = allen["rna"].var["gene_id"].astype(str).values
    if not np.array_equal(allen_genes, easysci["rna"].var["gene_id"].astype(str).values):
        raise ValueError("gene_id order differs between AB and EasySci")
    if not np.array_equal(allen["splicing"].var_names.values, easysci["splicing"].var_names.values):
        raise ValueError("junction order differs between AB and EasySci")
    return allen, easysci


def stack_modality(allen, easysci, modality: str, layers: list, x_layer: str, cells: tuple) -> ad.AnnData:
    """One modality of the joint file: the AB cells over the EasySci metacells, with AB's feature table."""
    var = allen[modality].var
    parts = [slim_modality(allen[modality], layers, var, cells[0], x_layer),
             slim_modality(easysci[modality], layers, var, cells[1], x_layer)]
    stacked = ad.concat(parts, join="inner", merge="first")
    stacked.var = var.copy()
    return stacked


def build_joint(allen, easysci) -> mu.MuData:
    """The joint MuData: both modalities stacked, the shared cell table and the library sizes."""
    # The cell table of each atlas
    allen_cells = cell_table(allen.obs_names, ALLEN_TECHNOLOGY, "AB",
                             allen.obs["broad_cell_type"].astype(str).values, "AB")
    easysci_cells = cell_table(easysci.obs_names, EASYSCI_TECHNOLOGY, "EasySci",
                               easysci.obs["broad_cell_type"].values, easysci.obs["Type"].values)
    cells = (allen_cells, easysci_cells)

    # Both modalities, AB cells first
    rna = stack_modality(allen, easysci, "rna", ["length_norm"], "length_norm", cells)
    splicing = stack_modality(allen, easysci, "splicing", SPLICING_LAYERS, "junc_ratio", cells)
    joint = mu.MuData({"rna": rna, "splicing": splicing})

    # The shared cell table, in the MuData's cell order
    obs = pd.concat([allen_cells, easysci_cells])
    for column in obs.columns:
        joint.obs[column] = obs.loc[joint.obs_names, column].values

    # Library size: the row sum of length_norm, the definition both inputs use
    library_size = np.asarray(joint["rna"].layers["length_norm"].sum(axis=1)).ravel()
    joint.obsm["X_library_size"] = library_size.reshape(-1, 1)
    joint["rna"].obsm["X_library_size"] = library_size.reshape(-1, 1)

    technology = joint.obs.technology
    medians = pd.Series(library_size).groupby(technology.values).median().round(0).to_dict()
    log(TAG, f"joint: {joint.n_obs} cells and metacells; per technology {technology.value_counts().to_dict()}")
    log(TAG, f"library size median per technology: {medians}")
    return joint


def write_joint(allen_path: str, easysci_path: str, output: str) -> None:
    """Build the joint file and write it."""
    allen, easysci = read_inputs(allen_path, easysci_path)
    joint = build_joint(allen, easysci)
    del allen, easysci

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    joint.write(output)
    log(TAG, f"wrote {output}")


def write_easysci_only(joint_path: str, output: str) -> None:
    """The EasySci metacells of the written joint file, as their own MuData."""
    joint = mu.read_h5mu(joint_path)
    keep = (joint.obs["technology"].astype(str) == EASYSCI_TECHNOLOGY).values
    easysci = joint[keep].copy()
    log(TAG, f"EasySci-only: {keep.sum()} of the joint file's {joint.n_obs} cells and metacells")

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    easysci.write(output)
    log(TAG, f"wrote {output}")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allen", required=True, help="AB training MuData (.h5mu)")
    parser.add_argument("--easysci", required=True, help="EasySci training-nuclei MuData (.h5mu)")
    parser.add_argument("--output", required=True, help="joint training file (.h5mu)")
    parser.add_argument("--easysci_only_output", required=True, help="EasySci-only training file (.h5mu)")
    return parser.parse_args()


def main():
    """Write the joint file, then its EasySci part."""
    arguments = parse_arguments()

    # One run record per output file
    for output in (arguments.output, arguments.easysci_only_output):
        write_run_record(os.path.dirname(os.path.abspath(output)), vars(arguments),
                         file_name=f"run_info_{os.path.basename(output).split('.')[0]}.json")

    write_joint(arguments.allen, arguments.easysci, arguments.output)
    write_easysci_only(arguments.output, arguments.easysci_only_output)


if __name__ == "__main__":
    main()

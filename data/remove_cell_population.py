#!/usr/bin/env python3
"""A training MuData with one cell population (a "tissue | broad cell type" pair) removed, for training models that
never see that population ("leave one cell population out").

Everything else (genes, junctions, layers, obsm, uns) is carried over unchanged for the kept cells, and the removed
population is recorded in uns["loco_heldout"] (the name the original files use). Before writing, the script checks that
    - no cell of the removed population is left,
    - the kept cells' read counts (row sums of both count layers) and a sample of 500 cells' PSI equal the input's,
    - the expression and splicing modalities keep the same cells in the same order.
It also prints the population PSI of the reduced file, which the trained model should report when it sets its
population PSI from the training data.

Usage:
    python data/remove_cell_population.py --input <train.h5mu> --output <reduced.h5mu> --population "Spleen | B CELL"
"""
import argparse
import os

import mudata as mu
import numpy as np
import scipy.sparse as sp

from common.messages import log
from common.run_records import write_run_record

TAG = "REMOVE POPULATION"
COUNT_LAYERS = ("cell_by_junction_matrix", "cell_by_cluster_matrix")


def population_labels(mdata) -> np.ndarray:
    """The "tissue | broad cell type" label of every cell."""
    return (mdata.obs["tissue"].astype(str) + " | " + mdata.obs["broad_cell_type"].astype(str)).values


def dense(matrix) -> np.ndarray:
    """A sparse or dense matrix as a dense array."""
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def population_psi(splicing) -> np.ndarray:
    """Read-weighted PSI of every junction over all cells (0 for junctions whose ATSE has no reads)."""
    junction_reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_junction_matrix"]).sum(0)).ravel()
    atse_reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"]).sum(0)).ravel()
    psi = np.zeros_like(junction_reads, dtype=float)
    return np.divide(junction_reads, atse_reads, out=psi, where=atse_reads > 0)


def check_reduced(full, reduced, kept_rows: np.ndarray, population: str) -> None:
    """Assert that the reduced MuData holds exactly the kept cells of the full one, unchanged."""
    assert not (population_labels(reduced) == population).any(), "cells of the removed population remain"

    full_splicing, reduced_splicing = full["splicing"], reduced["splicing"]
    for layer in COUNT_LAYERS:
        reduced_sums = np.asarray(sp.csr_matrix(reduced_splicing.layers[layer]).sum(1)).ravel()
        full_sums = np.asarray(sp.csr_matrix(full_splicing.layers[layer])[kept_rows].sum(1)).ravel()
        assert np.array_equal(reduced_sums, full_sums), f"row sums of {layer} differ"

    # PSI of a fixed random sample of 500 kept cells
    sample = np.random.default_rng(0).choice(reduced.n_obs, 500, replace=False)
    reduced_psi = dense(reduced_splicing.layers["junc_ratio"][sample])
    full_psi = dense(full_splicing.layers["junc_ratio"][kept_rows[sample]])
    assert np.array_equal(reduced_psi, full_psi), "PSI of the sampled cells differs"

    same_order = np.array_equal(reduced["rna"].obs_names.values, full["rna"].obs_names.values[kept_rows])
    assert same_order, "cell order differs"


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="training MuData (.h5mu)")
    parser.add_argument("--output", required=True, help="reduced MuData (.h5mu)")
    parser.add_argument("--population", required=True, help='"tissue | broad cell type", for example "Spleen | B CELL"')
    arguments = parser.parse_args()
    return arguments


def main():
    """Remove the population, check the result and write it."""
    arguments = parse_arguments()
    write_run_record(os.path.dirname(os.path.abspath(arguments.output)), vars(arguments),
                     file_name=f"run_info_{os.path.basename(arguments.output).split('.')[0]}.json")

    # Remove the population
    full = mu.read_h5mu(arguments.input)
    removed = population_labels(full) == arguments.population
    log(TAG, f"{arguments.population}: removing {removed.sum()} of {full.n_obs} training cells")
    assert removed.sum() > 0, "no cell of this population in the input"

    reduced = full[~removed].copy()
    assert reduced.n_obs == full.n_obs - removed.sum()

    # Check that the kept cells are unchanged
    check_reduced(full, reduced, np.flatnonzero(~removed), arguments.population)

    # Report how much the population PSI moves without the removed cells
    reduced_psi, full_psi = population_psi(reduced["splicing"]), population_psi(full["splicing"])
    largest_change = np.abs(reduced_psi - full_psi).max()
    log(TAG, f"reduced population PSI: {int((reduced_psi > 0).sum())} junctions with reads, mean "
             f"{reduced_psi.mean():.4f} (full training set {full_psi.mean():.4f}, "
             f"largest difference {largest_change:.4f})")

    reduced.uns["loco_heldout"] = arguments.population
    reduced.write(arguments.output)
    log(TAG, f"wrote {arguments.output}, all checks passed")


if __name__ == "__main__":
    main()

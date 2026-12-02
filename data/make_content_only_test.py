#!/usr/bin/env python3
"""Content-only copy of a test MuData, for the presence-versus-content test (Test 2, "resampled PSI").

Every cell keeps exactly which ATSEs have reads and how many reads each ATSE has, but its own junction usage is
replaced by a draw around the population usage. A model that reads only which junctions are detected scores the same
on this copy as on the real data, and a model that reads junction usage loses its cell-type structure.

Construction:
    psi_mask and cell_by_cluster_matrix (each cell's ATSE read totals, repeated on every junction of the ATSE) are
    left byte-identical. For every (cell, ATSE with reads) the junction reads are redrawn as
    Multinomial(n = the cell's ATSE total, p = the ATSE's population PSI), the read-weighted mean PSI over all cells
    of the file. cell_by_junction_matrix and X (its copy) are rebuilt from the draws, and junc_ratio is recomputed as
    reads / total where the ATSE has reads and left as it is elsewhere. Everything else (rna, obs, var, obsm) is
    copied unchanged. The seed and the construction are recorded in mod/splicing/uns.

Checks after writing (the script exits with status 2 if any fails):
    1. psi_mask and cell_by_cluster_matrix are bit-identical to the input.
    2. The new junction reads of every (cell, ATSE) add up to the ATSE total, and X equals the new junction reads.
    3. The population PSI of every junction is kept (correlation above 0.999, only binomial noise).
    4. On sampled cells, the new PSI sums to 1 within every ATSE with reads and is unchanged elsewhere.
    5. The cell-specific part of PSI (each cell's PSI minus the population PSI) is gone. Its correlation between the
       original and the new file is below 0.05, as between two unrelated cells.
    6. The seed and construction written to uns are reported.

Usage:
    python data/make_content_only_test.py --input <test.h5mu> --output <content_only_test.h5mu>
    (seed: config/settings.yaml, data.content_only_seed)
"""
import argparse
import os
import shutil
import sys

import h5py
import numpy as np
import scipy.sparse as sp
from anndata.io import read_elem

from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "CONTENT ONLY"
ROWS_PER_BLOCK = 2000            # cells per block when rewriting junc_ratio
ENTRIES_PER_COMPARISON = 40_000_000
CONSTRUCTION = "content_only_multinomial_population_psi"


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------

def row_of_each_entry(indptr: np.ndarray) -> np.ndarray:
    """Row index of every stored entry of a CSR matrix."""
    return np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr))


def datasets_equal(a, b) -> bool:
    """Two 1-d h5py datasets hold the same values (compared in blocks)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    for start in range(0, a.shape[0], ENTRIES_PER_COMPARISON):
        stop = min(start + ENTRIES_PER_COMPARISON, a.shape[0])
        if not np.array_equal(a[start:stop], b[start:stop]):
            return False
    return True


def write_scalar(uns, key: str, value, encoding: str) -> None:
    """Write one scalar into an AnnData uns group, in the encoding anndata reads back."""
    if key in uns:
        del uns[key]
    dataset = uns.create_dataset(key, data=value)
    dataset.attrs["encoding-type"] = encoding
    dataset.attrs["encoding-version"] = "0.2.0"


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation, or NaN when either vector is constant."""
    if x.std() < 1e-12 or y.std() < 1e-12:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


# ----------------------------------------------------------------------------------------------------------------------
# Reading and the population PSI
# ----------------------------------------------------------------------------------------------------------------------

def read_splicing_counts(path: str) -> dict:
    """The splicing modality's junction table, size, both count layers (as CSR arrays) and the stored dtypes."""
    with h5py.File(path, "r") as handle:
        splicing = handle["mod"]["splicing"]
        atse_layer = splicing["layers"]["cell_by_cluster_matrix"]
        junction_layer = splicing["layers"]["cell_by_junction_matrix"]
        counts = dict(
            var=read_elem(splicing["var"]),
            shape=splicing["layers"]["junc_ratio"].shape,
            atse_indptr=np.asarray(atse_layer["indptr"][:], np.int64),
            atse_indices=np.asarray(atse_layer["indices"][:], np.int64),
            atse_data=np.asarray(atse_layer["data"][:], np.int64),
            junction_indptr=np.asarray(junction_layer["indptr"][:], np.int64),
            junction_indices=np.asarray(junction_layer["indices"][:], np.int64),
            junction_data=np.asarray(junction_layer["data"][:], np.int64),
            junction_dtypes={key: junction_layer[key].dtype for key in ("data", "indices", "indptr")},
            x_dtypes={key: splicing["X"][key].dtype for key in ("data", "indices", "indptr")},
        )
    return counts


def atse_totals_per_cell(counts: dict, atse_codes: np.ndarray, n_cells: int, n_atses: int) -> np.ndarray:
    """(cells x ATSEs) read totals from cell_by_cluster_matrix, checking that every junction of an ATSE carries the
    same total within a cell."""
    rows = row_of_each_entry(counts["atse_indptr"])
    atses = atse_codes[counts["atse_indices"]]
    values = counts["atse_data"].astype(np.int32)

    totals = np.zeros((n_cells, n_atses), dtype=np.int32)
    smallest = np.full((n_cells, n_atses), np.iinfo(np.int32).max, dtype=np.int32)
    np.maximum.at(totals, (rows, atses), values)
    np.minimum.at(smallest, (rows, atses), values)

    observed = totals > 0
    same_total = np.array_equal(totals[observed], smallest[observed])

    assert same_total, "an ATSE's junctions carry different totals within a cell"

    return totals


def population_psi(counts: dict, atse_codes: np.ndarray, totals: np.ndarray, n_junctions: int, n_atses: int):
    """Read-weighted PSI of every junction over all cells, and each junction's ATSE read total over all cells."""
    # Reads per junction and per ATSE, summed over all cells
    junction_reads = np.bincount(counts["junction_indices"], weights=counts["junction_data"].astype(np.float64),
                                 minlength=n_junctions)
    atse_reads = totals.astype(np.int64).sum(0).astype(np.float64)
    atse_reads_per_junction = atse_reads[atse_codes]

    # The population PSI: junction reads over ATSE reads
    psi = np.divide(junction_reads, atse_reads_per_junction, out=np.zeros(n_junctions),
                    where=atse_reads_per_junction > 0)

    # Within every ATSE with reads, the population PSI adds up to 1
    sums = np.bincount(atse_codes, weights=psi, minlength=n_atses)
    assert np.allclose(sums[atse_reads > 0], 1.0, atol=1e-9), "population PSI does not sum to 1 within ATSEs"

    return psi, atse_reads_per_junction


# ----------------------------------------------------------------------------------------------------------------------
# Redrawing the junction reads
# ----------------------------------------------------------------------------------------------------------------------

def redraw_junction_reads(totals: np.ndarray, psi: np.ndarray, atse_codes: np.ndarray, n_junctions: int,
                          rng: np.random.Generator) -> np.ndarray:
    """(cells x junctions) junction reads drawn as Multinomial(ATSE total, population PSI) for every cell and ATSE.

    The multinomial is drawn as a chain of binomials, ATSE by ATSE in order and junction by junction within an ATSE:
    each junction takes Binomial(reads still unassigned, its share of the PSI still unassigned), and the last
    junction takes the rest.
    """
    n_cells, n_atses = totals.shape
    order = np.argsort(atse_codes, kind="stable")
    bounds = np.searchsorted(atse_codes[order], np.arange(n_atses + 1))
    new_reads = np.zeros((n_cells, n_junctions), dtype=np.int32)

    for atse in range(n_atses):
        junctions = order[bounds[atse]:bounds[atse + 1]]
        cell_totals = totals[:, atse]

        # An ATSE with one junction: that junction gets every read
        if len(junctions) == 1:
            new_reads[:, junctions[0]] = cell_totals
            continue

        # Otherwise a chain of binomials over the junctions, the last one taking the reads left
        remaining_reads = cell_totals.astype(np.int64).copy()
        remaining_psi = 1.0
        for junction, junction_psi in zip(junctions[:-1], psi[junctions[:-1]]):
            if remaining_psi > 1e-12:
                share = min(max(junction_psi / remaining_psi, 0.0), 1.0)
            else:
                share = 0.0
            drawn = rng.binomial(remaining_reads, share)
            new_reads[:, junction] = drawn
            remaining_reads -= drawn
            remaining_psi -= junction_psi
        new_reads[:, junctions[-1]] = remaining_reads

        if atse % 5000 == 0:
            log(TAG, f"  ATSE {atse}/{n_atses}")
    return new_reads


# ----------------------------------------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------------------------------------

def rewrite_splicing(path: str, new_reads: np.ndarray, totals: np.ndarray, atse_codes: np.ndarray, counts: dict,
                     seed: int, source: str) -> None:
    """Replace junc_ratio, cell_by_junction_matrix and X of the copied file with the redrawn values, and record the
    construction in uns."""
    n_cells = totals.shape[0]
    with h5py.File(path, "r+") as handle:
        splicing = handle["mod"]["splicing"]

        # PSI from the new reads where the ATSE has reads, and the original value elsewhere
        psi_dataset = splicing["layers"]["junc_ratio"]
        for start in range(0, n_cells, ROWS_PER_BLOCK):
            stop = min(start + ROWS_PER_BLOCK, n_cells)
            denominators = totals[start:stop][:, atse_codes].astype(np.float64)
            original = np.asarray(psi_dataset[start:stop])
            new = new_reads[start:stop].astype(np.float64)

            has_reads = denominators > 0
            recomputed = new / np.where(has_reads, denominators, 1.0)
            psi_dataset[start:stop] = np.where(has_reads, recomputed, original)
        log(TAG, "junc_ratio written")

        # The junction reads, in the same layer and in X, with the dtypes of the input
        sparse_reads = sp.csr_matrix(new_reads)
        sparse_reads.sort_indices()
        log(TAG, f"new cell_by_junction_matrix: {sparse_reads.nnz:,} stored entries "
                 f"(was {int(counts['junction_indptr'][-1]) if len(counts['junction_indptr']) else 0:,})")

        for group_name, dtypes in (("layers/cell_by_junction_matrix", counts["junction_dtypes"]),
                                   ("X", counts["x_dtypes"])):
            group = splicing[group_name]
            for key in ("data", "indices", "indptr"):
                del group[key]
            group.create_dataset("data", data=sparse_reads.data.astype(dtypes["data"]))
            group.create_dataset("indices", data=sparse_reads.indices.astype(dtypes["indices"]))
            group.create_dataset("indptr", data=sparse_reads.indptr.astype(dtypes["indptr"]))
            log(TAG, f"  {group_name} rewritten")

        # Record the construction
        uns = splicing.require_group("uns")
        write_scalar(uns, "splicing_shuffle_seed", np.int64(seed), "numeric-scalar")
        write_scalar(uns, "splicing_shuffle_mode", np.bytes_(CONSTRUCTION), "string")
        write_scalar(uns, "splicing_shuffle_source", np.bytes_(os.path.basename(source)), "string")
        write_scalar(uns, "splicing_shuffle_arrays",
                     np.bytes_("layers/junc_ratio,layers/cell_by_junction_matrix,X "
                               "(psi_mask and cell_by_cluster_matrix untouched)"),
                     "string")


# ----------------------------------------------------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------------------------------------------------

def finite(values) -> np.ndarray:
    """The finite entries of a list of numbers, as an array."""
    values = np.asarray(values)
    return values[np.isfinite(values)]


def verify(input_path, output_path, totals, psi, atse_reads_per_junction, atse_codes, seed, verify_cells,
           min_atse_reads) -> bool:
    """Run checks 1-6 of the module docstring. True when all pass."""
    n_cells, n_atses = totals.shape
    n_junctions = len(atse_codes)
    log(TAG, "checks")
    all_passed = True

    with h5py.File(input_path, "r") as input_handle, h5py.File(output_path, "r") as output_handle:
        splicing_in, splicing_out = input_handle["mod"]["splicing"], output_handle["mod"]["splicing"]

        # 1. Detection pattern and depth unchanged
        unchanged = all(datasets_equal(splicing_in[layer][key], splicing_out[layer][key])
                        for layer in ("layers/psi_mask", "layers/cell_by_cluster_matrix")
                        for key in ("data", "indices", "indptr"))
        log(TAG, f"1. psi_mask and cell_by_cluster_matrix bit-identical to the input: {unchanged}")
        all_passed &= unchanged

        # 2. New junction reads add up to the ATSE totals, and X is the same matrix
        new_layer = splicing_out["layers/cell_by_junction_matrix"]
        indptr = np.asarray(new_layer["indptr"][:], np.int64)
        indices = np.asarray(new_layer["indices"][:], np.int64)
        data = np.asarray(new_layer["data"][:], np.int64)

        sums = np.zeros((n_cells, n_atses), dtype=np.int64)
        np.add.at(sums, (row_of_each_entry(indptr), atse_codes[indices]), data)
        totals_match = np.array_equal(sums, totals.astype(np.int64))
        log(TAG, f"2. within-ATSE sums of the new junction counts equal every (cell, ATSE) total: {totals_match}")
        all_passed &= totals_match

        new_x = splicing_out["X"]
        x_matches = all(datasets_equal(new_layer[key], new_x[key]) for key in ("data", "indices", "indptr"))
        log(TAG, f"2. X equals the new cell_by_junction_matrix: {x_matches}")
        all_passed &= x_matches

        # 3. Population PSI kept
        new_junction_reads = np.bincount(indices, weights=data.astype(np.float64), minlength=n_junctions)
        with_reads = atse_reads_per_junction > 0
        new_psi = np.divide(new_junction_reads, atse_reads_per_junction, out=np.zeros(n_junctions), where=with_reads)
        psi_correlation = np.corrcoef(psi[with_reads], new_psi[with_reads])[0, 1]
        largest_change = np.abs(psi[with_reads] - new_psi[with_reads]).max()
        log(TAG, f"3. population PSI kept: correlation old vs new {psi_correlation:.6f}, largest change "
                 f"{largest_change:.4f} (binomial noise only)")
        all_passed &= psi_correlation > 0.999

        # 4. On sampled cells: PSI sums to 1 within every ATSE with reads, unchanged where the ATSE has none
        cells = np.sort(np.random.default_rng(seed + 1).choice(n_cells, size=min(verify_cells, n_cells), replace=False))
        psi_before = np.asarray(splicing_in["layers/junc_ratio"][cells, :])
        psi_after = np.asarray(splicing_out["layers/junc_ratio"][cells, :])
        cell_totals = totals[cells]
        # Sum the new PSI of every sampled cell within each ATSE
        cell_of_entry = np.repeat(np.arange(len(cells)), n_junctions)
        atse_of_entry = np.tile(atse_codes, len(cells))
        row_sums = np.zeros((len(cells), n_atses))
        np.add.at(row_sums, (cell_of_entry, atse_of_entry), psi_after.ravel())
        without_reads = cell_totals[:, atse_codes] == 0
        psi_consistent = (np.allclose(row_sums[cell_totals > 0], 1.0, atol=1e-6)
                          and np.array_equal(psi_after[without_reads], psi_before[without_reads]))
        log(TAG, f"4. new junc_ratio sums to 1 within every observed ATSE and is unchanged on unobserved ones "
                 f"({len(cells)} sampled cells): {psi_consistent}")
        all_passed &= psi_consistent

        # 5. The cell-specific part of PSI is gone. It is measured after subtracting the read-weighted population PSI,
        # over the ATSEs the cell has enough reads on: centring on the plain column mean of junc_ratio would count
        # cells without reads as zeros and leave the shared "which junction dominates" structure in.
        partner = np.random.default_rng(seed + 2).permutation(len(cells))
        raw, against_population, cell_specific, unrelated = [], [], [], []
        for position in range(len(cells)):
            enough_reads = cell_totals[position][atse_codes] >= min_atse_reads
            if enough_reads.sum() < 30:
                continue
            before, after = psi_before[position][enough_reads], psi_after[position][enough_reads]
            other_cell, population = psi_before[partner[position]][enough_reads], psi[enough_reads]
            raw.append(correlation(before, after))
            against_population.append(correlation(before, population))
            cell_specific.append(correlation(before - population, after - population))
            unrelated.append(correlation(before - population, other_cell - population))

        raw, against_population = finite(raw), finite(against_population)
        cell_specific, unrelated = finite(cell_specific), finite(unrelated)
        log(TAG, f"5. cell-level PSI ({len(raw)} cells, ATSEs >= {min_atse_reads} reads): median correlation original "
                 f"vs new {np.median(raw):+.4f}, original vs population PSI {np.median(against_population):+.4f} "
                 f"(the new cell is the population PSI plus binomial noise)")
        log(TAG, f"5. cell-specific part (population PSI removed): original vs new median "
                 f"{np.median(cell_specific):+.4f}, mean {cell_specific.mean():+.4f}, original vs an unrelated cell "
                 f"{np.median(unrelated):+.4f}")
        destroyed = abs(np.median(cell_specific)) < 0.05 and abs(cell_specific.mean()) < 0.05
        log(TAG, f"5. removed (median and mean of the cell-specific correlation within 0.05 of 0): {destroyed}")
        all_passed &= destroyed

        # 6. The record in uns
        uns = splicing_out["uns"]
        log(TAG, f"6. uns: mode={uns['splicing_shuffle_mode'][()]!r} seed={int(uns['splicing_shuffle_seed'][()])}")

    log(TAG, f"all checks passed: {all_passed}")
    return all_passed


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="test MuData (.h5mu)")
    parser.add_argument("--output", required=True, help="content-only copy (.h5mu)")
    parser.add_argument("--seed", type=int, default=setting("data.content_only_seed"))
    parser.add_argument("--verify_only", action="store_true",
                        help="skip the build and run the checks on an existing --output")
    parser.add_argument("--verify_cells", type=int, default=3000, help="cells sampled for checks 4 and 5")
    parser.add_argument("--min_atse_reads", type=int, default=20, help="reads an ATSE needs to count in check 5")
    arguments = parser.parse_args()
    return arguments


def main():
    """Redraw the junction reads, write the copy and run the checks (exit status 2 if any fails)."""
    arguments = parse_arguments()
    write_run_record(os.path.dirname(os.path.abspath(arguments.output)), vars(arguments),
                     file_name=f"run_info_{os.path.basename(arguments.output).split('.')[0]}.json")

    # Counts and the ATSE of every junction (codes in sorted order of the ATSE ids)
    counts = read_splicing_counts(arguments.input)
    n_cells, n_junctions = counts["shape"]
    atse_codes = counts["var"]["event_id"].astype("category").cat.codes.values.astype(np.int64)
    n_atses = int(atse_codes.max()) + 1
    log(TAG, f"{n_cells} cells, {n_junctions} junctions, {n_atses} ATSEs, {len(counts['atse_data']):,} ATSE-total "
             f"entries, {len(counts['junction_data']):,} junction-read entries")

    # Each cell's ATSE totals and the population PSI
    totals = atse_totals_per_cell(counts, atse_codes, n_cells, n_atses)
    observed = totals > 0
    log(TAG, f"(cell, ATSE) pairs with reads: {observed.sum():,}, median ATSEs with reads per cell "
             f"{np.median(observed.sum(1)):.0f}")
    psi, atse_reads_per_junction = population_psi(counts, atse_codes, totals, n_junctions, n_atses)

    # Redraw every cell's junction reads around the population PSI
    log(TAG, "redrawing junction reads (multinomial around the population PSI, per cell and ATSE with reads)")
    new_reads = redraw_junction_reads(totals, psi, atse_codes, n_junctions, np.random.default_rng(arguments.seed))
    log(TAG, "draws done")

    # Copy the input and rewrite its splicing reads and PSI
    if arguments.verify_only:
        log(TAG, "verify only: build skipped")
    else:
        log(TAG, f"copying {arguments.input} -> {arguments.output}")
        shutil.copyfile(arguments.input, arguments.output)
        rewrite_splicing(arguments.output, new_reads, totals, atse_codes, counts, arguments.seed, arguments.input)
        log(TAG, "file complete")

    passed = verify(arguments.input, arguments.output, totals, psi, atse_reads_per_junction, atse_codes,
                    arguments.seed, arguments.verify_cells, arguments.min_atse_reads)
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()

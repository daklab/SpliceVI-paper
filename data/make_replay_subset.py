#!/usr/bin/env python3
"""A fixed random subset of the AB training cells, used as the reference ("replay") cells when the AB model's
decoders are fine-tuned on EasySci, so that the decoders keep fitting the AB data.

The subset is drawn with a fixed seed and written as a MuData with the layout of the training file. Rows are read from
the training file in blocks, so the full file is never loaded. Matrix values are stored as 32-bit floats: the counts are
whole numbers, so they are exact, and PSI values are rounded to single precision.

Usage:
    python data/make_replay_subset.py --input <AB train_70_30_AB_ONLY_....h5mu> --output <replay.h5mu>
    (number of cells and seed: config/settings.yaml, data.replay_subset)
"""
import argparse
import os

import anndata as ad
import h5py
import mudata as mu
import numpy as np
import scipy.sparse as sp
from anndata.io import read_elem

from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "REPLAY SUBSET"


def read_sparse_rows(group, rows: np.ndarray, rows_per_block: int = 2000) -> sp.csr_matrix:
    """Rows `rows` (sorted) of a CSR matrix stored in an h5py group, as float32."""
    indptr = group["indptr"][:]
    data, indices = group["data"], group["indices"]
    row_data, row_indices, new_indptr = [], [], [0]

    for start in range(0, len(rows), rows_per_block):
        block = rows[start:start + rows_per_block]

        # Read the stored entries from the block's first to last row in one go, then cut out each row
        first, last = indptr[block[0]], indptr[block[-1] + 1]
        block_data, block_indices = data[first:last], indices[first:last]
        for row in block:
            low, high = indptr[row] - first, indptr[row + 1] - first
            row_data.append(block_data[low:high])
            row_indices.append(block_indices[low:high])
            new_indptr.append(new_indptr[-1] + high - low)

    values = np.concatenate(row_data).astype(np.float32)
    return sp.csr_matrix((values, np.concatenate(row_indices), np.array(new_indptr)),
                         shape=(len(rows), group.attrs["shape"][1]))


def read_dense_rows(dataset, rows: np.ndarray, rows_per_block: int = 500) -> np.ndarray:
    """Rows `rows` (sorted) of a dense h5py dataset, as float32."""
    out = np.empty((len(rows), dataset.shape[1]), np.float32)
    for start in range(0, len(rows), rows_per_block):
        block = rows[start:start + rows_per_block]
        first, last = block[0], block[-1] + 1
        out[start:start + len(block)] = dataset[first:last][block - first]
    return out


def read_modality(handle, modality: str, rows: np.ndarray) -> ad.AnnData:
    """One modality of the MuData file, for the selected rows: X, every layer and every obsm entry."""
    group = handle["mod/" + modality]
    obs = read_elem(group["obs"]).iloc[rows]
    var = read_elem(group["var"])
    adata = ad.AnnData(X=read_sparse_rows(group["X"], rows), obs=obs, var=var)

    for name, layer in group["layers"].items():
        is_sparse = isinstance(layer, h5py.Group)
        adata.layers[name] = read_sparse_rows(layer, rows) if is_sparse else read_dense_rows(layer, rows)
    for name, values in group["obsm"].items():
        adata.obsm[name] = values[:][rows]

    log(TAG, f"{modality}: {adata.n_obs} cells x {adata.n_vars} features, layers {list(adata.layers)}")
    return adata


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="AB training MuData (.h5mu)")
    parser.add_argument("--output", required=True, help="replay subset (.h5mu)")
    parser.add_argument("--n_cells", type=int, default=setting("data.replay_subset.n_cells"))
    parser.add_argument("--seed", type=int, default=setting("data.replay_subset.seed"))
    arguments = parser.parse_args()
    return arguments


def main():
    """Draw the cells and write their subset of the training file."""
    arguments = parse_arguments()
    write_run_record(os.path.dirname(os.path.abspath(arguments.output)), vars(arguments),
                     file_name=f"run_info_{os.path.basename(arguments.output).split('.')[0]}.json")

    with h5py.File(arguments.input, "r") as handle:
        # Draw the cells, sorted so the file is read front to back
        obs = read_elem(handle["obs"])
        rows = np.sort(np.random.default_rng(arguments.seed).choice(len(obs), arguments.n_cells, replace=False))
        log(TAG, f"{arguments.n_cells} of {len(obs)} training cells (seed {arguments.seed})")

        # Both modalities, the shared cell table and the library sizes
        modalities = {name: read_modality(handle, name, rows) for name in ("rna", "splicing")}
        mdata = mu.MuData(modalities)
        mdata.obs = obs.iloc[rows].copy()
        mdata.obsm["X_library_size"] = handle["obsm/X_library_size"][:][rows]

    os.makedirs(os.path.dirname(os.path.abspath(arguments.output)), exist_ok=True)
    mdata.write(arguments.output)
    log(TAG, f"wrote {arguments.output}: {mdata.shape}")


if __name__ == "__main__":
    main()

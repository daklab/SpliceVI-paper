#!/usr/bin/env python3
"""UMAP of the EasySci training metacells in the latent space of the transfer model with fine-tuned decoders, for the
EasySci supplementary figure. That model keeps the AB model's encoders frozen, so its latent space is the AB
model's.

The latent is computed on the joint AB + EasySci training file and the EasySci metacells are kept. Each metacell is
labeled with its cell type, or with "Other EasySci types" when the type is not one of the EasySci cell types studied.
The UMAP is fitted on the standardized latent with umap-learn. The latent is computed on a GPU, whose sums are
accumulated in no fixed order, so the layout changes between runs; the coordinates shown in the paper are deposited.

Output: <out_dir>/<out_name>_umap.tsv.gz (cell, dataset, cell_type, source_label, umap1, umap2).

Usage:
    python evaluate/easysci/easysci_umap.py --model_dir <transfer model> --mdata <joint training .h5mu> --out_dir <dir>
    (UMAP settings, batch size, environment and GPU type: config/settings.yaml, evaluation.easysci_transfer.umap)
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "EASYSCI UMAP"
DEFAULTS = setting("evaluation.easysci_transfer.umap")
CELL_TYPES = setting("evaluation.splicevi_de_ds.cell_types.easysci")
OTHER_TYPES = "Other EasySci types"


def easysci_latent(model_dir: str, mdata_path: str, batch_size: int):
    """The joint latent of the EasySci metacells of the joint training file, and their cell table."""
    import mudata as mu
    import torch
    from splicevi import SPLICEVI

    mdata = mu.read_h5mu(mdata_path)
    model = SPLICEVI.load(model_dir, adata=mdata)
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")

    # The joint latent of every row, then the EasySci rows (the AB rows are labeled by technology)
    latent = model.get_latent_representation(adata=mdata, modality="joint", batch_size=batch_size)
    is_easysci = ~mdata.obs.technology.astype(str).str.contains("AB").values
    return latent[is_easysci], mdata.obs[is_easysci]


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", required=True, help="the transfer model with fine-tuned decoders")
    parser.add_argument("--mdata", required=True, help="the joint AB + EasySci training file")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--out_name", default=DEFAULTS["out_name"], help="file stem of the output")
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    arguments = parser.parse_args()
    return arguments


def main():
    """Compute the latent, fit the UMAP and write the table."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_{arguments.out_name}.json")

    # The EasySci metacells' latent, standardized per dimension, and its UMAP
    latent, obs = easysci_latent(arguments.model_dir, arguments.mdata, arguments.batch_size)
    cell_types = obs.broad_cell_type.astype(str).values
    import umap
    standardized = (latent - latent.mean(0)) / latent.std(0)
    embedding = umap.UMAP(n_neighbors=DEFAULTS["n_neighbors"], min_dist=DEFAULTS["min_dist"],
                          metric=DEFAULTS["metric"], random_state=DEFAULTS["random_state"]).fit_transform(standardized)

    # One row per metacell, cell types outside the 11 studied grouped together
    table = pd.DataFrame({"cell": obs.index.values,
                          "dataset": "EasySci",
                          "cell_type": np.where(np.isin(cell_types, CELL_TYPES), cell_types, OTHER_TYPES),
                          "source_label": cell_types,
                          "umap1": embedding[:, 0],
                          "umap2": embedding[:, 1]})
    out = os.path.join(arguments.out_dir, f"{arguments.out_name}_umap.tsv.gz")
    table.to_csv(out, sep="\t", index=False)
    log(TAG, f"{len(table):,} EasySci metacells -> {out}")
    log(TAG, "cell types: " + ", ".join(f"{name} {n}" for name, n in table.cell_type.value_counts().items()))


if __name__ == "__main__":
    main()

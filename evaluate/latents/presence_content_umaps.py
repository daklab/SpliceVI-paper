#!/usr/bin/env python3
"""UMAP coordinates of the presence-versus-content test (supplementary figures S_umaps_tms and S_umaps_allen).

For each atlas and model, one UMAP of the latent space of the real TEST input and one of the content-only input
(junction usage redrawn around the population usage, ATSE reads kept), each fitted on its own with the same settings
(never projected onto each other). Each embedding is standardized before the UMAP. scVI sees no splicing input, so
its latent space is the same on both inputs: only its real-input UMAP is made. Each model's cells are the cells it is
scored on in Figure 1 (tuVI and TRVI: the cells of the cell types they were fitted on). The 8 largest cell types of
each atlas (by TEST cells, ties by name) are listed for the figure's colours.

Inputs:
    --embeddings_dir   <dataset>_<model>.npz of export_latents.py and scQuint (cells, label, in_model for tuVI and
                       TRVI, and one array per <embedding>__<input>)
    --leafletfa_fits   the LeafletFA fits: LeafletFA enters with its live programs of seed 0, made from the fit as in
                       score_latents.py (default: config/paths.yaml tools.leafletfa_fits)
Outputs (--out_dir):
    umap_coords.tsv.gz   one row per cell, atlas, model and input: dataset, model, input, cell, label, umap1, umap2
    umap_meta.json       the UMAP settings, the input files with their MD5, the selected cell types and the cells
                         per UMAP
    run_info_umaps.json  the run record

The UMAP settings, the models (figure key -> embedding file), the number of cell types and the threads are in
config/settings.yaml, evaluation.latents.umap.

Hardware: on other hardware the whole layout changes, not only the last digits. The coordinates depend on the CPU type
and on the number of threads of numba and the linear algebra libraries, which the script fixes. The paper's are
reproduced exactly with 8 threads on an Intel Xeon E5-2690 v4 (evaluation.latents.umap threads and cpu_constraint),
with 4 or 8 SLURM CPUs, but not with 4 threads, with 2 logical CPUs, or on an AMD EPYC 9254 (an Intel Xeon Gold
6226R was tested only with 2 logical CPUs, which also fails on the Intel Xeon E5-2690 v4). The job needs at least 8
logical CPUs.

Usage:
    python evaluate/latents/presence_content_umaps.py --embeddings_dir <run>/evaluate/latents/emb \\
        --out_dir <run>/evaluate/latents/umap
"""
import argparse
import json
import os

import numba
import numpy as np
import pandas as pd
import umap
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.config import load_config, setting
from common.files import file_md5
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.score_latents import leafletfa_live, load

TAG = "UMAP"
LATENTS = setting("evaluation.latents")
SETTINGS = LATENTS["umap"]
LEAFLETFA_LIVE = "leafletfa_live"   # the embedding name standing for LeafletFA's live programs, made from the fit
COORDINATES, META = "umap_coords.tsv.gz", "umap_meta.json"   # the file names the figure reads


def umap_settings() -> dict:
    """The UMAP options, in the order the figure's source data print them."""
    return dict(n_neighbors=SETTINGS["n_neighbors"],
                min_dist=SETTINGS["min_dist"],
                metric=SETTINGS["metric"],
                random_state=SETTINGS["random_state"],
                n_components=SETTINGS["n_components"])


def model_embeddings(embeddings_dir: str, fits_dir: str, prefix: str, dataset: str, embedding: str):
    """One model's embedding file as a dictionary of arrays, and its input files with their MD5."""
    # LeafletFA: its live programs of seed 0, made from the fit and its exported embeddings
    if embedding == LEAFLETFA_LIVE:
        seed = LATENTS["leafletfa"]["seeds"][0]
        data, _ = leafletfa_live(fits_dir, prefix, dataset, seed, LATENTS)
        fit = os.path.join(fits_dir, dataset, LATENTS["leafletfa"]["fit"].format(seed=seed))
        paths = [os.path.join(fit, "fit", "fit.npz"),
                 os.path.join(fit, LATENTS["leafletfa"]["embeddings_folder"], f"{prefix}_leafletfa.npz")]

    # Every other model: its embedding file
    else:
        paths = [os.path.join(embeddings_dir, f"{prefix}_{embedding}.npz")]
        data = load(paths[0])
    return data, [dict(path=path, md5=file_md5(path)) for path in paths]


def largest_cell_types(labels: np.ndarray, n_types: int) -> list:
    """The n_types cell types with the most TEST cells (ties by name), ranked from 1."""
    counts = pd.Series(labels).value_counts()
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n_types]
    return [dict(rank=rank + 1, label=label, test_cells=int(n)) for rank, (label, n) in enumerate(top)]


def fit_umap(embedding: np.ndarray) -> np.ndarray:
    """The 2-D UMAP of a standardized embedding."""
    standardized = StandardScaler().fit_transform(embedding.astype(np.float64))
    return umap.UMAP(**umap_settings()).fit_transform(standardized)


def model_umaps(data: dict, dataset: str, key: str) -> tuple:
    """The UMAP coordinates of one model of one atlas (real input, and content-only for splicing models), and the
    cells of each UMAP."""
    # The cells the model is scored on, their labels, and whether the model sees splicing
    keep = data["in_model"].astype(bool) if "in_model" in data else np.ones(len(data["cells"]), bool)
    labels = data["label"].astype(str)
    expression_only = key in SETTINGS["expression_only"]

    # One UMAP per input: the real input, and the content-only input for models that see splicing
    tables, n_cells = [], {}
    for name in (["real"] if expression_only else ["real", "contentonly"]):
        array = data[("expression__" if expression_only else "splicing__") + name][keep]
        coordinates = fit_umap(array)
        n_cells[f"{dataset}/{key}/{name}"] = int(keep.sum())

        # One row per cell
        tables.append(pd.DataFrame(dict(dataset=dataset,
                                        model=key,
                                        input=name,
                                        cell=data["cells"][keep].astype(str),
                                        label=labels[keep],
                                        umap1=coordinates[:, 0],
                                        umap2=coordinates[:, 1])))
        log(TAG, f"{dataset} {key} {name}: {keep.sum():,} cells")
    return tables, n_cells


def all_umaps(embeddings_dir: str, fits_dir: str) -> tuple:
    """The UMAP coordinates of every atlas and model, and the run's metadata."""
    meta = dict(umap_settings=umap_settings(),
                standardize="sklearn StandardScaler on each fitted embedding",
                umap_learn=umap.__version__,
                inputs={},
                cell_types={},
                n_cells={})

    # Every model of every atlas, in the order of the figure's rows
    tables = []
    for prefix, dataset in LATENTS["datasets"].items():
        for index, (key, embedding) in enumerate(SETTINGS["models"].items()):
            data, inputs = model_embeddings(embeddings_dir, fits_dir, prefix, dataset, embedding)
            meta["inputs"][f"{dataset}/{key}"] = inputs

            # The cell types to colour: from the first model's TEST cells, the same for every model
            if index == 0:
                meta["cell_types"][dataset] = largest_cell_types(data["label"].astype(str), SETTINGS["n_cell_types"])

            # Its UMAPs
            model_tables, n_cells = model_umaps(data, dataset, key)
            tables += model_tables
            meta["n_cells"].update(n_cells)
    return pd.concat(tables, ignore_index=True), meta


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings_dir", required=True, help="folder of <dataset>_<model>.npz")
    parser.add_argument("--leafletfa_fits", default=load_config()["paths"]["tools"]["leafletfa_fits"])
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--threads", type=int, default=SETTINGS["threads"],
                        help="numba and linear algebra threads (the coordinates depend on it)")
    return parser.parse_args()


def main():
    """Fit every UMAP and write the coordinates and the metadata."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_umaps.json")

    # Every UMAP, with the numba and linear algebra threads fixed
    log(TAG, f"{arguments.threads} threads, {len(os.sched_getaffinity(0))} CPUs available")
    numba.set_num_threads(arguments.threads)
    with threadpool_limits(limits=arguments.threads):
        coordinates, meta = all_umaps(arguments.embeddings_dir, arguments.leafletfa_fits)

    # The coordinates at 5 decimals, and the metadata
    out = os.path.join(arguments.out_dir, COORDINATES)
    coordinates.to_csv(out, sep="\t", index=False, float_format="%.5f")
    with open(os.path.join(arguments.out_dir, META), "w") as handle:
        json.dump(meta, handle, indent=1)
    log(TAG, f"wrote {out}")


if __name__ == "__main__":
    main()

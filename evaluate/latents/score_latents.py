#!/usr/bin/env python3
"""Scores the latent spaces of Figure 1 on the TEST cells of each atlas: cell-type kNN accuracy on the real
splicing input, on the content-only input (junction usage redrawn around the population usage, ATSE reads kept) and
on the exact population average ("popavg"), and the AUROC of planted vs other cells for each planted PSI shift.

Retrained models give scores that differ from those of the original models. In AB, the splicing latent space's kNN
accuracy and AUROC fall below the range of the original replicates, without changing the conclusions drawn from
Figure 1 (README.md of this folder).

Tables (--tables):
    record          every model's main fit, every embedding (splicing, joint or expression), on all TEST cells and on
                    the cells of the cell types tuVI and TRVI were fitted on ("crec_cells"):
                    knn.tsv, knn_folds.tsv, planted.tsv, planted_per_mouse.tsv
    leafletfa_live  LeafletFA restricted to its live programs (mean phi over the TRAIN cells above the threshold),
                    seed 0: knn_leafletfa_live.tsv, knn_folds_leafletfa_live.tsv, planted_leafletfa_live.tsv,
                    planted_per_mouse_leafletfa_live.tsv
    replicates      the main embedding of every replicate of every model (SpliceVI and scVI replicates 1-3, LeafletFA
                    live programs of seeds 0-2, single fits otherwise): knn_replicates.tsv, planted_replicates.tsv

Inputs:
    --embeddings_dir   <dataset>_<model>.npz (main fits) and reps/<dataset>_<model>_rep<k>.npz, each with cells, label
                       (tissue | cell type), mouse, planted and one array per <embedding>__<input>
    --leafletfa_fits   <dataset name>/<fit>/fit/fit.npz (the fit, with phi of the TRAIN cells) and the fit's exported
                       embeddings <dataset name>/<fit>/<subfolder>/<dataset>_leafletfa.npz, in the one subfolder that
                       holds them (default and fit names: config/paths.yaml tools.leafletfa_fits, settings
                       evaluation.latents.leafletfa)

Usage:
    python evaluate/latents/score_latents.py --tables record --embeddings_dir <dir> --out_dir <dir>
    (the test settings are in config/settings.yaml, evaluation.latents, and can be changed with the options)
"""
import argparse
import copy
import glob
import os

import numpy as np
import pandas as pd

from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.scoring import replicate_files, score_latent_space
from evaluate.latents.test_inputs import input_names

TAG = "LATENTS"
DEFAULTS = setting("evaluation.latents")
IDENTITY = ["dataset", "model", "embedding", "cells"]
COLUMNS = {
    "knn": IDENTITY + ["n", "knn_real", "knn_contentonly", "knn_popavg", "drop_contentonly", "drop_popavg"],
    "knn_folds": IDENTITY + ["input", "fold", "accuracy"],
    "planted": IDENTITY + ["delta", "auroc", "ci_lo", "ci_hi", "chance95", "chance_mean"],
    "planted_per_mouse": IDENTITY + ["delta", "mouse", "cells_n", "auroc"],
}
FILE_NAMES = {   # the original file names, read by the figures
    "record": {table: f"{table}.tsv" for table in COLUMNS},
    "leafletfa_live": {table: f"{table}_leafletfa_live.tsv" for table in COLUMNS},
    "replicates": {"knn": "knn_replicates.tsv", "planted": "planted_replicates.tsv"},
}


# ----------------------------------------------------------------------------------------------------------------------
# The latent spaces to score
# ----------------------------------------------------------------------------------------------------------------------

def load(path: str) -> dict:
    """An embedding file as a dictionary of arrays."""
    return dict(np.load(path, allow_pickle=True))


def embeddings_of(data: dict, model: str, embedding: str, rows, settings) -> dict:
    """{input: embedding of the selected cells}. An expression-only model has one embedding for every input."""
    inputs = input_names(settings["planted_deltas"])
    if model in settings["expression_only"]:
        return {name: data["expression__real"][rows] for name in inputs}
    return {name: data[f"{embedding}__{name}"][rows] for name in inputs}


def latent_space(data: dict, model: str, embedding: str, cells: str, rows, dataset: str, settings, name=None,
                   **extra):
    """One latent space to score: its identity columns (with the number of cells n) and its cells' embeddings,
    labels, animals and planted flags. name is the model's name in the tables (default: settings models)."""
    identity = dict(dataset=dataset,
                    model=name or settings["models"][model],
                    embedding=embedding,
                    cells=cells,
                    n=int(rows.sum()),
                    **extra)
    return dict(identity=identity,
                embeddings=embeddings_of(data, model, embedding, rows, settings),
                cell_types=data["label"].astype(str)[rows],
                animals=data["mouse"].astype(str)[rows],
                planted=data["planted"].astype(int)[rows])


def tuvi_cells(embeddings_dir: str, prefix: str):
    """The cells of the cell types tuVI and TRVI were fitted on (from the tuVI embedding file), or None."""
    path = os.path.join(embeddings_dir, f"{prefix}_tuvi.npz")
    return load(path)["in_model"] if os.path.exists(path) else None


def record_latents(embeddings_dir: str, settings):
    """Every model's main fit: every embedding, on all cells and on the tuVI / TRVI cells (the models fitted on those
    cells only there), in file-name order as the original tables."""
    for prefix, dataset in settings["datasets"].items():
        subset = tuvi_cells(embeddings_dir, prefix)
        for path in sorted(glob.glob(os.path.join(embeddings_dir, f"{prefix}_*.npz"))):
            model = os.path.basename(path)[len(prefix) + 1:-len(".npz")]
            if model not in settings["models"]:
                continue
            data = load(path)

            # The cells each model is scored on, and its embeddings
            subsets = {"all": np.ones(len(data["label"]), bool)}
            if subset is not None:
                subsets["crec_cells"] = subset
            if model in settings["own_cells"]:
                subsets = {"crec_cells": data["in_model"]}
            embeddings = (["expression"] if model in settings["expression_only"]
                          else sorted({key.split("__")[0] for key in data if "__" in key}))
            for cells, rows in subsets.items():
                for embedding in embeddings:
                    yield latent_space(data, model, embedding, cells, rows, dataset, settings)


def leafletfa_embedding_file(fit: str, prefix: str) -> str:
    """The exported embeddings of a LeafletFA fit folder, <fit>/<subfolder>/<prefix>_leafletfa.npz. The export writes
    them to evaluation.latents.leafletfa.embeddings_folder, the deposited fits hold them in a folder of another name,
    so the one subfolder that has the file is used."""
    found = glob.glob(os.path.join(fit, "*", f"{prefix}_leafletfa.npz"))
    assert len(found) == 1, f"{fit}: expected one */{prefix}_leafletfa.npz, found {found}"
    return found[0]


def leafletfa_live(fits_dir: str, prefix: str, dataset: str, seed: int, settings, dtype=np.float32):
    """A LeafletFA fit's embeddings restricted to its live programs (mean phi over the TRAIN cells above the threshold)
    and re-centered within them (in double precision, stored as dtype), and the live programs (1-based)."""
    # The live programs: mean phi over the TRAIN cells above the threshold
    fit = os.path.join(fits_dir, dataset, settings["leafletfa"]["fit"].format(seed=seed))
    mean_phi = np.load(os.path.join(fit, "fit", "fit.npz"))["phi"].mean(0)
    live = np.flatnonzero(mean_phi > settings["leafletfa"]["live_min_phi"])

    # Every splicing embedding restricted to them and re-centered per cell
    data = load(leafletfa_embedding_file(fit, prefix))
    for key in [key for key in data if key.startswith("splicing__")]:
        values = data[key][:, live].astype(np.float64)
        data[key] = (values - values.mean(1, keepdims=True)).astype(dtype)
    return data, live + 1


def live_latents(fits_dir: str, prefix: str, dataset: str, seeds, settings, **extra_of_seed):
    """LeafletFA's live programs of the given seeds of one dataset, on all cells."""
    for seed in seeds:
        data, live = leafletfa_live(fits_dir, prefix, dataset, seed, settings)
        log(TAG, f"{dataset} LeafletFA seed {seed}: live programs {','.join(map(str, live))}")
        extra = {key: value.format(seed=seed) for key, value in extra_of_seed.items()}
        yield latent_space(data, "leafletfa", "splicing", "all", np.ones(len(data["label"]), bool), dataset,
                             settings, name=settings["leafletfa_live_name"], **extra)


def first_seed_live_latents(fits_dir: str, settings):
    """LeafletFA's live programs of the first seed, every dataset (the leafletfa_live tables)."""
    for prefix, dataset in settings["datasets"].items():
        yield from live_latents(fits_dir, prefix, dataset, settings["leafletfa"]["seeds"][:1], settings)


def replicate_latents(embeddings_dir: str, fits_dir: str, settings):
    """The main embedding (splicing, or expression for scVI) of every replicate of every model, then LeafletFA's live
    programs of every seed, per dataset. tuVI and TRVI on their own cells, the others on all cells."""
    for prefix, dataset in settings["datasets"].items():
        subset = tuvi_cells(embeddings_dir, prefix)
        if subset is None:
            raise FileNotFoundError(f"{prefix}_tuvi.npz is needed for the cells tuVI and TRVI are scored on")

        # Every replicate of every neural model
        for model in settings["replicate_models"]:
            own = model in settings["own_cells"]
            embedding = "expression" if model in settings["expression_only"] else "splicing"
            for replicate, path in replicate_files(embeddings_dir, prefix, model):
                data = load(path)
                rows = subset if own else np.ones(len(data["label"]), bool)
                yield latent_space(data, model, embedding, "crec_cells" if own else "all", rows, dataset, settings,
                                     replicate=replicate)

        # LeafletFA, every seed
        yield from live_latents(fits_dir, prefix, dataset, settings["leafletfa"]["seeds"], settings,
                                        replicate="seed{seed}")


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments, and the test settings with any options given. Defaults: config/settings.yaml
    (evaluation.latents) and config/paths.yaml (tools.leafletfa_fits)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # What to score and where
    parser.add_argument("--tables", required=True, choices=list(FILE_NAMES))
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--leafletfa_fits", default=load_config()["paths"]["tools"]["leafletfa_fits"])
    parser.add_argument("--out_dir", required=True)

    # The test settings (defaults from the settings)
    parser.add_argument("--knn_neighbors", type=int, default=DEFAULTS["knn_neighbors"])
    parser.add_argument("--n_folds", type=int, default=DEFAULTS["n_folds"])
    parser.add_argument("--threads", type=int, default=DEFAULTS["threads"])
    parser.add_argument("--n_bootstrap", type=int, default=DEFAULTS["bootstrap"]["n"])
    parser.add_argument("--bootstrap_seed", type=int, default=DEFAULTS["bootstrap"]["seed"])
    parser.add_argument("--n_permutations", type=int, default=DEFAULTS["permutations"]["n"])
    parser.add_argument("--permutation_seed", type=int, default=DEFAULTS["permutations"]["seed"])
    arguments = parser.parse_args()

    # The settings, with the options given
    settings = copy.deepcopy(DEFAULTS)
    settings.update(knn_neighbors=arguments.knn_neighbors, n_folds=arguments.n_folds, threads=arguments.threads)
    settings["bootstrap"] = dict(n=arguments.n_bootstrap, seed=arguments.bootstrap_seed)
    settings["permutations"] = dict(n=arguments.n_permutations, seed=arguments.permutation_seed)
    return arguments, settings


def main():
    """Score the latent spaces of one group of tables and write them."""
    arguments, settings = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_{arguments.tables}.json")

    # The latent spaces of this group of tables
    if arguments.tables == "record":
        items = record_latents(arguments.embeddings_dir, settings)
    elif arguments.tables == "leafletfa_live":
        items = first_seed_live_latents(arguments.leafletfa_fits, settings)
    else:
        items = replicate_latents(arguments.embeddings_dir, arguments.leafletfa_fits, settings)

    # Score every latent space and collect the rows of each table
    rows = {table: [] for table in COLUMNS}
    for item in items:
        scores = score_latent_space(item["embeddings"], item["cell_types"], item["animals"], item["planted"],
                                      item["identity"], settings)
        for table, table_rows in scores.items():
            rows[table] += table_rows
        name = " | ".join(str(value) for value in item["identity"].values())
        log(TAG, f"{name}: kNN accuracy on the real input {scores['knn'][0]['knn_real']:.3f}")

    # The columns of each table (the per-fold LeafletFA live table also lists n, as the original file)
    extra = ["replicate"] if arguments.tables == "replicates" else []
    for table, file_name in FILE_NAMES[arguments.tables].items():
        columns = COLUMNS[table] + extra
        if arguments.tables == "leafletfa_live" and table == "knn_folds":
            columns = IDENTITY + ["n", "input", "fold", "accuracy"]
        pd.DataFrame(rows[table])[columns].to_csv(os.path.join(arguments.out_dir, file_name), sep="\t", index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The detection share of each model's splicing latent space (the detection-share supplementary figure): how much of
the latent space of the real TEST cells is predicted by its latent space of the content-only input, in which each cell
keeps which ATSEs have reads and how many, but its junction usage is redrawn around the population usage. A latent
space that only reflects which ATSEs are detected has a share near 1, one that reflects junction usage a lower share.

The share is the pooled out-of-fold R^2 of a ridge regression of the real-input embedding on the content-only one,
both standardized, in folds of whole animals. Each outer fold's penalty is chosen by an inner cross-validation in folds
of whole animals (lowest summed squared error). Every replicate is scored: SpliceVI and its raw-PSI ablation
replicates 1-3, LeafletFA's live programs of seeds 0-2, and the single fits of scQuint, tuVI and TRVI (tuVI and TRVI
on the cells of the cell types they were fitted on).

Inputs:
    --embeddings_dir   the exported embeddings (export_latents.py): <dataset>_<model>.npz and reps/, as score_latents.py
    --leafletfa_fits   the LeafletFA fits (default config/paths.yaml tools.leafletfa_fits), as score_latents.py
Outputs in out_dir:
    detection_share_replicates.tsv   one row per dataset, model and replicate: n cells, detection_r2, the penalty of
                                     each outer fold
    detection_share_summary.tsv      per dataset and model: number of replicates, mean, min and max
    run_info_detection_share.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/detection_share.py --embeddings_dir <dir> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.score_latents import leafletfa_live, load, tuvi_cells
from evaluate.latents.scoring import StableGroupKFold, replicate_files

TAG = "DETECTION SHARE"
SETTINGS = setting("evaluation.latents")


def standardize(values) -> np.ndarray:
    """Each column centered and scaled to a standard deviation of 1, in double precision."""
    values = np.asarray(values, np.float64)
    return (values - values.mean(0)) / np.maximum(values.std(0), 1e-12)


def held_out_squared_error(predictors, targets, animals, alpha: float, n_folds: int) -> float:
    """Summed squared error of a ridge regression with penalty alpha over folds of whole animals."""
    error = 0.0
    for train, test in StableGroupKFold(n_folds).split(animals):
        model = Ridge(alpha=alpha).fit(predictors[train], targets[train])
        error += ((model.predict(predictors[test]) - targets[test]) ** 2).sum()
    return error


def pooled_ridge_r2(predictors, targets, animals, alphas, n_folds: int):
    """Pooled out-of-fold R^2 of a ridge regression of targets on predictors (both standardized), folds of whole
    animals, each fold's penalty chosen by an inner cross-validation on its training cells; and those penalties."""
    predictors, targets = standardize(predictors), standardize(targets)
    predictions, chosen = np.zeros_like(targets), []
    for train, test in StableGroupKFold(n_folds).split(animals):
        # The fold's penalty, by an inner cross-validation on its training cells
        errors = [held_out_squared_error(predictors[train], targets[train], animals[train], alpha, n_folds)
                  for alpha in alphas]
        alpha = alphas[int(np.argmin(errors))]
        chosen.append(alpha)

        # Predictions for the held-out animals
        predictions[test] = Ridge(alpha=alpha).fit(predictors[train], targets[train]).predict(predictors[test])

    r2 = 1 - ((predictions - targets) ** 2).sum() / ((targets - targets.mean(0)) ** 2).sum()
    return float(r2), chosen


def replicates_of(embeddings_dir: str, fits_dir: str, prefix: str, dataset: str, settings):
    """(model, replicate, embeddings, cells scored) of every replicate of one dataset, in the order of the tables."""
    share = settings["detection_share"]
    own_cells = tuvi_cells(embeddings_dir, prefix)

    # The neural models' replicates (single fits: the first file only)
    for model in share["models"]:
        files = replicate_files(embeddings_dir, prefix, model)
        if model in share["single_fits"]:
            files = files[:1]
        for replicate, path in files:
            data = load(path)
            cells = own_cells if model in settings["own_cells"] else np.ones(len(data["label"]), bool)
            yield model, replicate, data, cells

    # LeafletFA, one fit per seed
    for seed in settings["leafletfa"]["seeds"]:
        data, _ = leafletfa_live(fits_dir, prefix, dataset, seed, settings, dtype=np.float64)
        yield "leafletfa", f"seed{seed}", data, np.ones(len(data["label"]), bool)


def parse_arguments():
    """Command-line arguments. Defaults: config/settings.yaml (evaluation.latents) and config/paths.yaml."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--leafletfa_fits", default=load_config()["paths"]["tools"]["leafletfa_fits"])
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Score every replicate of every model and write the two tables."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_detection_share.json")
    share = SETTINGS["detection_share"]

    # The detection share of every replicate: R^2 of the real-input splicing latent from the content-only one
    rows = []
    for prefix, dataset in SETTINGS["datasets"].items():
        for model, replicate, data, cells in replicates_of(arguments.embeddings_dir, arguments.leafletfa_fits,
                                                           prefix, dataset, SETTINGS):
            r2, alphas = pooled_ridge_r2(data["splicing__contentonly"][cells], data["splicing__real"][cells],
                                         data["mouse"].astype(str)[cells], share["ridge_alphas"],
                                         SETTINGS["n_folds"])
            name, style_key = share["names"][model]
            rows.append(dict(dataset=dataset,
                             model=name,
                             style_key=style_key,
                             replicate=replicate,
                             n=int(cells.sum()),
                             detection_r2=r2,
                             ridge_alphas=",".join(map(str, alphas))))
            log(TAG, f"{dataset} {name} {replicate}: detection share {r2:.4f}")

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(arguments.out_dir, "detection_share_replicates.tsv"), sep="\t", index=False)

    # Per dataset and model: replicates, mean and range
    summary = table.groupby(["dataset", "model"], sort=False).detection_r2.agg(
        n_replicates="size", mean="mean", min="min", max="max").reset_index()
    summary.to_csv(os.path.join(arguments.out_dir, "detection_share_summary.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()

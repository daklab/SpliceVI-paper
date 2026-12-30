#!/usr/bin/env python3
"""Train one scVI model (scvi-tools SCVI, gene expression only), the expression-only comparison of the paper.

scVI is fitted to the expression modality of the atlas's training file, with the same counts (layer length_norm) and
size factor (X_library_size) as SpliceVI, and the atlas's batch key (`training.scvi.<atlas>.batch_key`). Its model and
training settings are `training.scvi.settings`. Replicate i is seeded with `training.seed_base` + i.

A retrained scVI model is not identical to the original one, even with the same seed, and its kNN accuracy can fall
outside the range of the three original replicates (train/README.md, section "Note on redoing evaluations after
retraining models").

Inputs: the run's training file of the atlas (or --train_mdata), of which only the expression modality is read.
Outputs, in <run>/train/scvi_<atlas>/rep<i>/: the trained model (model.pt, loaded with scvi.model.SCVI.load) and
run_info.json. The per-epoch training and validation losses are stored with the model (model.pt, history_).

Usage:
    python train/train_scvi.py --atlas tms --replicate 1 --run_id <run>
"""
import argparse

import numpy as np

from common.arrays import read_h5mu_element
from common.config import setting
from common.messages import log
from common.scvi_models import scvi_setup
from train.training import data_file, function_location, model_directory, seed_everything, write_training_record

TAG = "TRAIN SCVI"

# The settings of training.scvi.settings that SCVI(...) takes (the others are training settings)
MODEL_SETTINGS = ("n_latent", "n_hidden", "n_layers", "dropout_rate", "gene_likelihood", "dispersion",
                  "use_layer_norm", "use_batch_norm", "latent_distribution", "encode_covariates",
                  "deeply_inject_covariates")


def read_expression(path: str):
    """The expression modality of a training MuData, with the donor column named mouse.id and the size factor
    (the MuData's X_library_size, as the original script took it) in its cell table."""
    import mudata as mu
    expression = mu.read_h5ad(path, "rna")
    expression.obs.rename(columns={"donor_id": "mouse.id"}, inplace=True)

    # The size factor of the MuData's cell table, which the expression modality's copy must equal
    library_size = np.asarray(read_h5mu_element(path, "obsm/X_library_size")).ravel()
    assert np.array_equal(library_size, np.asarray(expression.obsm["X_library_size"]).ravel())
    expression.obs["X_library_size"] = library_size
    return expression


def training_arguments(settings: dict) -> dict:
    """The arguments of SCVI.train, as the original script passed them."""
    return dict(
        max_epochs=settings["max_epochs"],
        batch_size=settings["batch_size"],
        early_stopping=settings["early_stopping"],
        early_stopping_patience=settings["early_stopping_patience"],
        plan_kwargs=dict(lr=settings["lr"], weight_decay=settings["weight_decay"],
                         n_epochs_kl_warmup=settings["n_epochs_kl_warmup"]),
    )


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--atlas", required=True, choices=["tms", "allen"], help="atlas (training.scvi.<atlas>)")
    parser.add_argument("--replicate", type=int, required=True, help="replicate number; seed = seed_base + replicate")
    parser.add_argument("--run_id", required=True, help="run whose output folder holds the data and gets the model")
    parser.add_argument("--train_mdata", default=None, help="training MuData to use instead of the run's data file")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="train for this many epochs instead of the settings' number (for checks)")
    parser.add_argument("--no_training", action="store_true",
                        help="build the model and save it untrained, to inspect its settings")
    return parser.parse_args()


def main():
    """Build the model on the atlas's training data with its settings and seed, train it and save it."""
    import scvi
    arguments = parse_arguments()
    atlas = setting(f"training.scvi.{arguments.atlas}")
    assert arguments.replicate in atlas["replicates"], f"replicates: {atlas['replicates']}"

    # The model's settings, seed, data and output folder, and the record of the run
    settings = setting("training.scvi.settings")
    if arguments.max_epochs is not None:
        settings["max_epochs"] = arguments.max_epochs
    seed = setting("training.seed_base") + arguments.replicate
    path = arguments.train_mdata or data_file(arguments.run_id, atlas["data"])
    out_dir = model_directory(arguments.run_id, f"scvi_{arguments.atlas}", arguments.replicate)
    write_training_record(out_dir, vars(arguments), training_file=path, setup=scvi_setup(arguments.atlas),
                          model_settings=settings, seed=seed, scvi_source=function_location(scvi.model.SCVI))
    log(TAG, f"{arguments.atlas} replicate {arguments.replicate}, seed {seed}: {path} -> {out_dir}")

    # Seed, register the expression data and build the model
    seed_everything(seed)
    expression = read_expression(path)
    scvi.model.SCVI.setup_anndata(expression, **scvi_setup(arguments.atlas))
    model = scvi.model.SCVI(expression, **{key: settings[key] for key in MODEL_SETTINGS})

    # Train and save
    if not arguments.no_training:
        model.train(**training_arguments(settings))
    model.save(out_dir, overwrite=True)
    log(TAG, f"saved {out_dir}" + (" (untrained)" if arguments.no_training else ""))


if __name__ == "__main__":
    main()

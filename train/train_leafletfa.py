#!/usr/bin/env python3
"""Fit LeafletFA (its authors' code) to one dataset's TRAIN junction counts with one seed, as a comparison method of
Figure 1.

LeafletFA runs in its own environment (paths.yaml interpreters.leafletfa_python, a newer PyTorch on a GPU) from its
source folder (paths.yaml tools.leafletfa_source). This script starts the repository's driver
(scripts/splicevi_baseline/run_leafletfa_baseline.py) on the TRAIN file with every fitting option passed from
training.splicing_baselines.leafletfa (fit: 16,200 steps of 8,192 cells, learning rate 0.025 decaying to a tenth,
per-ATSE concentration at least 2, phi in double precision) and no file to project, so the driver only fits. The
projection options are passed too, from evaluation.latents.leafletfa.projection, so that the driver's record lists
the same settings as the original fits. After the driver ends, the settings it recorded are checked against the ones
passed.

Inputs: the run's TRAIN file of the dataset (data step, or --train_mdata).

Outputs, in <run>/train/leafletfa/<dataset>/seed<seed>/ (read by evaluate/latents/leafletfa_latents.py):
    fit/fit.npz          the fit: the globals, the TRAIN cells' program loadings (phi) and the loss of every step
    fit/checkpoint.pt    the driver's fitting checkpoint (a rerun after a killed job resumes from it, with the seed
                         plus the step it stopped at, so its result differs from an uninterrupted fit)
    run_record.json      the driver's record (settings, versions, LeafletFA commit, GPU, timings)
    run_info.json        this script's run record

Usage (SpliceVI's environment, PYTHONPATH = repository root, one GPU of the type training.splicing_baselines.
leafletfa.fit.gpu):
    python train/train_leafletfa.py --dataset TMS --seed 0 --run_id <run>
"""
import argparse
import json
import os
import subprocess

from common.config import load_config, setting
from common.messages import log
from evaluate.latents.leafletfa_latents import DRIVER, leafletfa_commit
from train.baselines import check_own_folder
from train.training import data_file, model_directory, write_training_record

TAG = "TRAIN LEAFLETFA"
SETTINGS = setting("training.splicing_baselines.leafletfa")
PROJECTION = setting("evaluation.latents.leafletfa.projection")
DATASET_ATLAS = setting("evaluation.latents.dataset_atlas")


def driver_options(seed: int) -> list:
    """Every fitting and projection option of LeafletFA's driver, from the settings."""
    fit = SETTINGS["fit"]

    # The driver has one learning rate decay for the fit and the projection
    assert fit["lr_decay"] == PROJECTION["lr_decay"], "the fit's and the projection's lr_decay must be equal"

    # The model and its seed, then the fitting options
    return ["--K", str(SETTINGS["k"]),
            "--seed", str(seed),
            "--fit-steps", str(fit["steps"]),
            "--fit-batch", str(fit["batch_size"]),
            "--fit-lr", str(fit["lr"]),
            "--gamma", str(fit["lr_decay"]),
            "--conc-min", str(fit["concentration_floor"]),
            "--max-nan-restarts", str(fit["max_nan_restarts"]),
            "--checkpoint-every", str(fit["checkpoint_every"]),
            "--phi-dtype", fit["phi_dtype"],
            "--n-train", str(fit["n_train"]),
            "--subset-seed", str(fit["subset_seed"]),
            # the projection options (no file is projected, they are recorded only)
            "--estep-steps", str(PROJECTION["steps"]),
            "--estep-batch", str(PROJECTION["batch_size"]),
            "--estep-lr", str(PROJECTION["lr"]),
            # the hardware
            "--device", fit["device"],
            "--threads", str(fit["threads"])]


def expected_settings(train_mdata: str, seed: int, out_dir: str) -> dict:
    """The settings the driver must record for this fit: the options passed, and its defaults for the options that
    stay off (sparse likelihood, no prior floor, input checksums)."""
    fit = SETTINGS["fit"]
    return dict(
        # the inputs and the output folder
        train=train_mdata,
        project=[],
        npz_cells=None,
        npz_var=None,
        reference_fit=None,
        out=out_dir,
        # the model and the fit
        K=SETTINGS["k"],
        seed=seed,
        fit_steps=fit["steps"],
        fit_batch=fit["batch_size"],
        fit_lr=fit["lr"],
        gamma=fit["lr_decay"],
        conc_min=fit["concentration_floor"],
        max_nan_restarts=fit["max_nan_restarts"],
        checkpoint_every=fit["checkpoint_every"],
        phi_dtype=fit["phi_dtype"],
        n_train=fit["n_train"],
        subset_seed=fit["subset_seed"],
        # the projection
        estep_steps=PROJECTION["steps"],
        estep_batch=PROJECTION["batch_size"],
        estep_lr=PROJECTION["lr"],
        n_project=0,
        # the hardware
        device=fit["device"],
        threads=fit["threads"],
        # options left off: dense likelihood, prior floor, no input checksums
        dense=False,
        dir_alpha_min=None,
        no_md5=False)


def run_driver(command: list) -> None:
    """Runs LeafletFA's driver with the numerical libraries on the fit's number of threads, with only its environment's
    packages (none from the user's site folder, which can hold other numpy and scipy versions) and without writing
    compiled files into its source folder."""
    threads = str(SETTINGS["fit"]["threads"])
    environment = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    log(TAG, " ".join(command))
    subprocess.run(command, env=environment, check=True)


def check_driver_record(out_dir: str, expected: dict) -> None:
    """Stop when the driver's record lists other settings than the ones passed, or a fit that did not run every step
    or has non-finite loadings."""
    with open(os.path.join(out_dir, "run_record.json")) as handle:
        record = json.load(handle)

    # The recorded settings (paths compared as absolute paths)
    recorded = dict(record["settings"], train=os.path.abspath(record["settings"]["train"]),
                    out=os.path.abspath(record["settings"]["out"]))
    differences = {key: (recorded.get(key), value) for key, value in expected.items() if recorded.get(key) != value}
    assert not differences and set(recorded) == set(expected), \
        f"driver settings differ (recorded, expected): {differences}, keys {sorted(set(recorded) ^ set(expected))}"

    # The fit ran every step and its loadings are finite
    stage = record["stages"]["fit"]
    assert stage["steps_run"] == SETTINGS["fit"]["steps"] and stage["finite_phi"], stage
    log(TAG, f"driver record checked: fit {stage}")


def partial_fit_step(out_dir: str):
    """The last step of an unfinished fit in the folder (the driver's checkpoint, left by a killed job), or None. The
    driver resumes such a fit with the seed plus that step, so the result is not the uninterrupted fit."""
    checkpoint = os.path.join(out_dir, "fit", "checkpoint.pt")
    if os.path.exists(os.path.join(out_dir, "fit", "fit.npz")) or not os.path.exists(checkpoint):
        return None
    import torch
    return int(torch.load(checkpoint, map_location="cpu", weights_only=False)["step"])


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_ATLAS))
    parser.add_argument("--seed", type=int, required=True, choices=SETTINGS["seeds"])
    parser.add_argument("--run_id", required=True, help="run whose output folder holds the data and gets the fit")
    parser.add_argument("--train_mdata", default=None, help="TRAIN MuData to use instead of the run's data file")
    return parser.parse_args()


def main():
    """Fit LeafletFA with the driver, then check its record."""
    arguments = parse_arguments()
    paths = load_config()["paths"]

    # The TRAIN file, the fit's folder and the run record
    train_mdata = os.path.abspath(arguments.train_mdata or
                                  data_file(arguments.run_id, f"{DATASET_ATLAS[arguments.dataset]}_train"))
    out_dir = model_directory(arguments.run_id, "leafletfa", variant=os.path.join(arguments.dataset,
                                                                                f"seed{arguments.seed}"))
    check_own_folder(arguments.run_id, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    resumed_from = partial_fit_step(out_dir)
    write_training_record(out_dir, vars(arguments), training_file=train_mdata, settings=SETTINGS,
                          projection_settings=PROJECTION, leafletfa_commit=leafletfa_commit(),
                          resumed_from_step=resumed_from)
    log(TAG, f"{arguments.dataset} seed {arguments.seed}: {train_mdata} -> {out_dir}"
             + (f" (resuming an unfinished fit at step {resumed_from})" if resumed_from is not None else ""))

    # The driver: fit only (no file to project)
    command = [paths["interpreters"]["leafletfa_python"], "-u", "-W", "ignore::UserWarning",
               os.path.join(paths["tools"]["leafletfa_source"], DRIVER),
               "--train", train_mdata, "--out", out_dir] + driver_options(arguments.seed)
    run_driver(command)
    check_driver_record(out_dir, expected_settings(train_mdata, arguments.seed, out_dir))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit scQuint (its authors' code) to one dataset's TRAIN junction counts, as a comparison method of Figure 1.

scQuint needs an old software stack (Python 3.7, scvi 0.5.0, torch 1.6) that cannot be installed next to SpliceVI's,
so the script has two steps. The train step runs in SpliceVI's environment: it writes the run record and starts the
fit step in the scQuint interpreter (paths.yaml interpreters.scquint_python), on the CPU.

The fit step groups the junctions with scQuint's group_introns (training.splicing_baselines.scquint.intron_groups,
by the 3' splice site), which drops singleton groups and groups spanning more than one gene, and fits scQuint's VAE
with its run_vae function to the kept junctions of the TRAIN cells. Every run_vae argument is passed from the settings
(training.splicing_baselines.scquint.fit and vae, scQuint's defaults, as used for the fits described in the paper).
run_vae itself fixes the rest: 10% of the cells held out for early stopping on their reconstruction error (patience 10,
threshold 1, learning rate halved after 5 epochs without improvement), statistics every 5 epochs. torch and numpy are
seeded with training.splicing_baselines.scquint.seed.

The fit's numbers also depend on two things outside scQuint's arguments, which the fit step fixes:
- Python's string hashing: scvi 0.5 keeps the names of the cell attributes in a set, whose order changes with the
  hash seed, and the fit differs between the two orders. PYTHONHASHSEED is set to
  training.splicing_baselines.scquint.python_hash_seed (1, which gives the order seen in the logs of the original
  fits, "Remapping batch_indices" before "Remapping labels").
- The threads of the linear algebra library: OMP_NUM_THREADS and MKL_NUM_THREADS are set to
  training.splicing_baselines.scquint.threads (32, the logical CPUs of the original 16-CPU jobs).
With both, a fit on the CPU types of the original jobs (training.splicing_baselines.scquint.cpu) reproduces the AB
fit used in the paper exactly (every weight identical) and gives a TMS fit whose weights differ from the original by at
most 5e-4. The reconstruction errors printed during training differ from the original logs by up to 5e-4 (relative)
even for AB, whose weights are identical, so they are no check of the fit.

Inputs: the TRAIN junction counts and the junction table written by evaluate/latents/export_latents.py --model_kind
counts (<counts_dir>/<dataset>_TRAIN_counts.npz and <dataset>_var.tsv, by default in <run>/evaluate/latents/emb/inputs).

Outputs, in <run>/train/scquint/ (one folder for both datasets, read by evaluate/latents/embed_scquint.py):
    <dataset>_junctions.tsv   every junction: kept or not, its intron group and why it was dropped
    <dataset>_mapping.tsv     how many ATSEs the kept junctions of each intron group belong to
    <dataset>_vae_state.pt    the trained network's weights
    run_info_<dataset>.json   the run record, with the scQuint environment's package versions
The training statistics are printed to the job log.

Usage (SpliceVI's environment, PYTHONPATH = repository root, 16 CPUs of the type in
training.splicing_baselines.scquint.cpu):
    python train/train_scquint.py train --dataset TMS --run_id <run>
"""
import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd

from common.config import REPOSITORY_ROOT, load_config, run_directory, setting
from common.messages import log
from evaluate.latents.embed_scquint import junction_table, scquint_input

TAG = "TRAIN SCQUINT"
SETTINGS = setting("training.splicing_baselines.scquint")

# The columns of the junction table that scQuint's grouping reads (with the column position, jpos)
GROUPING_COLUMNS = ["chromosome", "start", "end", "strand", "gene_id", "gene_name", "event_id", "jpos"]

# The packages of the scQuint environment recorded in the run record
SCQUINT_PACKAGES = ("scquint", "scvi", "torch", "numpy", "pandas", "anndata", "scikit-learn", "scipy")


# ----------------------------------------------------------------------------------------------------------------------
# Fit step (scQuint environment)
# ----------------------------------------------------------------------------------------------------------------------

def group_junctions(counts_dir: str, dataset: str) -> tuple:
    """scQuint's intron groups of the junction table: the junction table, the kept junctions (column positions) and
    the kept junctions' table with their groups."""
    import anndata as ad
    import scipy.sparse as sp
    from scquint.data import group_introns

    # scQuint's grouping on an empty matrix with the junction table
    var = junction_table(counts_dir, dataset)
    empty = ad.AnnData(X=sp.csr_matrix((1, len(var)), dtype=np.float32), var=var[GROUPING_COLUMNS].copy())
    empty.var.index = empty.var.index.astype(str)
    grouped = group_introns(empty, by=SETTINGS["intron_groups"])
    keep = grouped.var.jpos.values.astype(int)

    log(TAG, f"group_introns: {len(keep)} of {len(var)} junctions kept, {grouped.var.intron_group.nunique()} groups")
    return var, keep, grouped.var


def write_junction_tables(var: pd.DataFrame, keep: np.ndarray, intron_var: pd.DataFrame, out_dir: str,
                          dataset: str) -> None:
    """Write the junction table (kept or not, intron group, why dropped) and the number of ATSEs per intron group."""
    # Every junction, with its intron group when kept
    table = var.copy()
    table["kept"] = table.jpos.isin(keep)
    table["intron_group"] = ""
    table.loc[table.index[keep], "intron_group"] = intron_var.intron_group.values
    table["drop_reason"] = np.where(table.kept, "", "singleton 3' group or > 1 gene per group")
    table.to_csv(os.path.join(out_dir, f"{dataset}_junctions.tsv"), sep="\t")

    # How many ATSEs the kept junctions of each intron group belong to
    mapping = (table[table.kept].groupby("intron_group").event_id.nunique()
               .value_counts().sort_index().rename("clusters").to_frame())
    mapping.index.name = "atses_per_cluster"
    mapping.to_csv(os.path.join(out_dir, f"{dataset}_mapping.tsv"), sep="\t")
    log(TAG, f"ATSEs per intron group: {mapping.clusters.to_dict()}, junctions dropped {int((~table.kept).sum())} "
             f"({100 * (~table.kept).mean():.1f} %)")


def run_vae_arguments(n_epochs: int) -> dict:
    """Every argument of scQuint's run_vae except the data, from the settings."""
    fit, network = SETTINGS["fit"], SETTINGS["vae"]

    # run_vae decodes linearly exactly when linearity is "linear", and always encodes non-linearly
    assert (fit["linearity"] == "linear") == network["linearly_decoded"] and not network["linearly_encoded"], \
        "training.splicing_baselines.scquint: fit.linearity and vae disagree"

    return dict(n_epochs=n_epochs,
                use_cuda=fit["use_cuda"],
                n_latent=network["n_latent"],
                n_layers=network["n_layers"],
                dropout_rate=network["dropout_rate"],
                n_hidden=network["n_hidden"],
                lr=fit["lr"],
                n_epochs_kl_warmup=fit["n_epochs_kl_warmup"],
                linearity=fit["linearity"],
                loss_introns=network["loss_introns"],
                input_transform=network["input_transform"],
                regularization_gaussian_std=network["regularization_gaussian_std"],
                sample=fit["sample"],
                feature_addition=network["feature_addition"])


def fit(arguments) -> None:
    """Group the junctions, fit scQuint's VAE to the kept junctions of the TRAIN cells and save its weights."""
    import scipy.sparse as sp
    import torch
    from scquint.dimensionality_reduction import vae

    # Seed torch and numpy before any other step, as the original fitting script did
    torch.manual_seed(SETTINGS["seed"])
    np.random.seed(SETTINGS["seed"])
    fixed = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")}
    log(TAG, f"{arguments.dataset}: seed {SETTINGS['seed']}, {torch.get_num_threads()} torch threads, {fixed}")

    # The intron groups and the junction tables
    var, keep, intron_var = group_junctions(arguments.counts_dir, arguments.dataset)
    write_junction_tables(var, keep, intron_var, arguments.out_dir, arguments.dataset)

    # The TRAIN cells' reads of the kept junctions
    counts = sp.load_npz(os.path.join(arguments.counts_dir, f"{arguments.dataset}_TRAIN_counts.npz"))
    train = scquint_input(counts, keep, intron_var)
    log(TAG, f"TRAIN {train.shape}")

    # Fit and save the network's weights
    _, model = vae.run_vae(train, **run_vae_arguments(arguments.n_epochs))
    path = os.path.join(arguments.out_dir, f"{arguments.dataset}_vae_state.pt")
    torch.save(model.state_dict(), path)
    log(TAG, f"saved {path}")


# ----------------------------------------------------------------------------------------------------------------------
# Train step (SpliceVI's environment)
# ----------------------------------------------------------------------------------------------------------------------

def scquint_versions(interpreter: str) -> dict:
    """The installed versions of the scQuint environment's main packages."""
    code = ("import json, pkg_resources; print(json.dumps({p: pkg_resources.get_distribution(p).version "
            f"for p in {SCQUINT_PACKAGES!r}}}))")
    result = subprocess.run([interpreter, "-c", code], capture_output=True, text=True, check=True,
                            env=dict(os.environ, PYTHONNOUSERSITE="1"))
    return json.loads(result.stdout.strip().splitlines()[-1])


def train(arguments) -> None:
    """Write the run record, then run the fit step in the scQuint interpreter."""
    from train.baselines import check_own_folder
    from train.training import model_directory, write_training_record

    # The inputs, the output folder and the run record
    interpreter = load_config()["paths"]["interpreters"]["scquint_python"]
    counts_dir = arguments.counts_dir or run_directory(load_config(), arguments.run_id, "evaluate", "latents", "emb",
                                                        "inputs")
    out_dir = model_directory(arguments.run_id, "scquint")
    check_own_folder(arguments.run_id, out_dir)
    n_epochs = arguments.max_epochs if arguments.max_epochs is not None else SETTINGS["fit"]["n_epochs"]
    write_training_record(out_dir, vars(arguments), file_name=f"run_info_{arguments.dataset}.json",
                          counts_dir=counts_dir, settings=SETTINGS, run_vae_arguments=run_vae_arguments(n_epochs),
                          scquint_interpreter=interpreter, scquint_versions=scquint_versions(interpreter))
    log(TAG, f"{arguments.dataset}: {counts_dir} -> {out_dir}")

    # The fit, in the scQuint interpreter
    command = [interpreter, "-u", os.path.abspath(__file__), "fit", "--dataset", arguments.dataset,
               "--counts_dir", counts_dir, "--out_dir", out_dir, "--n_epochs", str(n_epochs)]
    threads = str(SETTINGS["threads"])
    environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=REPOSITORY_ROOT, OMP_NUM_THREADS=threads,
                       MKL_NUM_THREADS=threads, PYTHONHASHSEED=str(SETTINGS["python_hash_seed"]))
    log(TAG, " ".join(command))
    subprocess.run(command, env=environment, check=True)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["train", "fit"], help="train: record, then fit in the scQuint interpreter")
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--run_id", help="train: the run whose output folder holds the counts and gets the model")
    parser.add_argument("--counts_dir", default=None,
                        help="the TRAIN counts' folder, instead of <run>/evaluate/latents/emb/inputs")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="train: this many epochs instead of the settings' number (for checks)")
    parser.add_argument("--out_dir", help="fit: the output folder (given by the train step)")
    parser.add_argument("--n_epochs", type=int, help="fit: the number of epochs (given by the train step)")
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"train": ["run_id"], "fit": ["counts_dir", "out_dir", "n_epochs"]}[arguments.step]
    missing = [f"--{name}" for name in needed if getattr(arguments, name) is None]
    if missing:
        parser.error(f"{arguments.step} needs {' '.join(missing)}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    if arguments.step == "fit":
        os.makedirs(arguments.out_dir, exist_ok=True)
        fit(arguments)
    else:
        train(arguments)


if __name__ == "__main__":
    main()

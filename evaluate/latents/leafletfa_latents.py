"""LeafletFA's latent spaces of the TEST inputs of Figure 1, from its saved fits: the projections run with the LeafletFA
repository's own driver, and the export of the main test's projections in the format of the other embedding files.

LeafletFA is the authors' tool. It runs in its own environment (paths.yaml interpreters.leafletfa_python, a newer
PyTorch on a GPU) from its source folder (paths.yaml tools.leafletfa_source). Its fits are made by
train/train_leafletfa.py, or linked from the saved fits, at <run>/train/leafletfa/<DS>/seed<s> (--fit_dir). A
projection infers the per-cell program loadings (phi) of new cells with every global of the fit frozen
(scripts/splicevi_baseline/run_leafletfa_baseline.py, frozen-global E-step), so no model is refitted here.

    main_test  one fit's projection of every input of the main test (real and content-only TEST files, population
               average and the three planted changes as count matrices), then its export ->
               <out_dir>/factors_<input>.npz and <out_dir>/<embeddings folder>/<DS>_leafletfa.npz, with the fit
               (<fit_dir>/fit/fit.npz) linked as <out_dir>/fit/fit.npz
    inset      the main fit's projection of the inputs of the Figure 1c open-marker test (real input and the
               planted changes on the ATSEs inside tuVI / TRVI's input) -> <out_dir>/factors_<input>.npz
    export     the export alone, from a folder of projections

The two projection steps start the driver as the original runs did, because the driver treats the fit differently in
the two cases. The main test's projections were made by the run that fitted the model, which uses the fit's globals as
saved: main_test links the fit into the output folder, where the driver takes it for its own fit. The inset test's
projections used --reference-fit, which renormalizes the program weights pi again (their float32 sum is 1.0000001), a
change in the last digits.

The export writes, per input, the centered log of phi (log phi floored at evaluation.latents.leafletfa.log_phi_floor,
minus its mean over the programs), with the rows in the cell order of the main test's count matrices and the cell
labels of their <DS>_TEST_obs.npz.

Inputs: the fit's folder (--fit_dir), the training file (its junction order), the TEST inputs, the main test's count
matrices (export_latents.py --model_kind counts) and for the inset test its count matrices. Outputs as above, and
run_info_<step>.json.

Usage (SpliceVI's environment, PYTHONPATH = repository root, a GPU for the projections):
    python evaluate/latents/leafletfa_latents.py main_test --dataset TMS --seed 0 --fit_dir <fit folder> \\
        --train_mdata <train .h5mu> --test_mdata <test .h5mu> --content_only_mdata <content-only test .h5mu> \\
        --main_counts_dir <dir> --out_dir <projections dir>/TMS/full_K20_s0_f64
    python evaluate/latents/leafletfa_latents.py inset --dataset TMS --fit_dir <seed-0 fit folder> \\
        --train_mdata <train .h5mu> --main_counts_dir <dir> --counts_dir <inset test counts> \\
        --out_dir <inset test dir>/leafletfa/TMS
    python evaluate/latents/leafletfa_latents.py export --dataset TMS --main_counts_dir <dir> --out_dir <dir>
"""
import argparse
import os
import subprocess

import numpy as np
import pandas as pd

from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record

TAG = "LEAFLETFA"
SETTINGS = setting("evaluation.latents.leafletfa")
PROJECTION = SETTINGS["projection"]
DELTAS = setting("evaluation.latents.planted_deltas")
DATASETS = setting("evaluation.latents.datasets")
DRIVER = os.path.join("scripts", "splicevi_baseline", "run_leafletfa_baseline.py")


def input_names() -> list:
    """The inputs of the main test, in the order of the embedding files (evaluate/latents/test_inputs.py)."""
    from evaluate.latents.test_inputs import input_names as names
    return names(DELTAS)


def saved_fit(fit_dir: str) -> str:
    """The fit in a fit's folder (train/train_leafletfa.py output, or the linked saved fit): <fit_dir>/fit/fit.npz."""
    return os.path.join(fit_dir, "fit", "fit.npz")


def driver_command(arguments, seed: int, inputs: list, counts_dir: str, reference_fit: str | None = None) -> list:
    """The command of LeafletFA's driver: the training file, the inputs (name, path), the cell and junction order of
    the count matrices, and every projection setting passed explicitly."""
    paths = load_config()["paths"]
    command = [paths["interpreters"]["leafletfa_python"], "-u", "-W", "ignore::UserWarning",
               os.path.join(paths["tools"]["leafletfa_source"], DRIVER),
               "--train", arguments.train_mdata]
    if reference_fit:
        command += ["--reference-fit", reference_fit]

    # The inputs, and the cells and junctions of the count matrices
    for name, path in inputs:
        command += ["--project", f"{name}={path}"]
    command += ["--npz-cells", os.path.join(counts_dir, f"{arguments.dataset}_TEST_obs.npz"),
                "--npz-var", os.path.join(counts_dir, f"{arguments.dataset}_var.tsv")]

    # The projection settings
    command += ["--K", str(setting("training.splicing_baselines.leafletfa.k")),
                "--seed", str(seed),
                "--estep-steps", str(PROJECTION["steps"]),
                "--estep-batch", str(PROJECTION["batch_size"]),
                "--estep-lr", str(PROJECTION["lr"]),
                "--gamma", str(PROJECTION["lr_decay"]),
                "--conc-min", str(PROJECTION["concentration_floor"]),
                "--max-nan-restarts", str(PROJECTION["max_nan_restarts"]),
                "--phi-dtype", PROJECTION["phi_dtype"],
                "--device", PROJECTION["device"],
                "--threads", str(PROJECTION["threads"]),
                "--out", arguments.out_dir]
    return command


def run_driver(command: list) -> None:
    """Runs LeafletFA's driver with the numerical libraries on the configured number of threads, without writing
    compiled files into its source folder."""
    threads = str(PROJECTION["threads"])
    environment = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")   # the environment's own numpy, not ~/.local
    log(TAG, " ".join(command))
    subprocess.run(command, env=environment, check=True)


def leafletfa_commit() -> str:
    """The commit of the LeafletFA source folder, recorded in the run record (the driver's own record cannot read it
    when the folder belongs to another user)."""
    source = load_config()["paths"]["tools"]["leafletfa_source"]
    result = subprocess.run(["git", "-c", f"safe.directory={source}", "-C", source, "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() or None


def main_test(arguments) -> None:
    """One fit's projection of every input of the main test, then its export."""
    fit = saved_fit(arguments.fit_dir)

    # The fit, linked where the driver keeps its own fit
    os.makedirs(os.path.join(arguments.out_dir, "fit"), exist_ok=True)
    link = os.path.join(arguments.out_dir, "fit", "fit.npz")
    if not os.path.lexists(link):
        os.symlink(fit, link)
    assert os.path.realpath(link) == os.path.realpath(fit), f"{link} is not the saved fit {fit}"

    # The real and content-only TEST files, and the other inputs as count matrices
    files = {"real": arguments.test_mdata, "contentonly": arguments.content_only_mdata}
    inputs = [(name, files.get(name, os.path.join(arguments.main_counts_dir, f"{arguments.dataset}_TEST_{name}.npz")))
              for name in input_names()]
    run_driver(driver_command(arguments, arguments.seed, inputs, arguments.main_counts_dir))
    export(arguments)


def inset(arguments) -> None:
    """The main fit's projection of the inset test's inputs, with the fit passed as a reference fit."""
    seed = SETTINGS["seeds"][0]   # --fit_dir is the fit of this seed
    inputs = [("real", os.path.join(arguments.main_counts_dir, f"{arguments.dataset}_TEST_real.npz"))]
    for delta in DELTAS:
        name = f"planted_d{delta}"
        inputs.append((name, os.path.join(arguments.counts_dir, f"{arguments.dataset}_TEST_{name}.npz")))
    run_driver(driver_command(arguments, seed, inputs, arguments.counts_dir,
                              reference_fit=saved_fit(arguments.fit_dir)))


def centered_log_phi(phi: np.ndarray) -> np.ndarray:
    """The embedding of the loadings: log phi (floored), minus its mean over the programs, in single precision."""
    log_phi = np.log(np.clip(phi, SETTINGS["log_phi_floor"], None))
    return (log_phi - log_phi.mean(1, keepdims=True)).astype(np.float32)


def export(arguments) -> None:
    """The main test's projections as an embedding file: the cell labels of the count matrices and the centered log
    phi of every input, rows in the same cell order."""
    labels = np.load(os.path.join(arguments.main_counts_dir, f"{arguments.dataset}_TEST_obs.npz"), allow_pickle=True)
    cells = labels["cells"].astype(str)
    out = {key: labels[key] for key in ("cells", "label", "mouse", "planted")}

    # Each input's loadings, rows reordered to the cells of the count matrices
    for name in input_names():
        factors = np.load(os.path.join(arguments.out_dir, f"factors_{name}.npz"), allow_pickle=True)
        rows = pd.Index(factors["cell_id"].astype(str)).get_indexer(cells)
        assert len(rows) == len(factors["cell_id"]) and (rows >= 0).all(), f"{name}: cells differ from the obs file"
        out[f"splicing__{name}"] = centered_log_phi(factors["phi"][rows])

    path = os.path.join(arguments.out_dir, SETTINGS["embeddings_folder"], f"{arguments.dataset}_leafletfa.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    log(TAG, f"wrote {path}")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["main_test", "inset", "export"])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--main_counts_dir", required=True, help="the main test's count matrices")
    parser.add_argument("--out_dir", required=True, help="the folder of the projections")
    parser.add_argument("--seed", type=int, choices=SETTINGS["seeds"], help="main_test: the seed of the fit")
    parser.add_argument("--fit_dir", help="main_test, inset: the fit's folder (inset: the fit of the first seed)")
    parser.add_argument("--train_mdata", help="main_test, inset: the training file (its junction order)")
    parser.add_argument("--test_mdata", help="main_test: the TEST file")
    parser.add_argument("--content_only_mdata", help="main_test: the content-only TEST file")
    parser.add_argument("--counts_dir", help="inset: the inset test's count matrices")
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"main_test": ["seed", "fit_dir", "train_mdata", "test_mdata", "content_only_mdata"],
              "inset": ["fit_dir", "train_mdata", "counts_dir"], "export": []}
    missing = [f"--{name}" for name in needed[arguments.step] if getattr(arguments, name) is None]
    if missing:
        parser.error(f"{arguments.step} needs {' '.join(missing)}")
    return arguments


def main():
    """Runs one step and writes its run record."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_{arguments.step}.json",
                     leafletfa_commit=leafletfa_commit(), settings=SETTINGS)
    steps = {"main_test": main_test, "inset": inset, "export": export}
    steps[arguments.step](arguments)


if __name__ == "__main__":
    main()

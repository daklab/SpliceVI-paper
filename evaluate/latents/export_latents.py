#!/usr/bin/env python3
"""Exports one trained model's latent spaces of the TEST cells on every input of Figure 1's tests (test_inputs.py:
real, contentonly, popavg and the planted changes), for score_latents.py. Runs on the CPU.

Models (--model_kind):
    splicevi   a SpliceVI model: its splicing and joint latent spaces (posterior means)
    scvi       an scVI model: its expression latent space (one, as the splicing inputs do not reach it)
    tuvi       tuVI: its latent mean
    trvi       TRVI: the splicing modality's shared and private means (splicing), and the mixture-of-experts mean
               (joint)
    counts     no model: the TRAIN junction reads and every TEST input as sparse matrices, for scQuint (which cannot
               read MuData files)

tuVI and TRVI are applied to the cells and junctions of their own input files (--tuvi_inputs, written when they were
trained), with the checkpoint in --checkpoint_dir. The TRVI model used is the resumed run (<run>/train/trvi/<DS>). Their
source code is read from config/paths.yaml (tools.tuvi_trvi_source). Cells outside their input files are NaN, and
in_model marks the others.

--inputs embeds only some of the inputs, and --n_planted_atses sets how many ATSEs the planted table must hold (both
used by the Figure 1c open-marker test, whose shifted ATSEs are those inside tuVI / TRVI's input).

Output: --out (.npz) with cells, label (tissue | cell type), mouse, planted and one array per <latent space>__<input>.
With counts, --out is a folder: <dataset>_TRAIN_counts.npz, <dataset>_TRAIN_cells.tsv, <dataset>_var.tsv,
<dataset>_TEST_<input>.npz and <dataset>_TEST_obs.npz.

Usage:
    python evaluate/latents/export_latents.py --model_kind splicevi --model_dir <model> --dataset TMS \
        --test_mdata <test .h5mu> --train_mdata <train .h5mu> --content_only_mdata <content-only test .h5mu> \
        --planted_atses <planted ATSEs .csv> --out <dir>/TMS_splicevi.npz
    python evaluate/latents/export_latents.py --model_kind trvi --tuvi_inputs <run>/data/tuvi_trvi_inputs/TMS \
        --checkpoint_dir <run>/train/trvi/TMS --dataset TMS ... --out <dir>/TMS_trvi.npz
    (the settings of the planted changes are in config/settings.yaml, evaluation.latents.export)
"""
import argparse
import copy
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_csr_group
from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record
from common.scvi_models import scvi_expression_latent, scvi_setup
from common.splicevi_models import load_splicevi, read_model_mudata
from evaluate.latents.test_inputs import JUNCTION_READS, TestInputs, input_names

TAG = "EXPORT LATENTS"
DEFAULTS = setting("evaluation.latents")
BASELINES = setting("training.splicing_baselines")


# ----------------------------------------------------------------------------------------------------------------------
# SpliceVI and scVI
# ----------------------------------------------------------------------------------------------------------------------

def splicevi_latents(model_dir: str, mdata, inputs: TestInputs, settings) -> dict:
    """{<latent space>__<input>: array} of a SpliceVI model: each input's junction usage and reads are put into the
    splicing modality (cells and ATSE reads unchanged) before the splicing and joint latent spaces are computed."""
    import torch
    model = load_splicevi(model_dir, mdata, setting("evaluation.splicevi_setup"), setting("evaluation.splicevi_load"))

    splicing = mdata["splicing"]
    original_ratio = splicing.layers["junc_ratio"]
    rows, columns = (inputs.atse_reads > 0).nonzero()
    latents = {}
    for name in settings["export"]["inputs"]:
        # The input's junction usage on the observed (cell, junction) entries, and its reads
        reads = inputs.junction_counts(name)
        ratio = np.asarray(reads[rows, columns]).ravel() / np.asarray(inputs.atse_reads[rows, columns]).ravel()
        if sp.issparse(original_ratio):
            splicing.layers["junc_ratio"] = sp.csr_matrix((ratio, (rows, columns)),
                                                          shape=reads.shape).astype(original_ratio.dtype)
        else:
            dense = np.asarray(original_ratio).copy()
            dense[rows, columns] = ratio
            splicing.layers["junc_ratio"] = dense.astype(original_ratio.dtype)
        splicing.layers["cell_by_junction_matrix"] = reads.astype(np.float32)
        splicing.X = reads.astype(np.float32)

        # The posterior means of both latent spaces
        with torch.no_grad():
            for latent in ("splicing", "joint"):
                latents[f"{latent}__{name}"] = np.asarray(model.get_latent_representation(
                    adata=mdata, modality=latent, give_mean=True,
                    batch_size=settings["export"]["latent_batch_size"]))
        log(TAG, f"{name}: done")
    return latents


def scvi_latents(model_dir: str, test_mdata: str, dataset: str, settings) -> dict:
    """{expression__real: array} of an scVI model (posterior means), on the TEST cells' expression, registered with
    the atlas's scVI settings (common/scvi_models.py)."""
    setup = scvi_setup(settings["dataset_atlas"][dataset])
    return {"expression__real": scvi_expression_latent(model_dir, test_mdata, setup)}


# ----------------------------------------------------------------------------------------------------------------------
# tuVI and TRVI
# ----------------------------------------------------------------------------------------------------------------------

def import_tuvi_trvi():
    """The tuVI and TRVI classes and the intron-group helper, from their source folder (config/paths.yaml)."""
    source = load_config()["paths"]["tools"]["tuvi_trvi_source"]
    if source not in sys.path:
        sys.path.insert(0, source)
    from crecerelle.models import TRVI, ZIDMTranscriptUsageVAE
    from crecerelle.utils import intron_names_2_integers
    return ZIDMTranscriptUsageVAE, TRVI, intron_names_2_integers


def read_tuvi_trvi_inputs(inputs_dir: str, inputs: TestInputs, with_expression: bool) -> dict:
    """The model's TEST cells and junctions (as rows and columns of the TEST file), the median read total of its
    training cells, its intron groups, its input of the real reads (to check the rebuild) and, for TRVI, its expression
    input."""
    import anndata as ad
    import torch
    _, _, intron_names_2_integers = import_tuvi_trvi()

    # The model's TEST input file and its training parts
    test = ad.read_h5ad(os.path.join(inputs_dir, "adata_TU_3000_test.h5ad"))
    training = [ad.read_h5ad(os.path.join(inputs_dir, f"adata_TU_3000_{part}.h5ad")) for part in ("train", "val")]

    model_inputs = dict(
        # its cells and junctions as rows and columns of the TEST file
        cells=pd.Index(inputs.obs.index.astype(str)).get_indexer(test.obs_names.astype(str)),
        junctions=pd.Index(inputs.var.index.astype(str)).get_indexer(test.var_names.astype(str)),
        # the median read total of its training cells, the scale of its input
        median_total=float(np.median(np.concatenate([np.asarray(sp.csr_matrix(part.layers["counts"]).sum(1)).ravel()
                                                     for part in training]))),
        intron_groups=intron_names_2_integers(training[0].var["intron_group"].values),
        real_input=test.X.toarray(),
        expression=None)
    if (model_inputs["cells"] < 0).any() or (model_inputs["junctions"] < 0).any():
        raise ValueError("tuVI / TRVI input cells or junctions missing from the TEST file")

    # TRVI also reads expression, for the same cells
    if with_expression:
        genes = ad.read_h5ad(os.path.join(inputs_dir, "adata_GE_3000_test.h5ad"))
        if not np.array_equal(genes.obs_names, test.obs_names):
            raise ValueError("the TRVI expression and splicing input files list different cells")
        matrix = genes.X.toarray() if sp.issparse(genes.X) else genes.X
        model_inputs["expression"] = torch.from_numpy(np.asarray(matrix, np.float32))
    return model_inputs


def tuvi_trvi_input(reads, model_inputs: dict):
    """Reads of the TEST file -> the model's input: its cells and junctions, scaled to the median read total of its
    training cells, log1p, as a dense float32 tensor."""
    import torch
    reads = sp.csr_matrix(reads[model_inputs["cells"]][:, model_inputs["junctions"]])

    # Scale each cell to the training median total, then log1p
    totals = np.asarray(reads.sum(1)).ravel()
    scaled = sp.csr_matrix(sp.diags(model_inputs["median_total"] / np.maximum(totals, 1)) @ reads)
    scaled.data = np.log1p(scaled.data)
    return torch.from_numpy(scaled.toarray().astype(np.float32))


def load_tuvi_trvi(kind: str, checkpoint_dir: str, model_inputs: dict):
    """The trained network (the one checkpoint of the run), with the original settings (training.splicing_baselines)."""
    import torch
    tuvi_class, trvi_class, _ = import_tuvi_trvi()

    # The run's one checkpoint
    checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, "*checkpoint.pth")))
    if len(checkpoints) != 1:
        raise FileNotFoundError(f"{checkpoint_dir}: expected one checkpoint, found {len(checkpoints)}")
    log(TAG, f"checkpoint {checkpoints[0]}")

    # The network with the original settings
    groups = model_inputs["intron_groups"]
    if kind == "tuvi":
        tuvi = BASELINES["tuvi"]
        network = tuvi_class(input_dim=len(groups),
                             num_intron_groups=len(np.unique(groups)),
                             intron_groups=groups,
                             latent_dim=tuvi["latent_dim"],
                             beta=tuvi["beta"],
                             num_hidden_layers=tuvi["hidden_layers"],
                             num_hidden_units=tuvi["hidden_units"],
                             dropout_rate=tuvi["dropout"],
                             device="cpu")
    else:
        trvi = BASELINES["trvi"]
        network = trvi_class(input_dim=[model_inputs["expression"].shape[1], len(groups)],
                             num_intron_groups=len(np.unique(groups)),
                             intron_groups=groups,
                             latent_dim=trvi["latent_dim"],
                             beta=trvi["beta"],
                             num_hidden_layers=trvi["hidden_layers"],
                             num_hidden_units=trvi["hidden_units"],
                             likelihoods=trvi["likelihoods"],
                             scaling_factor=trvi["scaling_factor"],
                             temp=trvi["temperature"],
                             learn_modality_weighting=trvi["learn_modality_weighting"],
                             dropout_rate=trvi["dropout"],
                             device="cpu")

    # Its trained weights
    network.load_state_dict(torch.load(checkpoints[0], map_location="cpu", weights_only=False)["model_state_dict"])
    network.eval()
    return network


def tuvi_trvi_forward(kind: str, network, x, expression, batch_size: int):
    """The latent means of every cell, in batches: (splicing, joint) arrays, joint None for tuVI."""
    import torch
    splicing, joint = [], []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = slice(start, start + batch_size)
            # tuVI: one latent space
            if kind == "tuvi":
                splicing.append(network.variational_posterior(x[batch], None)["Latent mean"].numpy())
                continue

            # TRVI: the splicing latent (shared and private means) and the joint mixture's mean
            posterior = network.variational_posterior((expression[batch], x[batch]), (None, None, None, None))
            second = posterior["Modality 2"]
            splicing.append(torch.cat([second["Shared latent mean"], second["Private latent mean"]], 1).numpy())
            mixture = posterior["Mixture of experts"]
            joint.append(mixture[next(key for key in mixture if "mean" in key.lower())].numpy())
    return np.concatenate(splicing), (np.concatenate(joint) if joint else None)


def tuvi_trvi_latents(kind: str, inputs_dir: str, checkpoint_dir: str, inputs: TestInputs, settings) -> dict:
    """{<latent space>__<input>: array, in_model: mask} of tuVI or TRVI, on the cells and junctions of its inputs."""
    model_inputs = read_tuvi_trvi_inputs(inputs_dir, inputs, with_expression=kind == "trvi")

    # The rebuilt input of the real reads must equal the model's input file
    if np.abs(tuvi_trvi_input(inputs.junction_reads, model_inputs).numpy() - model_inputs["real_input"]).max() >= 1e-3:
        raise AssertionError("the rebuilt tuVI / TRVI input differs from the model's input file")

    network = load_tuvi_trvi(kind, checkpoint_dir, model_inputs)

    latents = {}
    for name in settings["export"]["inputs"]:
        x = tuvi_trvi_input(inputs.junction_counts(name), model_inputs)
        splicing, joint = tuvi_trvi_forward(kind, network, x, model_inputs["expression"],
                                            settings["export"]["tuvi_trvi_batch"])
        for latent, values in (("splicing", splicing), ("joint", joint)):
            if values is not None:   # in TEST order, NaN for the cells outside the model's inputs
                full = np.full((inputs.n_cells, values.shape[1]), np.nan, np.float32)
                full[model_inputs["cells"]] = values
                latents[f"{latent}__{name}"] = full
        log(TAG, f"{kind} {name}: done")

    latents["in_model"] = np.isin(np.arange(inputs.n_cells), model_inputs["cells"])
    return latents


# ----------------------------------------------------------------------------------------------------------------------
# The inputs for scQuint
# ----------------------------------------------------------------------------------------------------------------------

def write_counts(out_dir: str, dataset: str, train_mdata: str, inputs: TestInputs, settings) -> None:
    """The TRAIN junction reads, the junction table and every TEST input as sparse float32 matrices (the inputs of
    scQuint)."""
    os.makedirs(out_dir, exist_ok=True)

    # The TRAIN reads and cells
    with h5py.File(train_mdata, "r") as handle:
        train_reads = read_csr_group(handle[JUNCTION_READS], dtype=None)
        train_obs = read_elem(handle["obs"])
    sp.save_npz(os.path.join(out_dir, f"{dataset}_TRAIN_counts.npz"), train_reads.astype(np.float32).tocsr())
    pd.DataFrame({"cell": train_obs.index.astype(str)}).to_csv(os.path.join(out_dir, f"{dataset}_TRAIN_cells.tsv"),
                                                              sep="\t", index=False)

    # The junction table, every TEST input and the TEST cell labels
    columns = ["junction_id", "event_id", "gene_id", "gene_name", "chromosome", "strand"]
    inputs.var[columns].astype(str).to_csv(os.path.join(out_dir, f"{dataset}_var.tsv"), sep="\t")
    for name in settings["export"]["inputs"]:
        sp.save_npz(os.path.join(out_dir, f"{dataset}_TEST_{name}.npz"),
                    sp.csr_matrix(inputs.junction_counts(name)).astype(np.float32))
        log(TAG, f"wrote {name}")
    np.savez_compressed(os.path.join(out_dir, f"{dataset}_TEST_obs.npz"), **inputs.cell_labels())


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments, and the settings with any options given (config/settings.yaml, evaluation.latents)."""
    export = DEFAULTS["export"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # The model and the data
    parser.add_argument("--model_kind", required=True, choices=["splicevi", "scvi", "tuvi", "trvi", "counts"])
    parser.add_argument("--dataset", required=True, choices=list(DEFAULTS["datasets"]), help="file prefix")
    parser.add_argument("--model_dir", help="splicevi / scvi: the saved model")
    parser.add_argument("--tuvi_inputs", help="tuvi / trvi: the folder of the model's input files")
    parser.add_argument("--checkpoint_dir", help="tuvi / trvi: the folder holding the model's checkpoint")
    parser.add_argument("--test_mdata", required=True, help="the TEST file (.h5mu)")
    parser.add_argument("--train_mdata", required=True, help="the TRAIN file, for the population PSI")
    parser.add_argument("--content_only_mdata", required=True, help="the content-only copy of the TEST file")
    parser.add_argument("--planted_atses", required=True, help="the ATSEs with a planted change (atse, dom_j, sec_j)")
    parser.add_argument("--out", required=True, help=".npz file (a folder for counts)")

    # The planted changes (defaults from the settings)
    parser.add_argument("--planted_fraction", type=float, default=export["planted_fraction"])
    parser.add_argument("--planted_cells_seed", type=int, default=export["planted_cells_seed"])
    parser.add_argument("--redraw_seed", type=int, default=export["redraw_seed"])
    parser.add_argument("--n_planted_atses", type=int, default=export["n_planted_atses"],
                        help=f"ATSEs the --planted_atses table must hold (default {export['n_planted_atses']})")
    parser.add_argument("--inputs", nargs="+", choices=input_names(DEFAULTS["planted_deltas"]),
                        default=input_names(DEFAULTS["planted_deltas"]),
                        help="the inputs to embed (default every input of the tests)")
    arguments = parser.parse_args()

    # The options each kind of model needs
    needed = {"splicevi": ["model_dir"],
              "scvi": ["model_dir"],
              "tuvi": ["tuvi_inputs", "checkpoint_dir"],
              "trvi": ["tuvi_inputs", "checkpoint_dir"],
              "counts": []}[arguments.model_kind]
    missing = [f"--{name}" for name in needed if not getattr(arguments, name)]
    if missing:
        parser.error(f"{arguments.model_kind} needs {' '.join(missing)}")

    # The settings, with the options given
    settings = copy.deepcopy(DEFAULTS)
    settings["export"].update(planted_fraction=arguments.planted_fraction,
                              planted_cells_seed=arguments.planted_cells_seed,
                              redraw_seed=arguments.redraw_seed,
                              n_planted_atses=arguments.n_planted_atses,
                              inputs=arguments.inputs)
    return arguments, settings


def main():
    """Build the inputs, export the model's latent spaces and write them."""
    arguments, settings = parse_arguments()
    record_dir = arguments.out if arguments.model_kind == "counts" else os.path.dirname(os.path.abspath(arguments.out))
    stem = os.path.basename(os.path.normpath(arguments.out)).split(".")[0]
    write_run_record(record_dir, vars(arguments), file_name=f"run_info_{stem}.json", settings=settings["export"],
                     planted_deltas=settings["planted_deltas"], splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # The real reads and every changed input of the tests
    inputs = TestInputs(arguments.test_mdata, arguments.train_mdata, arguments.content_only_mdata,
                        arguments.planted_atses, settings["export"])
    log(TAG, f"{arguments.dataset}: {inputs.n_cells:,} TEST cells, {inputs.n_junctions:,} junctions, "
             f"{inputs.n_atses:,} ATSEs, {inputs.planted.sum():,} planted cells")

    # scQuint's inputs only, or one model's latent spaces
    if arguments.model_kind == "counts":
        write_counts(arguments.out, arguments.dataset, arguments.train_mdata, inputs, settings)
        return
    if arguments.model_kind == "splicevi":
        latents = splicevi_latents(arguments.model_dir, read_model_mudata(arguments.test_mdata), inputs, settings)
    elif arguments.model_kind == "scvi":
        latents = scvi_latents(arguments.model_dir, arguments.test_mdata, arguments.dataset, settings)
    else:
        latents = tuvi_trvi_latents(arguments.model_kind, arguments.tuvi_inputs, arguments.checkpoint_dir, inputs,
                                    settings)

    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    np.savez_compressed(arguments.out, **inputs.cell_labels(), **latents)
    log(TAG, f"wrote {arguments.out}: {sorted(key for key in latents if '__' in key)}")


if __name__ == "__main__":
    main()

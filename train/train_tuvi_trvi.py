#!/usr/bin/env python3
"""Train tuVI or TRVI on one dataset with their authors' code (the crecerelle package), as comparison methods of
Figure 1.

tuVI models the junction reads of each cell (zero-inflated Dirichlet-multinomial over intron groups, here the ATSEs).
TRVI models gene expression (zero-inflated negative binomial) and junction reads together. Both are built and trained
with the authors' classes and training functions (crecerelle.models, crecerelle.training_utils train_VAE and
train_MMVAEplus) and the settings of training.splicing_baselines.tuvi / trvi: He initialization, AdamW, batches of
256 cells, early stopping on the validation loss. The authors' trainer keeps only the checkpoint with the best
validation loss (network, optimizer and the losses of every epoch up to it).

TRVI is trained in two runs, as in the paper. The first run has the KL warm-up and the temperature annealing. The second
(--resume) starts from the first run's best checkpoint (network and optimizer) with warm-up and annealing off, so it
continues at full KL weight and temperature. The original first runs and the original TMS resumed run were stopped by
the job time limit, after the numbers of epochs in trvi.stop_after_epochs. The runs here stop after the same numbers of
epochs (an empty entry: the run ends at max_epochs or by early stopping). The TRVI results reported in the paper use the
resumed runs, and --resume needs the first run to have finished. Trained instead as one uninterrupted run
(--max_epochs 1000 and no --resume), TRVI gives Figure 1 scores close to those of the resumed runs (train/README.md).

Inputs: the run's tuVI / TRVI input files of the dataset (<run>/data/tuvi_trvi_inputs/<dataset>, written by
data/make_tuvi_trvi_inputs.py, or --inputs_dir): adata_TU_3000_{train,val}.h5ad, adata_GE_3000_{train,val}.h5ad
(TRVI) and cell_types.tsv.

Outputs, in <run>/train/tuvi/<dataset>/, <run>/train/trvi_first_run/<dataset>/ and <run>/train/trvi/<dataset>/:
the best checkpoint (<dataset>_3000_<model name>_epochs_<epoch>_checkpoint.pth), the authors' loss plot
(figures/tabulaMuris/) and run_info.json. The losses of every tenth batch and of every epoch are printed to the job
log. A killed run leaves its best checkpoint in the trainer's models/ folder, and a rerun stops until the model's
folder is deleted.

Runs in the tuVI and TRVI environment (paths.yaml interpreters.tuvi_trvi_python), on one GPU of the type the original
runs used (NVIDIA L40S, training.splicing_baselines.tuvi_trvi_gpu; the environment's PyTorch has no kernels for the
newer b6k GPUs).

Usage:
    export PYTHONPATH=$PWD
    <tuvi_trvi_python> -u train/train_tuvi_trvi.py --model tuvi --dataset TMS --run_id <run>
    <tuvi_trvi_python> -u train/train_tuvi_trvi.py --model trvi --dataset TMS --run_id <run>
    <tuvi_trvi_python> -u train/train_tuvi_trvi.py --model trvi --resume --dataset TMS --run_id <run>
"""
import argparse
import glob
import os
import shutil
import sys

import numpy as np

from common.config import load_config, run_directory, setting
from common.messages import log
from train.baselines import check_own_folder
from train.training import function_location, model_directory, write_training_record

TAG = "TRAIN TUVI TRVI"
BASELINES = setting("training.splicing_baselines")

# The model names in the checkpoint file names, as in the original runs (crecerelle names files by them)
CHECKPOINT_NAMES = {"tuvi": "tuVI_ZIDM_{seed}_Beta_010", "trvi": "TRVI_{seed}_ZINB_ZIDM_010"}

# The label of the authors' loss plot, and the folders their trainer writes into (relative to the working folder)
LOSS_TYPE = "VariationalELBO"
TRAINER_FOLDERS = ("models", os.path.join("figures", "tabulaMuris"))


# ----------------------------------------------------------------------------------------------------------------------
# The authors' code and the input files
# ----------------------------------------------------------------------------------------------------------------------

def import_crecerelle():
    """The crecerelle modules used here, from the source folder of paths.yaml (tools.tuvi_trvi_source)."""
    source = load_config()["paths"]["tools"]["tuvi_trvi_source"]
    if source not in sys.path:
        sys.path.insert(0, source)
    import crecerelle.models as models
    import crecerelle.training_utils as training_utils
    import crecerelle.utils as utils
    return models, training_utils, utils


def read_inputs(inputs_dir: str, with_expression: bool) -> dict:
    """The training and validation parts of the input files (junctions, and expression for TRVI) and the cell types."""
    import anndata as ad
    import pandas as pd

    def parts(kind: str) -> dict:
        """The training and validation parts of one kind of input file (TU: junctions, GE: expression)."""
        return {part: ad.read_h5ad(os.path.join(inputs_dir, f"adata_{kind}_3000_{part}.h5ad"))
                for part in ("train", "val")}

    # The junction files and the cell types, and the expression files for TRVI
    cell_types = pd.read_csv(os.path.join(inputs_dir, "cell_types.tsv"), sep="\t").iloc[:, 0].astype(str).values
    inputs = dict(junctions=parts("TU"), cell_types=cell_types)
    if with_expression:
        inputs["expression"] = parts("GE")
    return inputs


def dense_tensor(matrix):
    """A sparse or dense matrix as a dense single-precision torch tensor."""
    import scipy.sparse as sp
    import torch
    return torch.from_numpy(np.asarray(matrix.toarray() if sp.issparse(matrix) else matrix, np.float32))


# ----------------------------------------------------------------------------------------------------------------------
# Data loaders
# ----------------------------------------------------------------------------------------------------------------------

def junction_dataset(utils, junctions, cell_types):
    """tuVI's dataset of one part: junction counts (layers["counts"]) and levels (X), cell type and tissue."""
    return utils.TranscriptUsageDataset(cell_intron_counts=dense_tensor(junctions.layers["counts"]),
                                        cell_intron_levels=dense_tensor(junctions.X),
                                        ontology=junctions.obs["cell_type"].to_numpy(),
                                        tissue=junctions.obs["tissue"].to_numpy(),
                                        cell_types=cell_types,
                                        transform_intron_counts=None,
                                        transform_intron_levels=None,
                                        transform_ontology="one-hot")


def joint_dataset(utils, expression, junctions, cell_types):
    """TRVI's dataset of one part: expression and junction counts and levels, cell type and tissue."""
    return utils.GeneExpressionTranscriptUsageDataset(cell_gene_counts=dense_tensor(expression.layers["counts"]),
                                                      cell_gene_levels=dense_tensor(expression.X),
                                                      cell_intron_counts=dense_tensor(junctions.layers["counts"]),
                                                      cell_intron_levels=dense_tensor(junctions.X),
                                                      ontology=junctions.obs["cell_type"].to_numpy(),
                                                      tissue=junctions.obs["tissue"].to_numpy(),
                                                      cell_types=cell_types,
                                                      transform_gene_counts=None,
                                                      transform_intron_counts=None,
                                                      transform_intron_levels=None,
                                                      transform_ontology="one-hot")


def data_loaders(utils, model: str, inputs: dict, batch_size: int) -> tuple:
    """The training loader (shuffled) and the validation loader (in order)."""
    from torch.utils.data import DataLoader

    # One dataset per part, junctions only for tuVI
    datasets = {}
    for part in ("train", "val"):
        if model == "tuvi":
            datasets[part] = junction_dataset(utils, inputs["junctions"][part], inputs["cell_types"])
        else:
            datasets[part] = joint_dataset(utils, inputs["expression"][part], inputs["junctions"][part],
                                           inputs["cell_types"])

    return (DataLoader(datasets["train"], batch_size, shuffle=True),
            DataLoader(datasets["val"], batch_size, shuffle=False))


# ----------------------------------------------------------------------------------------------------------------------
# The networks and their optimizer
# ----------------------------------------------------------------------------------------------------------------------

def network_arguments(model: str, settings: dict, inputs: dict, intron_groups: np.ndarray, device: str) -> dict:
    """Every argument of the tuVI (ZIDMTranscriptUsageVAE) or TRVI constructor, from the settings and the inputs."""
    common = dict(num_intron_groups=len(np.unique(intron_groups)),
                  intron_groups=intron_groups,
                  latent_dim=settings["latent_dim"],
                  beta=settings["beta"],
                  num_hidden_layers=settings["hidden_layers"],
                  num_hidden_units=settings["hidden_units"],
                  dropout_rate=settings["dropout"],
                  scaling_factor=settings["scaling_factor"],
                  device=device)
    if model == "tuvi":
        return dict(input_dim=len(intron_groups), **common)

    # TRVI: the two modalities' input sizes, likelihoods, temperature and the learned modality weights
    return dict(input_dim=[inputs["expression"]["train"].n_vars, inputs["junctions"]["train"].n_vars],
                likelihoods=settings["likelihoods"],
                temp=settings["temperature"],
                learn_modality_weighting=settings["learn_modality_weighting"],
                **common)


def he_initialization(layer) -> None:
    """He (Kaiming) uniform weights and zero biases for every linear layer, as in the authors' notebooks."""
    import torch
    if isinstance(layer, torch.nn.Linear):
        torch.nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
        if layer.bias is not None:
            torch.nn.init.zeros_(layer.bias)


def build_network(models, model: str, arguments: dict, device: str):
    """The network, initialized as in the original runs. TRVI's modality weights start equal (the scale encoder of the
    weighting network starts at zero)."""
    import torch
    network_class = models.ZIDMTranscriptUsageVAE if model == "tuvi" else models.TRVI
    network = network_class(**arguments)
    network.apply(he_initialization)

    # TRVI: zero weights and bias of the weighting network's scale encoder
    if model == "trvi":
        torch.nn.init.constant_(network.weighting_encoder.scale_encoder.weight, 0.0)
        torch.nn.init.constant_(network.weighting_encoder.scale_encoder.bias, 0.0)

    network.to(device)
    return network


def optimizer_arguments(settings: dict) -> dict:
    """The arguments of torch.optim.AdamW: the settings' learning rate and weight decay."""
    return dict(lr=settings["lr"], weight_decay=settings["weight_decay"])


def resume_state(network, optimizer, first_run_dir: str, device: str) -> str:
    """Load the network and optimizer state of the first TRVI run's best checkpoint (the one checkpoint in its
    folder). Returns the checkpoint's path."""
    import torch

    # The first run's one checkpoint
    checkpoints = sorted(glob.glob(os.path.join(first_run_dir, "*checkpoint.pth")))
    assert len(checkpoints) == 1, f"{first_run_dir}: expected one checkpoint, found {checkpoints}"

    # Its network and optimizer state
    checkpoint = torch.load(checkpoints[0], map_location=device, weights_only=False)
    network.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    log(TAG, f"resumed from {checkpoints[0]} (epoch {checkpoint['epoch']}, validation loss "
             f"{checkpoint['val_loss'][-1]})")
    return checkpoints[0]


# ----------------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------------

def trainer_arguments(model: str, settings: dict, dataset: str, resume: bool, device: str) -> dict:
    """The arguments of the authors' training function (train_VAE for tuVI, train_MMVAEplus for TRVI), without the
    network, optimizer and data loaders."""
    stage = "resume" if resume else "first_run"
    stop = settings.get("stop_after_epochs", {}).get(stage, {}).get(dataset)
    arguments = dict(lr_scheduler=None,
                     num_epochs=stop if stop is not None else settings["max_epochs"],
                     model_name=CHECKPOINT_NAMES[model].format(seed=settings["seed"]),
                     dataset_name=f"{dataset}_3000",
                     loss_type=LOSS_TYPE,
                     patience=settings["early_stopping_patience"])
    if model == "tuvi":
        return dict(arguments, count_data_included=True)

    # TRVI: warm-up and annealing (off when resumed), posterior samples and the improvement threshold
    schedule = settings["resume"] if resume else settings
    return dict(arguments,
                num_epochs_kl_warmup=schedule["n_epochs_kl_warmup"],
                num_epochs_temp_annealing=schedule["n_epochs_temperature_annealing"],
                num_samples=settings["num_samples"],
                min_delta=settings["min_delta"],
                device=device)


def output_directory(run_id: str, model: str, dataset: str, resume: bool) -> str:
    """The model's folder in the run: train/tuvi/<dataset>, train/trvi_first_run/<dataset> or train/trvi/<dataset>."""
    group = "trvi_first_run" if model == "trvi" and not resume else model
    return model_directory(run_id, group, variant=dataset)


def collect_checkpoint(out_dir: str) -> str:
    """Move the best checkpoint from the trainer's models/ folder into the model's folder, where the evaluation reads
    it, and remove the then empty models/ folder. Returns the checkpoint's path."""
    checkpoints = sorted(glob.glob(os.path.join(out_dir, "models", "*checkpoint.pth")))
    assert len(checkpoints) == 1, f"expected one best checkpoint, found {checkpoints}"
    target = os.path.join(out_dir, os.path.basename(checkpoints[0]))
    shutil.move(checkpoints[0], target)
    os.rmdir(os.path.join(out_dir, "models"))
    return target


def seed_torch_numpy(seed: int) -> None:
    """Seed torch (CPU and GPU) and numpy, as the original training script did."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["tuvi", "trvi"])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--run_id", required=True, help="run whose output folder holds the inputs and gets the model")
    parser.add_argument("--resume", action="store_true",
                        help="TRVI: continue from the first run's best checkpoint, warm-up and annealing off")

    # Options for checks
    parser.add_argument("--inputs_dir", default=None,
                        help="tuVI / TRVI input folder to use instead of <run>/data/tuvi_trvi_inputs/<dataset>")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="train for this many epochs instead of the settings' number (for checks)")

    arguments = parser.parse_args()
    if arguments.resume and arguments.model != "trvi":
        parser.error("--resume is for TRVI")
    return arguments


def prepare(arguments, settings: dict, training_utils, device: str) -> tuple:
    """The input folder, the model's folder (a folder of the run holding no checkpoint, with the trainer's folders)
    and the run record."""
    inputs_dir = arguments.inputs_dir or run_directory(load_config(), arguments.run_id, "data", "tuvi_trvi_inputs",
                                                        arguments.dataset)
    out_dir = output_directory(arguments.run_id, arguments.model, arguments.dataset, arguments.resume)

    # The model's folder: the run's own, without a checkpoint of an earlier run
    check_own_folder(arguments.run_id, out_dir)
    for folder in (out_dir, os.path.join(out_dir, "models")):
        assert not glob.glob(os.path.join(folder, "*checkpoint.pth")), f"{folder} already holds a checkpoint"
    for folder in TRAINER_FOLDERS:
        os.makedirs(os.path.join(out_dir, folder), exist_ok=True)

    write_training_record(out_dir, vars(arguments), inputs_dir=inputs_dir, model_settings=settings,
                          trainer_settings=trainer_arguments(arguments.model, settings, arguments.dataset,
                                                             arguments.resume, device),
                          tuvi_trvi_code=function_location(training_utils.train_VAE))
    return inputs_dir, out_dir


def main():
    """Read the inputs, build the seeded network (from the first run's best checkpoint when resuming), train it with
    the authors' trainer and keep its best checkpoint."""
    import torch
    arguments = parse_arguments()
    models, training_utils, utils = import_crecerelle()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # The settings, with a short check's number of epochs (--max_epochs) in place of the configured maximum
    settings = BASELINES[arguments.model]
    if arguments.max_epochs is not None:
        settings["stop_after_epochs"] = {}
        settings["max_epochs"] = arguments.max_epochs

    # The inputs, the model's folder and the run record
    inputs_dir, out_dir = prepare(arguments, settings, training_utils, device)
    inputs = read_inputs(inputs_dir, with_expression=arguments.model == "trvi")
    intron_groups = utils.intron_names_2_integers(inputs["junctions"]["train"].var["intron_group"].values)
    log(TAG, f"{arguments.model} {arguments.dataset}{' (resumed)' if arguments.resume else ''}, seed "
             f"{settings['seed']}, {device}: {inputs_dir} -> {out_dir}")

    # Seed, then the data loaders, the network and its optimizer (in the order of the original training script)
    seed_torch_numpy(settings["seed"])
    loaders = data_loaders(utils, arguments.model, inputs, settings["batch_size"])
    network = build_network(models, arguments.model,
                            network_arguments(arguments.model, settings, inputs, intron_groups, device), device)
    optimizer = torch.optim.AdamW(network.parameters(), **optimizer_arguments(settings))
    if arguments.resume:
        resume_state(network, optimizer, output_directory(arguments.run_id, "trvi", arguments.dataset, False), device)

    # Train in the model's folder (the authors' trainer writes into ./models and ./figures/tabulaMuris)
    os.chdir(out_dir)
    trainer = training_utils.train_VAE if arguments.model == "tuvi" else training_utils.train_MMVAEplus
    trainer(model=network, optimizer=optimizer, dataloaders=loaders,
            **trainer_arguments(arguments.model, settings, arguments.dataset, arguments.resume, device))
    log(TAG, f"best checkpoint {collect_checkpoint(out_dir)}")


if __name__ == "__main__":
    main()

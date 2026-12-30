#!/usr/bin/env python3
"""Fit one of the two transfer models: the first AB SpliceVI replicate adapted to the EasySci training-nuclei
metacells, with either its decoders or its encoders fine-tuned (config/settings.yaml, `training.transfer_*`).

finetuned_decoders (the main EasySci model): SPLICEVI.finetune_decoders, which trains both decoders and one
technology input on the EasySci metacells together with a fixed set of AB training cells (the replay subset), and keeps
the encoders. The metacells are read from the EasySci model-ready AnnData (paths.data.easysci_model_ready) and put in
the AB model's gene and junction space: expression counts are the raw counts, the size factor their sum, and PSI the
junction reads over the ATSE reads. torch is seeded before anything is loaded, and the base model is loaded twice (once
per data set), which fixes the random numbers the fine-tuning draws.
Outputs in <run>/train/transfer_finetuned_decoders/: model.pt (with the fine-tuning history and settings), checkpoint/
(the best state, saved at every improvement), train.log (SpliceVI's fine-tuning messages) and run_info.json.

finetuned_encoders: the decoders are frozen and the encoders trained with SPLICEVI.train, with the gene dispersions, the
ATSE concentrations, the expression zero-inflation head and the per-gene expression offset also trained, on the EasySci
training-nuclei MuData (every metacell, of which scvi-tools keeps 10% aside for early stopping). The decoders' depth
inputs are standardized with statistics of the EasySci metacells.
Outputs in <run>/train/transfer_finetuned_encoders/: model/model.pt, train_history.csv, result.json (settings, what was
trained, and the epochs: epochs_run and best_epoch_reconstruction_loss_validation) and run_info.json.

Usage:
    python train/train_transfer.py --model finetuned_decoders --run_id <run>
    python train/train_transfer.py --model finetuned_encoders --run_id <run>
"""
import argparse
import json
import logging
import os

import numpy as np

from common.config import load_config, setting
from common.messages import log
from common.splicevi_models import load_splicevi, read_model_mudata
from train.training import (data_file, function_location, model_directory, resolve, seed_everything,
                            signature_defaults, write_training_record)

TAG = "TRAIN TRANSFER"

# Parameters trained on top of the encoders: the noise model (gene dispersion, ATSE concentration, expression
# zero-inflation head) and the per-gene expression offset (bias of the expression decoder's output layer)
NOISE_PARAMETERS = ("px_r", "log_phi_j", "z_decoder_expression.px_dropout_decoder.")
GENE_OFFSET_PARAMETERS = ("z_decoder_expression.px_scale_decoder.0.bias",)
DECODERS = ("z_decoder_expression", "z_decoder_splicing")


# ----------------------------------------------------------------------------------------------------------------------
# Fine-tuned decoders
# ----------------------------------------------------------------------------------------------------------------------

def query_metacells(splicing_path: str, expression_path: str, reference):
    """The EasySci metacells of the model-ready AnnData (splicing and expression files) as a
    MuData in the reference's gene and junction space, with every layer the model reads."""
    import anndata as ad
    import mudata as mu
    import pandas as pd
    import scipy.sparse as sp
    splicing = ad.read_h5ad(splicing_path)
    expression = ad.read_h5ad(expression_path)

    assert (splicing.obs_names == expression.obs_names).all()
    assert splicing.n_vars == reference["splicing"].n_vars and expression.n_vars == reference["rna"].n_vars

    # Counts as single precision: expression, junction and ATSE reads
    obs = pd.DataFrame(index=[f"u{i}" for i in range(splicing.n_obs)])
    obs["mouse.id"] = "easysci"
    counts = sp.csr_matrix(expression.layers["raw"]).astype(np.float32)
    junction_reads = sp.csr_matrix(splicing.layers["cell_by_junction_matrix"]).astype(np.float32)
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"]).astype(np.float32)
    library_size = np.asarray(counts.sum(1)).reshape(-1, 1).astype(np.float32)

    # The expression modality: raw counts and their sum as the size factor
    rna = ad.AnnData(X=counts, obs=obs.copy(), var=reference["rna"].var.copy())
    rna.layers["length_norm"] = counts
    rna.obsm["X_library_size"] = library_size

    # The splicing modality: reads, observed ATSEs and PSI (0 where the ATSE has no reads)
    junctions = ad.AnnData(X=junction_reads, obs=obs.copy(), var=reference["splicing"].var.copy())
    junctions.layers["cell_by_junction_matrix"] = junction_reads
    junctions.layers["cell_by_cluster_matrix"] = atse_reads
    junctions.layers["psi_mask"] = (atse_reads > 0).astype(np.float32).tocsr()
    atse_dense = atse_reads.toarray()
    junctions.layers["junc_ratio"] = np.where(atse_dense > 0, junction_reads.toarray() / np.maximum(atse_dense, 1),
                                              0).astype(np.float32)
    del atse_dense

    # The MuData, with the donor and size factor in the cell tables
    mdata = mu.MuData({"rna": rna, "splicing": junctions})
    mdata.obs = obs.copy()
    mdata.obsm["X_library_size"] = library_size
    mdata["rna"].obs["mouse.id"] = "easysci"
    mdata["rna"].obs["X_library_size"] = library_size[:, 0]
    return mdata


def log_to_file(path: str) -> None:
    """Also write SpliceVI's progress messages (logger "splicevi") to a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handler = logging.FileHandler(path, mode="w")
    handler.setFormatter(logging.Formatter("[splicevi] %(message)s"))
    logging.getLogger("splicevi").addHandler(handler)


def finetuned_decoders(arguments) -> None:
    """Fine-tune the base model's decoders on the EasySci metacells with the AB replay cells and save it."""
    import torch
    from splicevi import SPLICEVI
    spec = setting("training.transfer_finetuned_decoders")
    out_dir = model_directory(arguments.run_id, "transfer_finetuned_decoders")

    # The inputs: base model, replay cells and the EasySci model-ready AnnData
    base = spec["base_model"]
    base_dir = arguments.base_model or model_directory(arguments.run_id, base["group"], base["replicate"])
    reference_path = arguments.reference or data_file(arguments.run_id, spec["reference_cells"])
    easysci_files = load_config()["paths"]["data"]["easysci_model_ready"]
    query_path = arguments.query or easysci_files["training_splicing"]
    query_expression_path = arguments.query_expression or easysci_files["training_expression"]

    # Every argument of finetune_decoders: its defaults with the settings put in. torch is seeded here, before the
    # models load, so finetune_decoders must not seed it again
    overrides = dict(seed=spec["seed"], max_minutes=spec["max_minutes"], set_torch_seed=False,
                     checkpoint_dir=os.path.join(out_dir, "checkpoint"))
    if arguments.max_epochs is not None:
        overrides["max_epochs"] = arguments.max_epochs
    finetune = resolve(signature_defaults(SPLICEVI.finetune_decoders, skip=("query_mdata", "reference_mdata")),
                       overrides, "SPLICEVI.finetune_decoders")
    write_training_record(out_dir, vars(arguments), base_model=base_dir, reference_cells=reference_path,
                          query=query_path, query_expression=query_expression_path, finetune_settings=finetune, splicevi_source=function_location(SPLICEVI))

    # Seed, read the data, and load the base model on each data set (the second load only registers the replay cells,
    # in the order that fixes the random numbers)
    torch.manual_seed(spec["seed"])
    reference = read_model_mudata(reference_path)
    query = query_metacells(query_path, query_expression_path, reference)
    setup, load = setting("evaluation.splicevi_setup"), spec["load"]
    model = load_splicevi(base_dir, query, setup, load)
    load_splicevi(base_dir, reference, setup, load)
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")
    log(TAG, f"{query.n_obs} EasySci metacells, {reference.n_obs} AB replay cells; base model {base_dir}")

    # Fine-tune and save
    log_to_file(os.path.join(out_dir, "train.log"))
    model.finetune_decoders(query, reference, **finetune)
    model.save(out_dir, overwrite=True)
    log(TAG, f"saved {out_dir}")


# ----------------------------------------------------------------------------------------------------------------------
# Fine-tuned encoders
# ----------------------------------------------------------------------------------------------------------------------

def refit_depth_statistics(model, notes: dict) -> None:
    """Standardize the decoders' depth inputs with the statistics of the data the model is now registered on."""
    model.init_depth_covariate_stats_from_adata()
    notes["depth_cov_mean_used"] = model.module.depth_cov_mean.cpu().tolist()
    notes["depth_cov_std_used"] = model.module.depth_cov_std.cpu().tolist()


def freeze_decoders(model, train_noise: bool, train_gene_offset: bool) -> dict:
    """Freeze both decoders, then make the noise model and the per-gene expression offset trainable again when asked.
    Returns what is frozen and trained, and the numbers of trainable and all parameters."""
    module = model.module
    for parameter in module.parameters():
        parameter.requires_grad = True
    for name in DECODERS:
        for parameter in getattr(module, name).parameters():
            parameter.requires_grad = False

    # The parameters trained on top of the encoders
    extra = (NOISE_PARAMETERS if train_noise else ()) + (GENE_OFFSET_PARAMETERS if train_gene_offset else ())
    trained = [name for name, parameter in module.named_parameters()
               if any(name == key or name.startswith(key) for key in extra)]
    for name, parameter in module.named_parameters():
        if name in trained:
            parameter.requires_grad = True

    missing = [key for key in extra if not any(name == key or name.startswith(key) for name in trained)]
    assert not missing, f"parameters not found: {missing}"

    return dict(
        frozen_modules=list(DECODERS),
        extra_trained=trained,
        n_trainable_params=sum(p.numel() for p in module.parameters() if p.requires_grad),
        n_params=sum(p.numel() for p in module.parameters()),
    )


def epochs_summary(model, out_dir: str) -> dict:
    """Write the per-epoch losses to train_history.csv and return the epochs run and the best and last validation
    losses (reconstruction and ELBO). A loaded model keeps its new history on the trainer's logger."""
    import pandas as pd
    history = model.trainer.logger.history or model.history
    frames = [table.rename(columns=lambda column: key) if table.shape[1] == 1 else table
              for key, table in history.items()]
    table = pd.concat(frames, axis=1)
    table.to_csv(os.path.join(out_dir, "train_history.csv"))

    # The epochs run, and the epoch and value of the best and last validation losses
    summary = {"epochs_run": int(len(table["reconstruction_loss_validation"].dropna()))}
    for key in ("reconstruction_loss_validation", "elbo_validation"):
        values = table[key].dropna()
        summary[f"best_epoch_{key}"] = int(values.values.argmin())
        summary[f"best_{key}"] = float(values.min())
        summary[f"last_{key}"] = float(values.iloc[-1])
    return summary


def encoder_training_arguments(spec: dict, max_epochs: int | None) -> dict:
    """Every argument of SPLICEVI.train for the fine-tuned encoders: the defaults with the settings put in."""
    from splicevi import SPLICEVI
    overrides = dict(spec["train"])
    if max_epochs is not None:
        overrides["max_epochs"] = max_epochs
    return resolve(signature_defaults(SPLICEVI.train), overrides, "SPLICEVI.train")


def finetuned_encoders(arguments) -> None:
    """Train the base model's encoders (decoders frozen) on the EasySci training-nuclei metacells and save it."""
    import mudata as mu
    import torch
    from splicevi import SPLICEVI
    spec = setting("training.transfer_finetuned_encoders")
    out_dir = model_directory(arguments.run_id, "transfer_finetuned_encoders")

    # The inputs, the training arguments and the record of the run
    base = spec["base_model"]
    base_dir = arguments.base_model or model_directory(arguments.run_id, base["group"], base["replicate"])
    query_path = arguments.query or data_file(arguments.run_id, spec["query"])
    train = encoder_training_arguments(spec, arguments.max_epochs)
    write_training_record(out_dir, vars(arguments), base_model=base_dir, query=query_path, train_settings=train,
                          seed=spec["seed"], splicevi_source=function_location(SPLICEVI))

    # Seed, read the metacells and load the base model on them
    seed_everything(spec["seed"])
    mdata = mu.read_h5mu(query_path)
    if "donor_id" in mdata.obs.columns:
        mdata.obs["mouse.id"] = mdata.obs["donor_id"]
    model = SPLICEVI.load(base_dir, adata=mdata)
    log(TAG, f"{mdata.n_obs} EasySci metacells; base model {base_dir}")

    # Depth statistics of the metacells, and the parameters that train
    notes = {}
    if spec["refit_depth_stats"]:
        refit_depth_statistics(model, notes)
    notes.update(freeze_decoders(model, spec["train_noise"], spec["train_gene_offset"]))
    frozen_before = {name: p.detach().clone().cpu() for name, p in model.module.named_parameters()
                     if not p.requires_grad}

    # Train, then check that no frozen parameter changed
    model.train(**train)
    changed = [name for name, p in model.module.named_parameters()
               if name in frozen_before and not torch.equal(p.detach().cpu(), frozen_before[name])]
    assert not changed, f"frozen parameters changed: {changed}"
    notes.update(frozen_params_checked=len(frozen_before), frozen_params_changed=changed)

    # Save the model, the history and the record the ledger reads
    model.save(os.path.join(out_dir, "model"), overwrite=True)
    result = dict(settings=dict(spec, base_model_dir=base_dir, query_file=query_path, train=train), notes=notes,
                  train=epochs_summary(model, out_dir))
    with open(os.path.join(out_dir, "result.json"), "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    log(TAG, f"saved {out_dir}: {result['train']}")


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["finetuned_decoders", "finetuned_encoders"])
    parser.add_argument("--run_id", required=True, help="run whose output folder holds the data and gets the model")
    parser.add_argument("--base_model", default=None, help="base model folder instead of the run's AB replicate 1")
    parser.add_argument("--query", default=None,
                        help="EasySci input instead of the default (finetuned_decoders: the splicing model-ready "
                             "AnnData, finetuned_encoders: the training-nuclei MuData)")
    parser.add_argument("--query_expression", default=None,
                        help="finetuned_decoders: the expression model-ready AnnData instead of the default")
    parser.add_argument("--reference", default=None, help="AB replay MuData instead of the run's (finetuned_decoders)")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="train for this many epochs instead of the settings' number (for checks)")
    return parser.parse_args()


def main():
    """Fit the transfer model named by --model."""
    arguments = parse_arguments()
    if arguments.model == "finetuned_decoders":
        finetuned_decoders(arguments)
    else:
        finetuned_encoders(arguments)


if __name__ == "__main__":
    main()

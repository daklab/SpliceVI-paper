"""Shared helper functions for the training scripts: where each training file and model is inside a run, the settings
of a model resolved over the defaults of the function they are passed to, seeding, and the run record of a training
job.

The training files are outputs of the data step (data/README.md), found by their name in config/settings.yaml
(`training.splicevi.<group>.data`, `training.transfer_*`) inside the run's output folder.
"""
import inspect
import os

from common.config import load_config, run_directory
from common.run_records import write_run_record

# The training files inside a run's output folder, by the names config/settings.yaml uses (data/README.md)
SPLIT_NAME = "model_ready_combined_ge_splicing_aligned_filtered_minCells75_minJuncs500_2026-06-17"
DATA_FILES = {
    "tms_train": f"data/tms/train_70_30_TMS_ONLY_{SPLIT_NAME}.h5mu",
    "allen_train": f"data/allen/train_70_30_AB_ONLY_{SPLIT_NAME}.h5mu",
    "tms_train_without_population": "data/held_out/{population}.h5mu",   # one file per held-out population key
    "downsampled_allen_thinned": "data/downsampled_allen/mdata/thinned.h5mu",
    "downsampled_allen_full": "data/downsampled_allen/mdata/full.h5mu",
    "joint_allen_easysci": "data/joint_allen_easysci/joint_allen_easysci.h5mu",
    "easysci_only": "data/joint_allen_easysci/easysci_only.h5mu",
    "allen_replay_subset": "data/replay/allen_train_20k.h5mu",
    "easysci_training_nuclei": "data/easysci/easysci_v2_mdata_in80_1000_2026-10-24.h5mu",
}

# The EasySci model-ready AnnData of the training nuclei of each metacell, inside paths.data.easysci (read only)
EASYSCI_MODEL_READY_SPLICING = "model_ready/easysci_v2_splice_model_ready_in80_1000_2026-10-24.h5ad"


def data_file(run_id: str, name: str, population: str | None = None) -> str:
    """The path of a training file of the run, by its name in the settings. population is the held-out population's
    key (evaluation.held_out_populations.populations) for the files without one population."""
    relative = DATA_FILES[name].format(population=population)
    return run_directory(load_config(), run_id, relative)


def model_directory(run_id: str, group: str, replicate: int | None = None, variant: str | None = None) -> str:
    """Where a model is written: <run>/train/<group>[/<variant>][/rep<replicate>]."""
    parts = [group] + ([str(variant)] if variant is not None else [])
    parts += [f"rep{replicate}"] if replicate is not None else []
    return run_directory(load_config(), run_id, "train", *parts)


def signature_defaults(function, skip=()) -> dict:
    """The keyword arguments of a function that have a default, with their defaults (self and skip left out)."""
    return {name: parameter.default
            for name, parameter in inspect.signature(function).parameters.items()
            if name != "self" and name not in skip and parameter.default is not inspect.Parameter.empty}


def resolve(defaults: dict, overrides: dict, what: str) -> dict:
    """Every argument of a function: its defaults with the settings' values put in. A setting that is not an argument
    of the function stops the script, so a misspelled or removed option cannot be silently ignored."""
    unknown = sorted(set(overrides) - set(defaults))
    assert not unknown, f"{what}: settings that are not arguments of the installed version: {unknown}"
    return {**defaults, **overrides}


def seed_everything(seed: int) -> None:
    """Seed torch, numpy, Python's random and Lightning through scvi-tools, as the paper's training scripts did."""
    import scvi
    scvi.settings.seed = int(seed)


def write_training_record(out_dir: str, arguments: dict, **settings) -> str:
    """Write <out_dir>/run_info.json: the script's arguments, the resolved settings and seed of the model, where it
    ran, the code commits and the package versions (common.run_records)."""
    return write_run_record(out_dir, arguments, **settings)


def splicing_layers_present(mdata, setup: dict) -> None:
    """Stop when a layer the SpliceVI registration names is missing from the splicing modality."""
    for key in ("junc_ratio_layer", "atse_counts_layer", "junc_counts_layer", "psi_mask_layer"):
        assert setup[key] in mdata["splicing"].layers, f"layer {setup[key]} missing from the splicing modality"


def function_location(function) -> str:
    """The file a function is defined in, for the run record (which SpliceVI or scvi-tools code was used)."""
    return os.path.abspath(inspect.getsourcefile(function))

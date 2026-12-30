#!/usr/bin/env python3
"""Train one SpliceVI model of a model group of config/settings.yaml (`training.splicevi`) from scratch.

The model's settings are the SpliceVI defaults with the settings of its atlas (`training.atlas_settings`) and of its
group put in, and every one of them is passed to SPLICEVI and SPLICEVI.train explicitly. Replicate i is seeded with
`training.seed_base` + i. The training file is the group's data step output (`data`, train/training.py) inside the
run's output folder.

A retrained model is close to the original one but not identical, even with the same seed, because GPU training is
not repeatable to the last digit and the original models were trained with a SpliceVI version that drew extra random
numbers at each step. Most results stay within the variation between the original replicates. train/README.md
(section "Note on redoing evaluations after retraining models") says which differ by more.

Inputs: the run's training file (or --train_mdata). Outputs, in <run>/train/<group>[/<variant>]/rep<i>/: the trained
model (model.pt, loaded with SPLICEVI.load) and run_info.json (resolved settings, seed, code commits, versions). The
per-epoch training and validation losses are stored with the model (model.pt, history_).

Usage:
    python train/train_splicevi_group.py --group tms --replicate 1 --run_id <run>
    python train/train_splicevi_group.py --group tms_without_held_out_population --variant spleenB --replicate 2 \
        --run_id <run>
    python train/train_splicevi_group.py --group tms_psi_prior --variant 0.05 --replicate 1 --run_id <run>
    (--variant: the held-out population's key in evaluation.held_out_populations.populations, or the value of the
    setting a group has one model per value of)
"""
import argparse

from common.config import setting
from common.messages import log
from train.training import (data_file, function_location, model_directory, resolve, seed_everything,
                            signature_defaults, splicing_layers_present, write_training_record)

TAG = "TRAIN SPLICEVI"

# Arguments of SPLICEVI that are not model settings: the data, its sizes (taken from the data), and the decoder
# covariate inputs that only SPLICEVI.finetune_decoders adds
NOT_SETTINGS = ("adata", "n_genes", "n_junctions", "n_decoder_covariates")


def variant_of(spec: dict, variant: str | None) -> tuple:
    """The model's variant within its group: (folder name, held-out population key or None, init setting or {})."""
    if "one_model_per_population" in spec:
        populations = setting("evaluation.held_out_populations.populations")
        assert variant in populations, f"--variant must be one of {sorted(populations)}"
        assert populations[variant]["population"] in spec["one_model_per_population"], variant
        return variant, variant, {}

    if "one_model_per_init_value" in spec:
        (key, values), = spec["one_model_per_init_value"].items()
        matching = [value for value in values if variant is not None and float(variant) == float(value)]
        assert matching, f"--variant must be one of {values} ({key})"
        return str(matching[0]), None, {key: matching[0]}

    assert variant is None, "this group has one model per replicate only: no --variant"
    return None, None, {}


def model_settings(group: str, replicate: int, variant: str | None) -> dict:
    """The group's settings for one model, before they are resolved over the SpliceVI defaults: registration, model
    and training settings, seed, training data name, variant folder and held-out population key."""
    training = setting("training")
    spec = training["splicevi"][group]
    atlas = training["atlas_settings"][spec["atlas"]]
    assert replicate in spec["replicates"], f"replicates of {group}: {spec['replicates']}"
    folder, population, variant_init = variant_of(spec, variant)

    # The atlas's settings, then the group's, then the variant's
    return dict(
        setup={**setting("evaluation.splicevi_setup"), **atlas.get("setup", {}), **spec.get("setup", {})},
        init={**atlas.get("init", {}), **spec.get("init", {}), **variant_init},
        train={**atlas.get("train", {}), **spec.get("train", {})},
        seed=training["seed_base"] + replicate,
        data=spec["data"],
        folder=folder,
        population=population,
    )


def read_training_mudata(path: str):
    """The training MuData, read as the original training script read it: expression X left on disk (the layers are
    loaded), and the donor column named mouse.id in the cell tables."""
    import mudata as mu
    mdata = mu.read_h5mu(path, backed="r")
    for table in (mdata.obs, mdata["rna"].obs, mdata["splicing"].obs):
        table.rename(columns={"donor_id": "mouse.id"}, inplace=True)
    return mdata


def build_model(mdata, settings: dict):
    """Register the data, seed, and build the model with every setting passed explicitly (the order of the original
    training script: the seed is set after registration and before the model is built)."""
    from splicevi import SPLICEVI
    splicing_layers_present(mdata, settings["setup"])
    SPLICEVI.setup_mudata(mdata, **settings["setup"])

    # The numbers of genes and junctions, from the modality labels of the features
    n_genes = int((mdata["rna"].var["modality"] == "Gene_Expression").sum())
    n_junctions = int((mdata["splicing"].var["modality"] == "Splicing").sum())
    log(TAG, f"{mdata.n_obs} cells, {n_genes} genes, {n_junctions} junctions; seed {settings['seed']}")

    seed_everything(settings["seed"])
    return SPLICEVI(mdata, n_genes=n_genes, n_junctions=n_junctions, **settings["init"])


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, choices=sorted(setting("training.splicevi")),
                        help="model group (training.splicevi)")
    parser.add_argument("--replicate", type=int, required=True, help="replicate number; seed = seed_base + replicate")
    parser.add_argument("--variant", default=None,
                        help="held-out population key, or the setting's value, for groups with one model per value")
    parser.add_argument("--run_id", required=True, help="run whose output folder holds the data and gets the model")
    parser.add_argument("--train_mdata", default=None, help="training MuData to use instead of the run's data file")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="train for this many epochs instead of the settings' number (for checks)")
    parser.add_argument("--no_training", action="store_true",
                        help="build the model and save it untrained, to inspect its settings")
    return parser.parse_args()


def main():
    """Resolve the model's settings, build it on its training data, train it and save it."""
    from splicevi import SPLICEVI
    arguments = parse_arguments()
    settings = model_settings(arguments.group, arguments.replicate, arguments.variant)

    # Every model and training argument: the SpliceVI defaults with the settings put in
    settings["init"] = resolve(signature_defaults(SPLICEVI.__init__, skip=NOT_SETTINGS), settings["init"],
                               "SPLICEVI")
    settings["train"] = resolve(signature_defaults(SPLICEVI.train), settings["train"], "SPLICEVI.train")
    if arguments.max_epochs is not None:
        settings["train"]["max_epochs"] = arguments.max_epochs

    # Where the data is and where the model goes, and the record of the run
    path = arguments.train_mdata or data_file(arguments.run_id, settings["data"], settings["population"])
    out_dir = model_directory(arguments.run_id, arguments.group, arguments.replicate, settings["folder"])
    write_training_record(out_dir, vars(arguments), training_file=path, model_settings=settings,
                          splicevi_source=function_location(SPLICEVI))
    label = " ".join(str(part) for part in (arguments.group, settings["folder"]) if part is not None)
    log(TAG, f"{label} replicate {arguments.replicate}: {path} -> {out_dir}")

    # Build, train and save
    model = build_model(read_training_mudata(path), settings)
    if not arguments.no_training:
        model.train(**settings["train"])
    model.save(out_dir, overwrite=True)
    log(TAG, f"saved {out_dir}" + (" (untrained)" if arguments.no_training else ""))


if __name__ == "__main__":
    main()

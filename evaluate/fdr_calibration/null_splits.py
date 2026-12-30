#!/usr/bin/env python3
"""The null test of the FDR calibration at single-nucleus depth: within one cell type, the metacells are split at random
into two groups, and SpliceVI's DS between the groups (the original settings) has no true difference, so every DS
junction is a false one.

Two models, as the original DS runs (no training):
    ab        the model trained on the downsampled AB data, on the downsampled data
    easysci   the transfer model with fine-tuned decoders, on the EasySci training metacells
Two kinds of split:
    donor_balanced   each donor's metacells shuffled and dealt alternately to the two groups (random starting side)
    mouse            a random half of the donors (rounded down) against the rest
The DS settings are those of the original runs (evaluate/splicevi_de_ds/): DM posterior samples, delta 0.1, depth inputs
fixed to the file's mean, scvi's seed (seed) reset before every DS test. One generator (split_seed) draws the splits,
restarted for every cell type.

Steps:
    splits      the splits of one model and split kind -> <model>_splits.tsv (donor_balanced) or
                <model>_mouse_splits.tsv:
                per split, the DS junctions at each expected FDR level and read-support minimum, the largest proba_ds.
                With --check, one real pair of the original run recomputed against its DS table -> <model>_check.tsv
    summarize   per model, split kind and cell type (and all cell types): splits with DS junctions at FDR 0.05 (read
                support >= 0 and >= 3), their one-sided 95% upper bound, the DS junctions per split -> summary.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/fdr_calibration/null_splits.py splits --model ab --model_dir <model> --mdata <data .h5mu> \\
        --cell_types Excitatory_neurons Inhibitory_neurons ... --split_kind donor_balanced --out_dir <dir> \\
        [--check --reference_run <original DS run folder>]
    python evaluate/fdr_calibration/null_splits.py summarize --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr

TAG = "FDR NULL SPLITS"
SETTINGS = setting("evaluation.fdr_calibration.null_splits")
FILE_NAMES = {"donor_balanced": "{model}_splits.tsv", "mouse": "{model}_mouse_splits.tsv"}


# ----------------------------------------------------------------------------------------------------------------------
# The splits
# ----------------------------------------------------------------------------------------------------------------------
def load(model_dir: str, mdata_path: str):
    """The data with its cell types, and the model (DS fixes its depth inputs at the file's mean, fix_depth_inputs of
    the settings, as the original DS runs, evaluate/splicevi_de_ds/run_cell_type_pairs.py)."""
    import mudata as mu
    import torch
    from splicevi import SPLICEVI
    from common.celltypes import set_easysci_cell_types
    mdata = mu.read_h5mu(mdata_path)
    set_easysci_cell_types(mdata)

    model = SPLICEVI.load(model_dir, adata=mdata)
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")
    model.module.eval()
    return mdata, model


def differential_splicing(model, mdata, first, second, settings):
    """DS between two groups of cells, the seed reset before the test."""
    import scvi
    scvi.settings.seed = settings["seed"]
    return model.differential_splicing(adata=mdata, idx1=first, idx2=second, silent=True, **settings["ds"])


def check_real_pair(model, mdata, pair_types, reference_run: str, cell_types, settings) -> pd.DataFrame:
    """One real pair of the original run recomputed: the largest |proba_ds| difference against its DS table."""
    # The pair's folder name in the original run (either order)
    pair = "__vs__".join(pair_types)
    if not os.path.exists(os.path.join(reference_run, pair)):
        pair = "__vs__".join(pair_types[::-1])

    # DS between the two whole cell types, as in the original run
    type_a, type_b = pair.split("__vs__")
    table = differential_splicing(model, mdata, np.flatnonzero(cell_types == type_a),
                                  np.flatnonzero(cell_types == type_b), settings)

    # The probabilities against the original table, junction by junction
    reference = pd.read_csv(os.path.join(reference_run, pair, "DS.csv.gz"), index_col=0)
    matched = table.set_index("junction_id").loc[reference.junction_id.values]
    difference = np.abs(matched.proba_ds.values - reference.proba_ds.values)

    # Column names as in the original tables (recomputed and reported DS junction counts)
    check = dict(pair=pair,
                 junctions=len(reference),
                 max_abs_diff_proba=float(difference.max()),
                 share_identical=float((difference == 0).mean()),
                 calls_mine=int(np.asarray(significant_at_fdr(matched.proba_ds, 0.05)).sum()),
                 calls_hers=int(np.asarray(significant_at_fdr(reference.proba_ds, 0.05)).sum()))
    log(TAG, f"check {check}")
    return pd.DataFrame([check])


def split_groups(cells, donors, kind: str, rng):
    """The two groups of one split of cells (sorted indices)."""
    first, second = [], []

    # A random half of the donors against the rest
    if kind == "mouse":
        shuffled = rng.permutation(sorted(set(donors[cells])))
        first_half = set(shuffled[:len(shuffled) // 2])
        first = [cell for cell in cells if donors[cell] in first_half]
        second = [cell for cell in cells if donors[cell] not in first_half]

    # Each donor's cells dealt alternately to the two groups, from a random start
    else:
        for donor in sorted(set(donors[cells])):
            shuffled = rng.permutation(cells[donors[cells] == donor])
            start = rng.integers(2)
            for position, cell in enumerate(shuffled):
                (first if (position + start) % 2 == 0 else second).append(cell)
    return np.array(sorted(first)), np.array(sorted(second))


def null_rows(model, mdata, model_name: str, kind: str, chosen_types, n_splits: int, settings, out_path: str) -> list:
    """Every split of every chosen cell type: the DS junctions at each level and read-support minimum. The table is
    rewritten after every split."""
    cell_types = mdata.obs["broad_cell_type"].astype(str).values
    donors = mdata.obs["animal"].astype(str).values
    rows = []
    for cell_type in chosen_types:
        cells = np.flatnonzero(cell_types == cell_type)
        rng = np.random.default_rng(settings["split_seed"])   # the same split stream for every cell type
        for split in range(n_splits):
            # DS between the two random groups of the split
            first, second = split_groups(cells, donors, kind, rng)
            table = differential_splicing(model, mdata, first, second, settings)
            support = np.minimum(table.n_obs_group1, table.n_obs_group2).values

            # The split's groups and the largest probabilities (original column names: units = metacells)
            row = dict(model=model_name,
                       split_kind=kind,
                       cell_type=cell_type,
                       split=split,
                       units=len(cells),
                       n1=len(first),
                       n2=len(second),
                       donors=len(set(donors[cells])),
                       junctions=len(table),
                       max_p=float(table.proba_ds.max()),
                       n_p_ge_0_9=int((table.proba_ds >= 0.9).sum()))

            # The DS junctions (all false) at each level and read-support minimum
            for level in settings["levels"]:
                significant = np.asarray(significant_at_fdr(table.proba_ds, level))
                for minimum in settings["support"]:
                    row[f"calls_fdr{level}_sup{minimum}"] = int((significant & (support >= minimum)).sum())
            rows.append(row)
            log(TAG, f"{cell_type} split {split}: largest proba_ds {row['max_p']:.3f}")

            # Rewritten after every split, so a stopped job keeps its finished splits
            pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# The summary
# ----------------------------------------------------------------------------------------------------------------------
def upper_bound(successes: int, trials: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound of a binomial proportion."""
    return float(beta.ppf(0.95, successes + 1, trials - successes)) if successes < trials else 1.0


def summary(out_dir: str, settings) -> pd.DataFrame:
    """Per model, split kind and cell type, then over all cell types of a model and split kind."""
    # Every split of both models and split kinds
    parts = []
    for model in settings["models"]:
        for kind, file_name in FILE_NAMES.items():
            table = pd.read_csv(os.path.join(out_dir, file_name.format(model=model)), sep="\t")
            table["split_kind"] = kind
            parts.append(table)
    splits = pd.concat(parts, ignore_index=True)

    # Per cell type, then all cell types together
    groups = list(splits.groupby(["model", "split_kind", "cell_type"], sort=False)) + \
        [((model, kind, "all cell types"), group) for (model, kind), group in
         splits.groupby(["model", "split_kind"], sort=False)]
    rows = []
    for (model, kind, cell_type), group in groups:
        row = dict(model=model,
                   split_kind=kind,
                   cell_type=cell_type,
                   splits=len(group),
                   units_median=float(group.units.median()),
                   max_p=float(group.max_p.max()),
                   splits_p_ge_0_9=int((group.n_p_ge_0_9 > 0).sum()))

        # Splits with any DS junction at FDR 0.05, and the upper bound on their share
        for minimum in settings["summary_support"]:
            found = group[f"calls_fdr0.05_sup{minimum}"]
            with_calls = int((found > 0).sum())
            row.update({f"splits_with_calls_sup{minimum}": with_calls,
                        f"calls_mean_sup{minimum}": float(found.mean()),
                        f"calls_max_sup{minimum}": int(found.max()),
                        f"ub95_share_splits_with_calls_sup{minimum}": upper_bound(with_calls, len(group))})
        rows.append(row)
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["splits", "summarize"])
    parser.add_argument("--model", choices=list(SETTINGS["models"]), help="splits: which model")
    parser.add_argument("--model_dir", help="splits: the saved model")
    parser.add_argument("--mdata", help="splits: the data the original DS ran on")
    parser.add_argument("--cell_types", nargs="+", help="splits: the cell types to split")
    parser.add_argument("--split_kind", choices=list(FILE_NAMES), default="donor_balanced")
    parser.add_argument("--splits", type=int, default=SETTINGS["n_splits"])
    parser.add_argument("--check", action="store_true", help="splits: recompute one real pair of the original run")
    parser.add_argument("--reference_run", help="--check: the original DS run folder")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    if arguments.step == "splits":
        needed = ("model", "model_dir", "mdata", "cell_types")
        missing = [f"--{name}" for name in needed if not getattr(arguments, name)]
        if arguments.check and not arguments.reference_run:
            missing.append("--reference_run")
        if missing:
            parser.error(f"splits needs {' '.join(missing)}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)

    # summarize: the summary of every split table
    if arguments.step == "summarize":
        write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_summarize.json", settings=SETTINGS)
        summary(arguments.out_dir, SETTINGS).to_csv(os.path.join(arguments.out_dir, "summary.tsv"), sep="\t",
                                                    index=False)
        return

    # splits: seed, record, then load the data and the model
    import scvi
    scvi.settings.seed = SETTINGS["seed"]
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_{arguments.model}_{arguments.split_kind}.json", settings=SETTINGS)
    mdata, model = load(arguments.model_dir, arguments.mdata)

    # Optionally, one real pair of the original run first
    if arguments.check:
        check_real_pair(model, mdata, SETTINGS["models"][arguments.model]["check_pair"], arguments.reference_run,
                        mdata.obs["broad_cell_type"].astype(str).values, SETTINGS).to_csv(
            os.path.join(arguments.out_dir, f"{arguments.model}_check.tsv"), sep="\t", index=False)

    # The null splits
    out_path = os.path.join(arguments.out_dir, FILE_NAMES[arguments.split_kind].format(model=arguments.model))
    null_rows(model, mdata, arguments.model, arguments.split_kind, arguments.cell_types, arguments.splits, SETTINGS,
              out_path)


if __name__ == "__main__":
    main()

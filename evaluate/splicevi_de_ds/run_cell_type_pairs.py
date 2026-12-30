#!/usr/bin/env python3
"""SpliceVI differential splicing (DS) and expression (DE) between every pair of the given cell types.

For each pair (A, B), the cells (or metacells) of A are group 1 and those of B group 2, so effects are A - B for
splicing and log2(A / B) for expression. Every argument of SpliceVI's differential_splicing and differential_expression
is passed explicitly, from the command line or config/settings.yaml (evaluation.splicevi_de_ds), so a run does not
depend on the package defaults. Each cell's depth inputs to the decoders are set to their mean over the file
(fix_depth_inputs), so the cell types are compared at one common depth. The random seed is set at start-up and again
before every pair, so a pair's posterior draws do not depend on the order the pairs run in. Results depend slightly on
the CPU type, and the original tables are reproduced exactly on the CPU type each original run used
(evaluate/README.md).

EasySci cell types are made from the Main_cluster_name annotation (common.celltypes), other files use their own
obs "broad_cell_type".

Outputs: <out_dir>/<A>__vs__<B>/DS.csv.gz and DE.csv.gz (the full SpliceVI tables) and <out_dir>/run_info.json.
The significance flags of the tables (is_ds_fdr, is_de_fdr_<FDR>) are at the expected FDR level,
differential_testing.fdr in config/settings.yaml (0.05), unless --fdr gives another level. The FDR only sets these flag
columns: every other column is the same at any level.

Usage:
    python evaluate/splicevi_de_ds/run_cell_type_pairs.py --model_dir <model> --mdata <data.h5mu> --out_dir <dir> \\
        --cell_types A B C ... --norm_expression_function decoder --norm_splicing_function dm_posterior_mean
"""
import argparse
import itertools
import os

import mudata as mu
import numpy as np
import scvi
import torch
from splicevi import SPLICEVI

from common.celltypes import set_easysci_cell_types
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "SPLICEVI DE DS"
FIX_DEPTH_INPUTS = setting("evaluation.splicevi_de_ds.fix_depth_inputs")   # depth inputs at their mean over the file

# Columns of SpliceVI's tables written per pair (is_de_fdr is named is_de_fdr_<fdr> in SpliceVI's DE table)
DS_COLUMNS = ["junction_id", "gene_name", "proba_ds", "is_ds_fdr", "effect_size", "emp_effect", "est_prob1",
              "est_prob2", "n_obs_group1", "n_obs_group2"]
DE_COLUMNS = ["gene_name", "proba_de", "is_de_fdr", "lfc_mean", "raw_normalized_mean1", "raw_normalized_mean2",
              "non_zeros_proportion1", "non_zeros_proportion2"]


# ----------------------------------------------------------------------------------------------------------------------
# One pair
# ----------------------------------------------------------------------------------------------------------------------

def run_pair(model, mdata, cells_a, cells_b, pair_dir: str, arguments, gene_name_of: dict) -> list:
    """DS and DE between two groups of cells, written to pair_dir. Returns the numbers of significant junctions and
    genes at --fdr, for the log."""
    # The arguments DS and DE share
    common = dict(adata=mdata,
                  idx1=cells_a,
                  idx2=cells_b,
                  mode=arguments.mode,
                  fdr_target=arguments.fdr,
                  batch_size=arguments.batch_size,
                  all_stats=arguments.all_stats,
                  batch_correction=arguments.batch_correction,
                  fix_depth_inputs=FIX_DEPTH_INPUTS,
                  silent=True)
    counts = []

    # DS, with the table's columns kept
    if not arguments.skip_ds:
        ds = model.differential_splicing(**common, delta=arguments.delta_psi,
                                         norm_splicing_function=arguments.norm_splicing_function)
        ds[[c for c in DS_COLUMNS if c in ds.columns]].to_csv(os.path.join(pair_dir, "DS.csv.gz"))
        counts.append(f"DS {int(ds.is_ds_fdr.sum())}")

    # DE, with gene names and the FDR flag of the chosen level
    if not arguments.skip_de:
        de = model.differential_expression(**common, delta=arguments.delta_log2_fold_change,
                                           norm_expression_function=arguments.norm_expression_function)
        de.insert(0, "gene_name", [gene_name_of[str(gene)] for gene in de.index])
        flag = next(c for c in de.columns if c.startswith("is_de_fdr"))
        columns = [flag if c == "is_de_fdr" else c for c in DE_COLUMNS]
        de[[c for c in columns if c in de.columns]].to_csv(os.path.join(pair_dir, "DE.csv.gz"))
        counts.append(f"DE {int(de[flag].sum())}")
    return counts


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments. Defaults are in config/settings.yaml (evaluation.splicevi_de_ds, and
    differential_testing.fdr for the FDR of the flags)."""
    defaults = setting("evaluation.splicevi_de_ds")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Model, data, output and the cell types compared
    parser.add_argument("--model_dir", required=True, help="trained SpliceVI model folder")
    parser.add_argument("--mdata", required=True, help="MuData the model is applied to (.h5mu)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cell_types", nargs="+", required=True, help="every pair of these is compared, in this order")

    # What DE and DS compare (always given explicitly), and which of the two to run
    parser.add_argument("--norm_expression_function", help="required unless --skip_de",
                        choices=["decoder", "zinb_expected", "zinb_posterior_mean", "zinb_posterior_sample"])
    parser.add_argument("--norm_splicing_function", help="required unless --skip_ds",
                        choices=["decoder", "dm_posterior_mean", "dm_posterior_sample"])
    parser.add_argument("--skip_ds", action="store_true", help="expression only")
    parser.add_argument("--skip_de", action="store_true", help="splicing only")

    # The DE and DS settings
    parser.add_argument("--delta_psi", type=float, default=defaults["delta_psi"])
    parser.add_argument("--delta_log2_fold_change", type=float, default=defaults["delta_log2_fold_change"])
    parser.add_argument("--fdr", type=float, default=setting("differential_testing.fdr"),
                        help="expected FDR of the flags written in the tables (default: differential_testing.fdr)")
    parser.add_argument("--mode", default=defaults["mode"])
    parser.add_argument("--batch_size", type=int, default=defaults["batch_size"])
    parser.add_argument("--all_stats", type=lambda text: text.lower() == "true", default=defaults["all_stats"])
    parser.add_argument("--batch_correction", type=lambda text: text.lower() == "true",
                        default=defaults["batch_correction"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])

    # Extra metadata for the data file
    parser.add_argument("--set_obs", nargs="*", default=[],
                        help="KEY=VALUE written to obs of every modality before loading, e.g. technology=snRNA_EasySci")
    arguments = parser.parse_args()

    # The comparison of each test that runs must be given
    if not arguments.skip_de and arguments.norm_expression_function is None:
        parser.error("--norm_expression_function is required unless --skip_de")
    if not arguments.skip_ds and arguments.norm_splicing_function is None:
        parser.error("--norm_splicing_function is required unless --skip_ds")
    return arguments


def load_data_and_model(arguments):
    """The MuData with its cell types and any --set_obs values, and the model loaded on it, in evaluation mode."""
    mdata = mu.read_h5mu(arguments.mdata)
    set_easysci_cell_types(mdata)
    for key_value in arguments.set_obs:   # the joint model is applied as EasySci
        key, value = key_value.split("=", 1)
        mdata.obs[key] = value
        for modality in mdata.mod:
            mdata[modality].obs[key] = value

    model = SPLICEVI.load(arguments.model_dir, adata=mdata)
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")
    model.module.eval()
    return mdata, model


def main():
    """Run DS and DE for every pair of the cell types."""
    arguments = parse_arguments()

    # Seed first, then record how the job runs
    scvi.settings.seed = arguments.seed
    record = write_run_record(arguments.out_dir, vars(arguments), torch_threads=torch.get_num_threads())
    log(TAG, f"run record -> {record} (seed {arguments.seed})")

    # Data and model
    mdata, model = load_data_and_model(arguments)

    # Cell types and gene names
    cell_type_of = mdata.obs["broad_cell_type"].astype(str).values
    gene_name_of = dict(zip(mdata["rna"].var_names.astype(str), mdata["rna"].var["gene_name"].astype(str)))

    # Every pair of the cell types
    for type_a, type_b in itertools.combinations(arguments.cell_types, 2):
        cells_a, cells_b = np.flatnonzero(cell_type_of == type_a), np.flatnonzero(cell_type_of == type_b)
        pair_dir = os.path.join(arguments.out_dir, f"{type_a}__vs__{type_b}")
        os.makedirs(pair_dir, exist_ok=True)

        # The same seed for every pair
        scvi.settings.seed = arguments.seed
        counts = run_pair(model, mdata, cells_a, cells_b, pair_dir, arguments, gene_name_of)
        log(TAG, f"{type_a} ({len(cells_a)}) vs {type_b} ({len(cells_b)}): " + ", ".join(counts))



if __name__ == "__main__":
    main()

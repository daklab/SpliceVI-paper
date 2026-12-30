#!/usr/bin/env python3
"""Compares the two transfer models by cell-type pair group (S_easysci_validation h): frozen decoders with fine-tuned
encoders against fine-tuned decoders with frozen encoders, both starting from the AB model.

For each model and DS option, the validation tables on the unseen nuclei (validate_ds_junctions.py) give, per pair at
FDR 0.05, the sign agreement of the DS junctions LeafCutter could not test and of all DS junctions that enter
validation. A pair's value counts when at least --min_entered junctions enter validation. Pairs are grouped by size
and presence in the AB atlas, as in Figure 4 (figure4_tables.py).

Outputs in --out_dir: <out_name>_per_pair.tsv (one row per pair, model and DS option) and <out_name>.tsv (median over
the pairs of each group and model, and over all pairs).

Usage:
    python evaluate/easysci/transfer_by_pair_group.py --validation_dir <validation>/ds --mdata <training nuclei .h5mu> \
        --out_dir <dir>
    (the validation runs are in config/settings.yaml, evaluation.easysci_transfer.by_pair_group, the FDR level in
    differential_testing.fdr and the size cutoff in evaluation.easysci_figure4.small_metacells)
"""
import argparse
import os

import pandas as pd

from common.celltypes import size_and_allen_pair_group
from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.easysci.figure4_tables import cell_type_groups, read_obs
from evaluate.easysci.validation_tables import entered_share

TAG = "TRANSFER BY PAIR GROUP"
DEFAULTS = setting("evaluation.easysci_transfer.by_pair_group")
GROUP_ORDER = ["both large", "one small, in Allen", "both small, in Allen", "one small, not in Allen",
               "both small, not in Allen", "both small, one in, one not", "all pairs"]


def per_pair(validation_dir: str, groups: pd.DataFrame, arguments, with_confirmed: bool = False) -> pd.DataFrame:
    """One row per pair, model and DS option: the pair group and the two sign agreements, and with with_confirmed
    the share of untestable DS junctions confirmed (untestable_confirmed, same minimum)."""
    small = set(groups.cell_type[groups["size"] == "small"])
    in_allen = set(groups.cell_type[groups.in_allen])

    tables = []
    for model, runs in DEFAULTS["validation_runs"].items():
        for option, run in runs.items():
            # The validation run's rows at the FDR level used, with each pair's group
            table = pd.read_csv(os.path.join(validation_dir, run, "ds_validation.tsv"), sep="\t")
            table = table[table.threshold == f"FDR {arguments.fdr:g}"].copy()
            types = table.pair.str.split("__vs__", expand=True)
            table["group"] = [size_and_allen_pair_group(a, b, small, in_allen) for a, b in zip(types[0], types[1])]
            table["model"], table["option"] = model, option

            # The sign agreements, kept only for pairs with enough junctions entering validation
            entered = entered_share(table, "sign_agree")
            table["untestable_sign"] = table.untestable_sign_agree.where(
                table.untestable_n_checkable >= arguments.min_entered)
            table["checkable_sign"] = entered.share.where(entered.entered >= arguments.min_entered)
            columns = ["pair", "group", "model", "option", "n_called", "untestable_n_checkable", "untestable_sign",
                       "checkable_sign"]

            # Optionally the share of untestable DS junctions confirmed
            if with_confirmed:
                table["untestable_confirmed"] = table.untestable_confirmed.where(
                    table.untestable_n_checkable >= arguments.min_entered)
                columns.append("untestable_confirmed")
            tables.append(table[columns])
    return pd.concat(tables, ignore_index=True)


def by_group(pairs: pd.DataFrame) -> pd.DataFrame:
    """Median over the pairs of each group and model, and over all pairs, one column per readout and DS option."""
    # One column per readout and DS option
    wide = pairs.pivot_table(index=["pair", "group", "model"], columns="option",
                             values=["untestable_sign", "checkable_sign"])
    wide.columns = [f"DS {'untestable' if value == 'untestable_sign' else 'entering validation'} sign ({option})"
                    for value, option in wide.columns]
    wide = wide.reset_index()
    readouts = [column for column in wide.columns if column.startswith("DS ")]

    # Medians per group and model, and over all pairs
    groups = wide.groupby(["group", "model"])[readouts].median().reset_index()
    groups["n_pairs"] = wide.groupby(["group", "model"]).size().values
    all_pairs = wide.groupby("model")[readouts].median().reset_index().assign(
        group="all pairs", n_pairs=wide.groupby("model").size().values)
    table = pd.concat([groups, all_pairs], ignore_index=True)
    table["group"] = pd.Categorical(table.group, GROUP_ORDER, ordered=True)
    return table.sort_values(["group", "model"])[["group", "model", "n_pairs"] + readouts]


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation_dir", required=True,
                        help="the DS validation runs (evaluate/easysci/validation/ds), named as in the settings")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (metacells per cell type)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--out_name", default=DEFAULTS["out_name"], help="file stem of the outputs")
    parser.add_argument("--fdr", type=float, default=setting("differential_testing.fdr"),
                        help="FDR level of the validation tables' rows")
    parser.add_argument("--min_entered", type=int, default=DEFAULTS["min_entered"])
    parser.add_argument("--small_metacells", type=int, default=setting("evaluation.easysci_figure4.small_metacells"))
    parser.add_argument("--cell_type_mapping",
                        default=load_config()["paths"]["data"]["easysci_allen_cell_type_mapping"])
    arguments = parser.parse_args()
    return arguments


def main():
    """Write the per-pair and the per-group tables."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_{arguments.out_name}.json")

    # Per pair, then the medians per pair group
    groups = cell_type_groups(read_obs(arguments.mdata), arguments.cell_type_mapping, arguments.small_metacells)
    pairs = per_pair(arguments.validation_dir, groups, arguments)
    pairs.to_csv(os.path.join(arguments.out_dir, f"{arguments.out_name}_per_pair.tsv"), sep="\t", index=False)

    table = by_group(pairs)
    table.to_csv(os.path.join(arguments.out_dir, f"{arguments.out_name}.tsv"), sep="\t", index=False)
    log(TAG, "median over pairs:\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

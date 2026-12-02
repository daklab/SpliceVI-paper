#!/usr/bin/env python3
"""The tables of panels a and c of the PSI prior supplementary figure, from the outputs of null_splits.py,
positive_control.py and summarize.py. Nothing is recomputed except the Clopper-Pearson intervals, which are checked
against the summary's. Panel b reads the scoring tables of the downsampled AB data (evaluate/downsampled_allen/).

Outputs in out_dir/figure/:
    a_null_calls.tsv         the null test: runs with a DS junction per setting, kappa, delta and nominal FDR
    a_positive_control.tsv   DS junctions between different cell types (kappa 0)
    c_shrinkage.tsv          between-type r by kappa, with the paired differences against kappa 0. The level
                             intervals are kept but marked do-not-draw (they are biased: see summarize.py)

Usage:
    export PYTHONPATH=$PWD
    python evaluate/psi_prior/figure_tables.py --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from common.messages import log
from common.run_records import write_run_record
from evaluate.psi_prior.psi_prior import SETTINGS

TAG = "PSI PRIOR TABLES"
NULL_COLUMNS = ["setting", "depth", "kappa", "delta", "nominal_fdr", "runs", "types", "runs_with_call", "false_rate",
                "ci_lo", "ci_hi", "calls_per_run", "at_or_below_nominal"]


def null_calls(out_dir: str, depth_names: dict) -> pd.DataFrame:
    """Panel a: the null summary with its Clopper-Pearson intervals recomputed and checked."""
    table = pd.read_csv(os.path.join(out_dir, "null_summary.tsv"), sep="\t")

    # The exact intervals, recomputed
    with_call, runs = table.runs_with_call.values, table.runs.values
    low = np.where(with_call == 0, 0.0, beta.ppf(0.025, with_call, runs - with_call + 1))
    high = np.where(with_call == runs, 1.0, beta.ppf(0.975, with_call + 1, runs - with_call))

    assert np.allclose(low, table.ci_lo) and np.allclose(high, table.ci_hi), "Clopper-Pearson differs from the summary"

    table.insert(1, "depth", table.setting.map(depth_names))
    return table[NULL_COLUMNS].rename(columns=dict(ci_lo="clopper_pearson_lo", ci_hi="clopper_pearson_hi"))


def positive_control(out_dir: str, depth_names: dict) -> pd.DataFrame:
    """Panel a: the positive control of every setting."""
    table = pd.concat([pd.read_csv(os.path.join(out_dir, "positive_control", f"{name}_posctrl.tsv"), sep="\t")
                       for name in depth_names])
    table.insert(1, "depth", table.setting.map(depth_names))
    return table


def between_type_differences(out_dir: str, depth_names: dict) -> pd.DataFrame:
    """Panel c: between-type r by kappa, the level points and the paired differences against kappa 0."""
    table = pd.concat([pd.read_csv(os.path.join(out_dir, "shrinkage", f"summary_{name}.tsv"), sep="\t")
                       for name in depth_names])
    table = table[table.metric == "between_type_r"].copy()
    table.insert(1, "depth", table.setting.map(depth_names))
    table["primary_subset"] = table.subset == "high_between_type_variance"

    # Whether each point lies inside its interval (no paired difference for kappa 0 itself)
    no_prior = table.kappa == 0
    table["diff_point_inside_interval"] = ((table.diff_vs_k0 >= table.diff_lo)
                                           & (table.diff_vs_k0 <= table.diff_hi)).astype(object)
    table.loc[no_prior, "diff_point_inside_interval"] = None
    table["level_point_inside_interval"] = (table.value >= table.ci_lo) & (table.value <= table.ci_hi)
    table.loc[no_prior, ["diff_vs_k0", "diff_lo", "diff_hi"]] = np.nan

    # The figure's column names: the level intervals are marked not to be drawn
    return table.rename(columns=dict(value="between_type_r", ci_lo="level_lo_do_not_draw",
                                     ci_hi="level_hi_do_not_draw", diff_lo="paired_lo", diff_hi="paired_hi"))


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out_dir", required=True, help="the folder of the PSI prior evaluation outputs")
    return parser.parse_args()


def main():
    """Writes the three tables."""
    arguments = parse_arguments()
    depth_names = SETTINGS["depth_names"]
    figure_dir = os.path.join(arguments.out_dir, "figure")
    os.makedirs(figure_dir, exist_ok=True)
    write_run_record(figure_dir, vars(arguments), file_name="run_info_figure_tables.json", settings=SETTINGS)
    tables = {"a_null_calls": null_calls(arguments.out_dir, depth_names),
              "a_positive_control": positive_control(arguments.out_dir, depth_names),
              "c_shrinkage": between_type_differences(arguments.out_dir, depth_names)}
    for name, table in tables.items():
        table.to_csv(os.path.join(figure_dir, f"{name}.tsv"), sep="\t", index=False)
        log(TAG, f"{name}.tsv: {len(table)} rows")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The summaries of the PSI prior evaluations, from the per-job outputs in out_dir.

    null        over the five types x n_splits splits of every setting, PSI prior strength (kappa), delta and nominal
                FDR: the share of runs with at least one DS junction (every one is false), with its Clopper-Pearson
                95% interval, the mean DS junctions per run, and the shares of junctions and of ATSEs found.
                -> null_summary.tsv, and reading.tsv (the smallest kappa whose ABthin share is at most the nominal
                FDR at 0.05 and 0.1, and whether kappa 0 is at most nominal at full depth, TMS and AB)
    between_type_differences
                per setting, the measures of between_type_differences.py with the (type, junction) set fixed by the
                full-data filter (the job's own intervals re-apply the filter to each bootstrap draw, which admits
                noisier pairs), and the paired differences against kappa 0 (the same animal draws for every kappa)
                -> shrinkage/summary_<setting>.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/psi_prior/summarize.py null --out_dir <dir>
    python evaluate/psi_prior/summarize.py between_type_differences --setting ABthin --out_dir <dir>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import beta

from common.messages import log
from common.run_records import write_run_record
from evaluate.psi_prior.psi_prior import SETTINGS

TAG = "PSI PRIOR SUMMARY"
GROUP = ["setting", "kappa", "delta", "nominal_fdr"]


# ----------------------------------------------------------------------------------------------------------------------
# The null test
# ----------------------------------------------------------------------------------------------------------------------
def clopper_pearson(successes: int, trials: int) -> tuple:
    """The exact 95% interval of a binomial proportion."""
    low = beta.ppf(0.025, successes, trials - successes + 1) if successes > 0 else 0.0
    high = beta.ppf(0.975, successes + 1, trials - successes) if successes < trials else 1.0
    return low, high


def null_summary(out_dir: str) -> pd.DataFrame:
    """Per setting, kappa, delta and nominal FDR, over every type and split."""
    # Every null run (one row per type, split, delta and nominal FDR)
    runs = pd.concat([pd.read_csv(path, sep="\t") for path in
                      sorted(glob.glob(os.path.join(out_dir, "null_splits", "*_k*_t*.tsv")))], ignore_index=True)

    # The share of runs with any DS junction, with its exact interval (the original column names)
    rows = []
    for key, group in runs.groupby(GROUP):
        n, with_call = len(group), int(group.any_call.sum())
        low, high = clopper_pearson(with_call, n)
        rows.append(dict(zip(GROUP, key),
                         runs=n,
                         types=group["type"].nunique(),
                         runs_with_call=with_call,
                         false_rate=with_call / n,
                         ci_lo=low,
                         ci_hi=high,
                         calls_per_run=group.calls.mean(),
                         frac_junctions_called=group.calls.sum() / group.junctions.sum(),
                         frac_events_called=group.events_called.sum() / group.events.sum()))
    summary = pd.DataFrame(rows)
    summary["at_or_below_nominal"] = summary.false_rate <= summary.nominal_fdr
    return summary


def calibrated(summary: pd.DataFrame, setting_name: str, kappa: float, delta: float, settings) -> bool:
    """Whether the share of runs with a DS junction is at most nominal at every reading FDR, over all runs."""
    rule = settings["null_splits"]
    rows = summary[(summary.setting == setting_name)
                   & (summary.kappa == kappa)
                   & (summary.delta == delta)
                   & summary.nominal_fdr.isin(rule["reading_fdrs"])]

    # Every reading FDR present, each at or below nominal, over the full number of runs
    expected_runs = rule["n_types"] * rule["n_splits"]
    return len(rows) == len(rule["reading_fdrs"]) and bool(rows.at_or_below_nominal.all()) \
        and rows.runs.min() == expected_runs


def reading(summary: pd.DataFrame, settings) -> pd.DataFrame:
    """The smallest kappa calibrated in the thinned setting, and whether kappa 0 is calibrated at full depth."""
    rule = settings["null_splits"]
    rows = []
    for delta in rule["deltas"]:
        # The smallest kappa calibrated in the thinned setting
        chosen = next((kappa for kappa in sorted(summary.kappa.unique())
                       if calibrated(summary, "ABthin", kappa, delta, settings)), None)
        primary = delta == rule["deltas"][0]
        rows.append(dict(delta=delta, primary=primary,
                         item="kappa chosen (smallest calibrated at ABthin, FDR 0.05 and 0.1)",
                         value="none: report and stop" if chosen is None else chosen))

        # Whether no prior is already calibrated at full depth
        for setting_name in ("TMS", "AB"):
            rows.append(dict(delta=delta, primary=primary, item=f"kappa 0 calibrated at {setting_name} full depth",
                             value=calibrated(summary, setting_name, 0.0, delta, settings)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Between-type differences
# ----------------------------------------------------------------------------------------------------------------------
class BetweenTypeSums:
    """The accumulated sums of every kappa of one setting, and the (type, junction) pairs kept by the full-data
    filter."""

    def __init__(self, out_dir: str, setting_name: str, kappas, settings):
        """Reads the accumulators of each kappa. Their cells without reads and truths must be the same."""
        rule = settings["between_type_differences"]
        self.kappas = kappas

        # The accumulators of every kappa, and the shared combinations, animals and junction subset
        self.sums = {kappa: np.load(os.path.join(out_dir, "shrinkage", f"{setting_name}_k{kappa}_accumulators.npz"),
                                    allow_pickle=True) for kappa in kappas}
        reference = self.sums[kappas[0]]
        self.cm, self.ct, self.mice, self.high_variance = (reference[k] for k in ("cm", "ct", "mice", "hi"))
        self.n_types, self.n_junctions = len(reference["types"]), reference["PC"].shape[1]

        for kappa in kappas[1:]:
            assert np.array_equal(self.sums[kappa]["TK"], reference["TK"]) and \
                np.array_equal(self.sums[kappa]["PC"], reference["PC"]), f"kappa {kappa}: cells or truth differ"

        # The (type, junction) pairs kept by the filter on the unweighted sums
        unweighted = self.to_type(np.ones(len(self.mice)))
        self.kept = (unweighted @ reference["PC"] >= rule["min_predicted_cells"]) & \
                    (unweighted @ reference["TN"] >= rule["min_truth_reads"])

    def to_type(self, weights):
        """types x (animal, type) combinations, each combination weighted by its animal's weight."""
        return sp.csr_matrix((weights[self.cm], (self.ct, np.arange(len(self.cm)))),
                             shape=(self.n_types, len(self.cm)))

    def measures(self, kappa, weights) -> dict:
        """r, MAE and between-type r of one kappa with the animals weighted, on the fixed (type, junction) set."""
        reference = self.sums[self.kappas[0]]

        # This kappa's predictions with the shared truths, summed per type with the animals weighted
        to_type = self.to_type(weights)
        ps, pc, tk, tn = (np.asarray(to_type @ array, np.float64) for array in
                          (self.sums[kappa]["PS"], reference["PC"], reference["TK"], reference["TN"]))

        # Predicted and observed PSI on the fixed (type, junction) set, and centered per junction
        kept = self.kept & (pc > 0) & (tn > 0)
        predicted = np.divide(ps, pc, out=np.full_like(ps, np.nan), where=kept)
        truth = np.divide(tk, tn, out=np.full_like(ps, np.nan), where=kept)
        predicted_centered, truth_centered = predicted - np.nanmean(predicted, 0), truth - np.nanmean(truth, 0)

        out = {}
        for name, junctions in (("all", np.ones(self.n_junctions, bool)),
                                ("high_between_type_variance", self.high_variance)):
            chosen = kept & junctions[None, :]
            x, y = predicted[chosen], truth[chosen]
            xc, yc = predicted_centered[chosen], truth_centered[chosen]
            finite = np.isfinite(xc) & np.isfinite(yc)
            out[name] = dict(r=np.corrcoef(x, y)[0, 1],
                             mae=np.abs(x - y).mean(),
                             between_type_r=np.corrcoef(xc[finite], yc[finite])[0, 1])
        return out


def between_type_summary(out_dir: str, setting_name: str, settings) -> pd.DataFrame:
    """Per subset, measure and kappa: the value, its animal-bootstrap interval, and the paired difference to kappa 0."""
    rule = settings["between_type_differences"]
    kappas = [str(kappa) for kappa in rule["kappas"]]
    sums = BetweenTypeSums(out_dir, setting_name, kappas, settings)
    n_mice = len(sums.mice)

    # The measures of every kappa with all animals
    base = {kappa: sums.measures(kappa, np.ones(n_mice)) for kappa in kappas}

    # The same bootstrap draws of animals for every kappa, so differences are paired
    rng = np.random.default_rng(rule["bootstrap"]["seed"])
    draws = [np.bincount(rng.integers(0, n_mice, n_mice), minlength=n_mice).astype(float)
             for _ in range(rule["bootstrap"]["n"])]
    bootstrap = {kappa: [sums.measures(kappa, weights) for weights in draws] for kappa in kappas}
    # One row per subset, measure and kappa: the value, its interval, and the paired difference to no prior
    no_prior = kappas[0]
    rows = []
    for subset in base[no_prior]:
        for metric in ("r", "mae", "between_type_r"):
            for kappa in kappas:
                values = np.array([draw[subset][metric] for draw in bootstrap[kappa]])
                differences = values - np.array([draw[subset][metric] for draw in bootstrap[no_prior]])
                rows.append(dict(setting=setting_name,
                                 subset=subset,
                                 metric=metric,
                                 kappa=float(kappa),
                                 value=base[kappa][subset][metric],
                                 ci_lo=np.nanpercentile(values, 2.5),
                                 ci_hi=np.nanpercentile(values, 97.5),
                                 diff_vs_k0=base[kappa][subset][metric] - base[no_prior][subset][metric],
                                 diff_lo=np.nanpercentile(differences, 2.5),
                                 diff_hi=np.nanpercentile(differences, 97.5)))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["null", "between_type_differences"])
    parser.add_argument("--setting", choices=list(SETTINGS["settings"]), help="between_type_differences: the setting")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    if arguments.step == "between_type_differences" and not arguments.setting:
        parser.error("between_type_differences needs --setting")
    return arguments


def main():
    """Writes one summary."""
    arguments = parse_arguments()
    suffix = f"_{arguments.setting}" if arguments.step == "between_type_differences" else ""
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_summarize_{arguments.step}{suffix}.json",
                     settings=SETTINGS)

    if arguments.step == "null":
        summary = null_summary(arguments.out_dir)
        summary.to_csv(os.path.join(arguments.out_dir, "null_summary.tsv"), sep="\t", index=False)
        reading(summary, SETTINGS).to_csv(os.path.join(arguments.out_dir, "reading.tsv"), sep="\t", index=False)
        log(TAG, f"null summary: {len(summary)} rows, {int(summary.runs_with_call.sum())} runs with a DS junction")
    else:
        table = between_type_summary(arguments.out_dir, arguments.setting, SETTINGS)
        table.to_csv(os.path.join(arguments.out_dir, "shrinkage", f"summary_{arguments.setting}.tsv"), sep="\t",
                     index=False)
        log(TAG, f"between-type differences summary {arguments.setting}: {len(table)} rows")


if __name__ == "__main__":
    main()

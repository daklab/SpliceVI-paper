#!/usr/bin/env python3
"""Counts the real DS junctions each SpliceVI run finds on the downsampled AB data at equal precision.

Without an FDR cutoff, so runs with stricter or looser FDR estimates are compared fairly. Junctions full-depth
LeafCutter tested are ranked by proba_ds, pooled over pairs. A junction is real when full-depth LeafCutter finds it.
The count at precision p is the number of real junctions at the deepest point of the ranking where at least a share p
of the junctions so far are real. Tied probabilities are taken together. LABEL=DIR:k first keeps only junctions with
read support >= k.

Outputs in --out_dir: ds_equal_precision.tsv (real junctions at precision 0.7, 0.8 and 0.9 per run) and
ds_precision_curves.tsv (precision down each ranking).

A retrained model gives counts that differ from those of the original one, without changing the conclusions drawn
from them (README.md of this folder).

Usage:
    python evaluate/downsampled_allen/score_ds_at_equal_precision.py --full_depth_pairs <dir> --thinned_pairs <dir> \
        --mdata <downsampled data.h5mu> --out_dir <dir> --splicevi LABEL=DIR[:k] [LABEL=DIR[:k] ...]
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.leafcutter import junction_to_intron, leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from evaluate.downsampled_allen.full_depth_truth import DELTA_PSI, FDR, SCORING, list_pairs, parse_runs
from evaluate.splicevi_de_ds.tables import read_splicevi_ds

TAG = "EQUAL PRECISION"


def split_min_support(spec: str):
    """"DIR" or "DIR:k" -> (DIR, k)."""
    run_dir, _, k = spec.rpartition(":")
    return (run_dir, int(k)) if run_dir and k.isdigit() else (spec, 0)


def precision_down_ranking(candidates: pd.DataFrame):
    """Down the ranking by proba_ds, read only at the last junction of each block of tied probabilities: the
    probabilities there, the real junctions so far, the junctions taken so far and the precision."""
    probabilities = candidates.p.values

    # The last junction of each run of equal probabilities
    block_ends = np.flatnonzero(np.r_[probabilities[1:] != probabilities[:-1], True])

    # Real and taken junctions down to each block end
    real_so_far = candidates.real.cumsum().values[block_ends]
    taken = block_ends + 1
    return probabilities[block_ends], real_so_far, taken, real_so_far / taken


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full_depth_pairs", required=True, help="pair folders of the full-depth pseudobulk")
    parser.add_argument("--thinned_pairs", required=True, help="pair folders of the downsampled pseudobulk")
    parser.add_argument("--mdata", required=True, help="the downsampled data (.h5mu), for the junction -> intron map")
    parser.add_argument("--splicevi", nargs="+", required=True, help="LABEL=DIR or LABEL=DIR:min_read_support")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    return arguments


def main():
    """Rank every run's candidate junctions and count the real ones at each precision target."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_score_ds_at_equal_precision.json")
    os.makedirs(arguments.out_dir, exist_ok=True)

    # The runs (each with its read-support minimum) and the pairs every run finished
    runs = {label: split_min_support(spec) for label, spec in parse_runs(arguments.splicevi).items()}
    intron_of = junction_to_intron(arguments.mdata)
    pairs = list_pairs(arguments.full_depth_pairs, [run_dir for run_dir, _ in runs.values()])
    log(TAG, f"{len(pairs)} pairs finished in every run")

    # Per run, the candidate junctions of every pair with their probability and whether they are real
    ranked, leafcutter_found, leafcutter_real = {label: [] for label in runs}, 0, 0
    for pair in pairs:
        # The full-depth truth: introns LeafCutter tested, and those it finds
        full_depth = read_leafcutter_results(os.path.join(arguments.full_depth_pairs, pair))
        tested, real = set(full_depth.index), leafcutter_significant(full_depth, FDR, DELTA_PSI)

        # Downsampled LeafCutter at the usual cutoff, for the log line
        thinned_results = read_leafcutter_results(os.path.join(arguments.thinned_pairs, pair))
        thinned_leafcutter = leafcutter_significant(thinned_results, FDR, DELTA_PSI)
        leafcutter_found += len(thinned_leafcutter & tested)
        leafcutter_real += len(thinned_leafcutter & real)

        # Each run's junctions among the tested introns, with enough read support
        for label, (run_dir, min_support) in runs.items():
            ds = read_splicevi_ds(run_dir, pair, intron_of)
            ds = ds[ds.intron.isin(tested) & (np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= min_support)]
            ranked[label].append(pd.DataFrame({"p": ds.proba_ds.values, "real": ds.intron.isin(real).values}))

    results, curves = [], []
    for label, parts in ranked.items():
        # Down the ranking (highest probability first, ties in table order)
        candidates = pd.concat(parts).sort_values("p", ascending=False, kind="stable")
        block_probabilities, real_so_far, taken, precision = precision_down_ranking(candidates)

        # Real junctions at the deepest point where precision is still at least the target
        result = dict(run=label, candidates=len(candidates))
        for target in SCORING["precision_targets"]:
            reached = np.flatnonzero(precision >= target)
            result[f"real_at_prec_{target}"] = int(real_so_far[reached.max()]) if len(reached) else 0
        results.append(result)

        # A thinned copy of the curve for plotting
        step = max(1, len(taken) // SCORING["precision_curve_points"])
        curves.append(pd.DataFrame({"run": label,
                                    "calls": taken[::step],
                                    "real": real_so_far[::step],
                                    "precision": precision[::step],
                                    "proba_ds": block_probabilities[::step]}))

    # The tables, and the counts on screen
    table = pd.DataFrame(results)
    table.to_csv(os.path.join(arguments.out_dir, "ds_equal_precision.tsv"), sep="\t", index=False)
    pd.concat(curves).to_csv(os.path.join(arguments.out_dir, "ds_precision_curves.tsv"), sep="\t", index=False)
    print(table.to_string(index=False))
    log(TAG, f"LeafCutter thinned (FDR 0.05): {leafcutter_real} real of {leafcutter_found}, "
             f"precision {leafcutter_real / max(leafcutter_found, 1):.2f}")


if __name__ == "__main__":
    main()

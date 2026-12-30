#!/usr/bin/env python3
"""The precision curves of LeafCutter and of the pseudobulk count test on the downsampled AB data (Figure 3e; the
LeafCutter curve also in the DS settings supplementary figure, panel c), scored as SpliceVI's curves
(score_ds_at_equal_precision.py).

Per pair, the junctions scored are the introns full-depth LeafCutter tested, and a junction is real when full-depth
LeafCutter finds it (cluster p.adjust < fdr and |intron dPSI| >= delta_psi). The ranked junctions are those the
downsampled method tested, with a downsampled |dPSI| of at least delta_psi (the effect-size half of a finding, so that
the method's usual cutoff is a point of the curve), pooled over the pairs and ranked by the method's score (ascending),
ties taken together: precision is read only where the score changes. A second curve without the |dPSI| filter is
written for reference.

    leafcutter   ranked by the downsampled LeafCutter cluster p.adjust. Checks that the point at p.adjust < fdr gives
                 the downsampled LeafCutter's real and tested counts of ds_real_calls_by_pair.tsv
                 -> fig3e_leafcutter_curve.tsv, fig3e_leafcutter_curve_summary.tsv
    count_test   ranked by the count test's p (evaluate/easysci/count_test.py test, run on the downsampled pseudobulk),
                 with its own DS junctions (per pair Benjamini-Hochberg adjusted p < fdr and |dPSI| >= delta_psi),
                 and the three methods' real junctions at precision 0.7 side by side
                 -> curve.tsv, summary.tsv (needs the leafcutter step's summary)

Inputs: the pair folders of the pseudobulk and LeafCutter at full and downsampled depth (--full_depth_pairs,
--thinned_pairs), the SpliceVI DE / DS runs (--splicevi_de_ds_dir, holding the run that sets the pairs, settings
pairs_run as <run>/<setting>), and the Figure 3 tables of score_ds_at_equal_precision.py and
score_ds_by_read_support.py (--figure_tables_dir).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/downsampled_allen/precision_curves.py leafcutter --full_depth_pairs <pairs_full> \\
        --thinned_pairs <pairs_thinned> --splicevi_de_ds_dir <splicevi_de_ds> --figure_tables_dir <paper_tables> \\
        --out_dir <dir>
    python evaluate/easysci/count_test.py test --pseudobulk_dir <pairs_thinned> --out_dir <count test dir>
    python evaluate/downsampled_allen/precision_curves.py count_test --full_depth_pairs <pairs_full> \\
        --figure_tables_dir <paper_tables> --count_test_dir <count test dir> \\
        --leafcutter_summary <dir>/fig3e_leafcutter_curve_summary.tsv --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.leafcutter import leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from evaluate.downsampled_allen.full_depth_truth import benjamini_hochberg, list_pairs, ranked_cuts

TAG = "PRECISION CURVES"
FDR = setting("differential_testing.fdr")
DELTA_PSI = setting("differential_testing.delta_psi")
SETTINGS = setting("evaluation.downsampled_allen.precision_curves")


def precision_curve(junctions: pd.DataFrame, score: str, label: str) -> pd.DataFrame:
    """Junctions ranked by score (ascending), cut where the score changes: the junctions ranked, the real ones and the
    precision."""
    n_ranked, real, precision, _, values = ranked_cuts(junctions[score].values, junctions.real.values)
    return pd.DataFrame({"curve": label,
                         "calls": n_ranked,
                         "real": real,
                         "precision": precision,
                         score: values})


def full_depth_truth(pairs_dir: str, pair: str):
    """The introns full-depth LeafCutter tested, and those it finds."""
    results = read_leafcutter_results(os.path.join(pairs_dir, pair))
    return set(results.index), leafcutter_significant(results, FDR, DELTA_PSI)


def real_at_precision(curve: pd.DataFrame, precision: float) -> int:
    """Real junctions at the deepest point with at least this precision (0 if none)."""
    reached = curve[curve.precision >= precision]
    return int(reached.real.max()) if len(reached) else 0


def leafcutter_curves(arguments, settings) -> tuple:
    """The LeafCutter curves and their summary, checked against the downsampled AB scoring. Reads --full_depth_pairs,
    --thinned_pairs, --splicevi_de_ds_dir and --figure_tables_dir."""
    full, thinned = arguments.full_depth_pairs, arguments.thinned_pairs
    pairs = list_pairs(full, [os.path.join(arguments.splicevi_de_ds_dir, settings["pairs_run"])])
    log(TAG, f"{len(pairs)} pairs")

    parts, found, found_real = [], 0, 0
    for pair in pairs:
        # The introns full-depth LeafCutter tested, and those it finds (the truth)
        tested, real = full_depth_truth(full, pair)

        # Downsampled LeafCutter on the same introns, and what it finds at the usual cutoff
        downsampled = read_leafcutter_results(os.path.join(thinned, pair))
        downsampled = downsampled[downsampled.index.isin(tested)]
        significant = leafcutter_significant(downsampled, FDR, DELTA_PSI)
        found += len(significant)
        found_real += len(significant & real)

        # One row per tested intron, with its adjusted p and whether it is real
        parts.append(pd.DataFrame({"pair": pair,
                                   "intron": downsampled.index,
                                   "padj": downsampled["p.adjust"].values,
                                   "dpsi": downsampled.deltapsi.values,
                                   "real": downsampled.index.isin(real)}))
    junctions = pd.concat(parts, ignore_index=True)

    # The usual cutoff must give the scoring's counts of the downsampled LeafCutter
    by_pair = pd.read_csv(os.path.join(arguments.figure_tables_dir, "ds_real_calls_by_pair.tsv"), sep="\t")
    by_pair = by_pair[by_pair.run == settings["leafcutter_run"]]

    assert (found_real, found) == (int(by_pair.real.sum()), int(by_pair.tested.sum())), \
        (found_real, found, by_pair.real.sum(), by_pair.tested.sum())

    # Two curves: with and without the |dPSI| filter
    curves = pd.concat([precision_curve(junctions[junctions.dpsi.abs() >= DELTA_PSI], "padj",
                                        "LeafCutter, downsampled (|dPSI| >= 0.1)"),
                        precision_curve(junctions, "padj", "LeafCutter, downsampled (no |dPSI| filter)")],
                       ignore_index=True)

    # Per curve: its end, the point at the usual cutoff and the real junctions at precision 0.7
    rows = []
    for label, curve in curves.groupby("curve", sort=False):
        cut = curve[curve.padj < FDR].iloc[-1] if (curve.padj < FDR).any() else None
        rows.append(dict(curve=label,
                         tested=int(curve.calls.iloc[-1]),
                         real_at_end=int(curve.real.iloc[-1]),
                         precision_at_end=float(curve.precision.iloc[-1]),
                         calls_at_padj_0_05=int(cut.calls) if cut is not None else 0,
                         real_at_padj_0_05=int(cut.real) if cut is not None else 0,
                         precision_at_padj_0_05=float(cut.precision) if cut is not None else np.nan,
                         real_at_prec_0_7=real_at_precision(curve, 0.7),
                         steps=len(curve)))
    summary = pd.DataFrame(rows)

    # The usual cutoff must be a point of the drawn curve
    assert summary.iloc[0].real_at_padj_0_05 == found_real and summary.iloc[0].calls_at_padj_0_05 == found, \
        "the usual cutoff is not on the drawn curve"

    log(TAG, f"pairs with any downsampled LeafCutter test: {junctions.pair.nunique()}; {len(junctions)} introns")
    return curves, summary


def count_test_curves(arguments, settings) -> tuple:
    """The count test's curves, its own DS junctions, and the three methods at precision 0.7. Reads
    --full_depth_pairs, --count_test_dir, --leafcutter_summary and --figure_tables_dir."""
    full, count_test_dir = arguments.full_depth_pairs, arguments.count_test_dir
    pairs = sorted(pair for pair in os.listdir(full) if "__vs__" in pair)

    assert len(pairs) == settings["n_pairs"], len(pairs)

    parts, own = [], []
    for pair in pairs:
        # The full-depth truth, and the test's p-values with Benjamini-Hochberg adjustment within the pair
        tested, real = full_depth_truth(full, pair)
        results = pd.read_csv(os.path.join(count_test_dir, "pvalues", f"{pair}.tsv.gz"), sep="\t")
        results["padj"] = np.nan
        finite = np.isfinite(results.p)
        results.loc[finite, "padj"] = benjamini_hochberg(results.p[finite].values)

        # The test's own DS junctions: adjusted p < 0.05 and |dPSI| >= 0.1
        significant = results[(results.padj < FDR) & (results.raw_dpsi.abs() >= DELTA_PSI)]
        own.append(dict(pair=pair,
                        calls=len(significant),
                        tested=int(significant.intron.isin(tested).sum()),
                        real=int(significant.intron.isin(real).sum())))

        # The junctions full-depth LeafCutter tested, ranked by the test's p
        scored = results[results.intron.isin(tested) & finite]
        parts.append(pd.DataFrame({"pair": pair,
                                   "intron": scored.intron.values,
                                   "p": scored.p.values,
                                   "dpsi": scored.raw_dpsi.values,
                                   "real": scored.intron.isin(real).values}))
    junctions = pd.concat(parts, ignore_index=True)

    # Two curves: with and without the |dPSI| filter
    curves = pd.concat([precision_curve(junctions[junctions.dpsi.abs() >= DELTA_PSI], "p",
                                        "Pseudobulk test, downsampled (|dPSI| >= 0.1)"),
                        precision_curve(junctions, "p", "Pseudobulk test, downsampled (no |dPSI| filter)")],
                       ignore_index=True)

    # The other methods at precision 0.7: LeafCutter (leafcutter step) and SpliceVI (the scoring's table)
    own = pd.DataFrame(own)
    leafcutter = pd.read_csv(arguments.leafcutter_summary, sep="\t").iloc[0]
    equal_precision = pd.read_csv(os.path.join(arguments.figure_tables_dir, "ds_equal_precision.tsv"),
                                  sep="\t").set_index("run")

    # Per curve: its end, the real junctions at precision 0.7 and the best precision with >= 100 real
    rows = []
    for label, curve in curves.groupby("curve", sort=False):
        deep = curve[curve.real >= 100]
        rows.append(dict(curve=label,
                         tested=int(curve.calls.iloc[-1]),
                         real_at_end=int(curve.real.iloc[-1]),
                         precision_at_end=float(curve.precision.iloc[-1]),
                         real_at_prec_0_7=real_at_precision(curve, 0.7),
                         max_precision_real_ge_100=float(deep.precision.max()) if len(deep) else np.nan))
    summary = pd.DataFrame(rows)

    # The test's own DS junctions and the other methods, beside every curve
    summary["own_calls_bh05"] = int(own["calls"].sum())
    summary["own_tested"], summary["own_real"] = int(own.tested.sum()), int(own.real.sum())
    summary["own_precision"] = summary.own_real / summary.own_tested
    summary["leafcutter_real_at_prec_0_7"] = int(leafcutter.real_at_prec_0_7)
    summary["splicevi_support3_real_at_prec_0_7"] = int(equal_precision.loc[settings["splicevi_support3_run"],
                                                                            "real_at_prec_0.7"])
    summary["splicevi_all_real_at_prec_0_7"] = int(equal_precision.loc[settings["splicevi_run"], "real_at_prec_0.7"])
    return curves, summary


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["leafcutter", "count_test"])
    parser.add_argument("--full_depth_pairs", required=True, help="the pair folders at full depth (pairs_full)")
    parser.add_argument("--figure_tables_dir", required=True,
                        help="the Figure 3 tables of the downsampled AB scoring (paper_tables)")
    parser.add_argument("--thinned_pairs", help="leafcutter: the pair folders at downsampled depth (pairs_thinned)")
    parser.add_argument("--splicevi_de_ds_dir",
                        help="leafcutter: the SpliceVI DE / DS runs (evaluate/splicevi_de_ds), holding the run of the "
                             "settings (evaluation.downsampled_allen.precision_curves.pairs_run, <run>/<setting>)")
    parser.add_argument("--count_test_dir", help="count_test: the output folder of count_test.py test")
    parser.add_argument("--leafcutter_summary", help="count_test: fig3e_leafcutter_curve_summary.tsv")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"leafcutter": ["thinned_pairs", "splicevi_de_ds_dir"],
              "count_test": ["count_test_dir", "leafcutter_summary"]}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_precision_curves_{arguments.step}.json",
                     settings=SETTINGS)

    if arguments.step == "leafcutter":
        curves, summary = leafcutter_curves(arguments, SETTINGS)
        curves.to_csv(os.path.join(arguments.out_dir, "fig3e_leafcutter_curve.tsv"), sep="\t", index=False)
        summary.to_csv(os.path.join(arguments.out_dir, "fig3e_leafcutter_curve_summary.tsv"), sep="\t", index=False)
    else:
        curves, summary = count_test_curves(arguments, SETTINGS)
        curves.to_csv(os.path.join(arguments.out_dir, "curve.tsv"), sep="\t", index=False)
        summary.to_csv(os.path.join(arguments.out_dir, "summary.tsv"), sep="\t", index=False)
    log(TAG, f"{arguments.step}: {len(curves)} curve points")


if __name__ == "__main__":
    main()

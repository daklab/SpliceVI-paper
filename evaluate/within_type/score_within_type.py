"""Second step of the within-type evaluation, per atlas (the Supplementary Figure on within-type prediction and its
numbers): SpliceVI against predictions from expression alone.

The predictors are:
    SpliceVI, from the predictions of decode_and_score_quality.py (each entry's ATSE fold hidden from the encoder)
    a per-junction ridge on the matched scVI latent, weighted by ATSE reads, penalty by CV
    expression neighbors: the read-pooled PSI of the k nearest TRAIN cells of the same type in the scVI latent, with
        the TRAIN type pseudobulk added as kappa pseudo-reads, k and kappa chosen by CV, and the reference setting
        (50 cells) beside it
The CV fits on the TRAIN animals of half A and scores on half B. Each predictor is scored as is and partial on the
quality covariates (both departures regressed on them per junction, centered within the group), with its shuffled
control. SpliceVI minus each expression predictor has a paired mouse-bootstrap interval.

Inputs: the matched scVI model, the TRAIN and TEST MuData of the atlas, and in out_dir the saved SpliceVI predictions.
Outputs in out_dir, with <prefix> = <atlas label>_rep<replicate>:
    <prefix>_within_type_controls_ridge_partialqc.tsv          r per predictor, shuffled controls, paired differences
    <prefix>_within_type_controls_ridge_partialqc_cvgrid.tsv   the CV grids on TRAIN half B
    run_info_score_within_type_<label>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/within_type/score_within_type.py --atlas tms --scvi_dir <TMS scVI> \\
        --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <dir>
"""
import argparse

import numpy as np
import pandas as pd

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.scvi_models import scvi_expression_latent, scvi_setup
from common.splicevi_models import read_model_mudata
from evaluate.within_type.within_type import (NEIGHBORS, OPTIONS, PARTIAL, SCVI_RIDGE, SPLICEVI, WithinTypeScores,
                                              neighbor_prediction, output_prefix, quality_covariates, read_test,
                                              read_train, ridge_by_cv, train_half_b_r)

TAG = "WITHIN-TYPE"
SETTINGS = setting("evaluation.within_type")


def standardized_quality(train_mdata: str, test_mdata: str, test: dict, settings) -> np.ndarray:
    """Per scored TEST entry, its cell's quality covariates standardized by the TRAIN cells' mean and SD."""
    train_quality = quality_covariates(train_mdata, settings)
    test_quality = quality_covariates(test_mdata, settings)
    log(TAG, f"quality covariates, TRAIN means {train_quality.mean().round(3).to_dict()}, "
             f"TEST {test_quality.mean().round(3).to_dict()}")
    return ((test_quality - train_quality.mean()) / train_quality.std()).values[test["rows"]]


def neighbors_by_cv(scores: WithinTypeScores, train: dict, train_latent, test_latent, settings, grid: list) -> list:
    """The neighbor predictions: k and kappa chosen by the score on TRAIN half B (half-A cells as neighbors), then
    the reference setting. Returns [(predictor name, TEST prediction)]."""
    test = scores.test

    # The TRAIN half-B cells are the queries, each with its position among them
    cells_b = np.flatnonzero(~train["in_half_a"])
    position_b = -np.ones(len(train["type_of_cell"]), np.int64)
    position_b[cells_b] = np.arange(len(cells_b))
    half_b = train["half_b_entries"]
    neighbors = settings["neighbors"]

    # Every k and kappa, scored on TRAIN half B with half-A cells as neighbors
    rows = []
    for k in neighbors["k"]:
        for kappa in neighbors["kappa"]:
            predicted = neighbor_prediction(train, train_latent, train_latent[cells_b],
                                             train["type_of_cell"][cells_b], position_b[train["rows"][half_b]],
                                             train["columns"][half_b], train["in_half_a"], k, kappa, settings)
            rows.append(dict(dataset=scores.label, predictor=NEIGHBORS, setting=f"k={k},kappa={kappa}",
                             cv_r_trainB=train_half_b_r(train, predicted, settings)))
            log(TAG, f"neighbors k={k}, kappa={kappa}: CV r {rows[-1]['cv_r_trainB']:.4f}")

    # The best setting
    best = max(rows, key=lambda row: row["cv_r_trainB"])
    best["chosen"] = True
    grid.extend(rows)

    # TEST predictions with every TRAIN cell as a possible neighbor
    every_cell = np.ones(len(train["type_of_cell"]), bool)
    k, kappa = [int(float(part.split("=")[1])) for part in best["setting"].split(",")]
    chosen = [(f"expression neighbours (scVI, {best['setting']}, CV on TRAIN donors)",
               neighbor_prediction(train, train_latent, test_latent, test["train_type"], test["rows"],
                                    test["columns"], every_cell, k, kappa, settings))]

    # The reference setting too, when the chosen one differs
    reference = neighbors["reference"]
    if (reference["k"], reference["kappa"]) != (k, kappa):
        chosen.append((f"expression neighbours (scVI, k={reference['k']},kappa={reference['kappa']}, fixed)",
                       neighbor_prediction(train, train_latent, test_latent, test["train_type"], test["rows"],
                                            test["columns"], every_cell, reference["k"], reference["kappa"],
                                            settings)))
    return chosen


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--atlas", required=True, choices=list(SETTINGS["atlases"]))
    parser.add_argument("--scvi_dir", required=True, help="the matched scVI model")
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--out_dir", required=True,
                        help="the evaluation's folder (reads the saved SpliceVI predictions)")
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.within_type")
    return parser.parse_args()


def main():
    """Reads the entries and the saved SpliceVI predictions, fits the expression predictors, scores and writes."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    atlas = settings["atlases"][arguments.atlas]
    label = atlas["label"]
    prefix = output_prefix(arguments.out_dir, label, settings)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_score_within_type_{label}.json",
                     settings=settings)

    # TRAIN entries (of the cells the ridges are fitted on), TEST entries, the mouse resamples, the quality covariates
    train = read_train(arguments.train_mdata, settings, fit_target=atlas["ridge_fit_cells"])
    mdata = read_model_mudata(arguments.test_mdata)
    test = read_test(mdata, train, settings)
    log(TAG, f"{label}: {train['fit_cells'].sum():,} TRAIN cells to fit on, {len(train['rows']):,} TRAIN entries, "
             f"{len(test['rows']):,} TEST entries, {test['n_mice']} mice")
    scores = WithinTypeScores(label, test, settings, atlas["paper_shuffle_levels"])
    quality = standardized_quality(arguments.train_mdata, arguments.test_mdata, test, settings)

    # SpliceVI, from the first step's predictions (same scored entries)
    assert np.array_equal(np.load(f"{prefix}_entries_signature.npy"), test["signature"]), \
        "the scored TEST entries differ from those of decode_and_score_quality.py"

    splicevi = np.load(f"{prefix}_joint_hidden.npy").astype(np.float64)
    scores.score(SPLICEVI, splicevi)
    scores.score_partial_on_quality(SPLICEVI, splicevi, quality)
    scores.skip_models(settings["paper_skipped_models"]["score"])   # the second SpliceVI model of the original runs

    # The matched scVI latent of the TRAIN and TEST cells, then the ridge and the neighbors on it
    train_latent = scvi_expression_latent(arguments.scvi_dir, arguments.train_mdata, scvi_setup(arguments.atlas))
    test_latent = scvi_expression_latent(arguments.scvi_dir, arguments.test_mdata, scvi_setup(arguments.atlas))
    grid = []
    ridge = ridge_by_cv(scores, train, SCVI_RIDGE, train_latent, test_latent, settings, grid)
    log(TAG, f"{SCVI_RIDGE}: CV grid {[(row['setting'], round(row['cv_r_trainB'], 4)) for row in grid]}")

    # Each expression predictor, as is and partial on the quality covariates
    expression_predictors = []
    for name, predicted in [ridge] + neighbors_by_cv(scores, train, train_latent, test_latent, settings, grid):
        scores.score(name, predicted)
        scores.score_partial_on_quality(name, predicted, quality)
        expression_predictors.append(name)
    del ridge

    # SpliceVI minus each expression predictor, as is and partial on the quality covariates
    for name in expression_predictors:
        for suffix in ("", PARTIAL):
            scores.paired_difference(SPLICEVI + suffix, name + suffix)

    # The table, the CV grid and a summary in the log
    table = pd.DataFrame(scores.rows)
    table.to_csv(f"{prefix}_within_type_controls_ridge_partialqc.tsv", sep="\t", index=False)
    pd.DataFrame(grid).to_csv(f"{prefix}_within_type_controls_ridge_partialqc_cvgrid.tsv", sep="\t", index=False)
    summary = table[~table.predictor.str.contains(r"\[shuffled\]", regex=True)]
    log(TAG, "\n" + summary[["predictor", "r", "ci_lo", "ci_hi", "r_shuffled"]].round(4).to_string())
    log(TAG, "done")


if __name__ == "__main__":
    main()

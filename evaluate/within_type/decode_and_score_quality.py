"""First step of the within-type evaluation, per atlas: SpliceVI's predictions at the scored TEST entries, and the
within-type r of the per-cell quality covariates alone.

Every scored TEST entry (a cell and a junction of a tissue-cell type with enough TEST cells) is decoded by the SpliceVI
replicate with its ATSE's fold hidden from the encoder, at the latent mean. The predictions are saved for
score_within_type.py. The quality-only predictor is a per-junction ridge on the four quality covariates (log library
size, log detected genes, log observed junctions, Scrublet doublet score), centered within each TRAIN type, with its
penalty chosen by the score on TRAIN half B (fitted on half A).

Inputs: the SpliceVI replicate, the TRAIN and TEST MuData of the atlas. Outputs in out_dir, with <prefix> =
<atlas label>_rep<replicate>:
    <prefix>_joint_hidden.npy                        SpliceVI's prediction per scored TEST entry (single precision)
    <prefix>_entries_signature.npy                   a fingerprint of the scored entries, checked by the second step
    <prefix>_within_type_controls_qc.tsv             r of the quality-only predictor and its shuffled control
    <prefix>_within_type_controls_qc_cvgrid.tsv      its penalty grid on TRAIN half B
    run_info_decode_and_score_quality_<label>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/within_type/decode_and_score_quality.py --atlas tms --model_dir <TMS replicate 1> \\
        --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import (decode_entries_with_folds_hidden, junction_folds, load_splicevi,
                                    read_model_mudata)
from evaluate.within_type.within_type import (OPTIONS, QUALITY_ONLY, WithinTypeScores, output_prefix,
                                              quality_covariates, read_test, read_train, ridge_by_cv)

TAG = "WITHIN-TYPE DECODE"
SETTINGS = setting("evaluation.within_type")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--atlas", required=True, choices=list(SETTINGS["atlases"]))
    parser.add_argument("--model_dir", required=True, help="the SpliceVI replicate")
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--out_dir", required=True)
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.within_type")
    return parser.parse_args()


def main():
    """Reads the entries, decodes SpliceVI, scores the quality-only predictor and writes the outputs."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    label = settings["atlases"][arguments.atlas]["label"]
    os.makedirs(arguments.out_dir, exist_ok=True)
    prefix = output_prefix(arguments.out_dir, label, settings)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_decode_and_score_quality_{label}.json",
                     settings=settings, splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # TRAIN and TEST entries (the quality-only ridge is fitted on all TRAIN cells), and the mouse resamples
    train = read_train(arguments.train_mdata, settings)
    mdata = read_model_mudata(arguments.test_mdata)
    test = read_test(mdata, train, settings)
    log(TAG, f"{label}: {len(train['rows']):,} TRAIN entries, {len(test['rows']):,} TEST entries, "
             f"{test['n_mice']} mice")
    shuffle_levels = settings["atlases"][arguments.atlas]["paper_shuffle_levels"]
    scores = WithinTypeScores(label, test, settings, shuffle_levels)

    # Quality covariates of the TRAIN and TEST cells
    train_quality = quality_covariates(arguments.train_mdata, settings)
    test_quality = quality_covariates(arguments.test_mdata, settings)
    log(TAG, f"quality covariates, TRAIN means {train_quality.mean().round(3).to_dict()}, "
             f"TEST {test_quality.mean().round(3).to_dict()}")

    # SpliceVI at every scored entry, its ATSE's fold hidden, saved for the second step
    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    folds = junction_folds(mdata["splicing"].var, **settings["atse_folds"])
    decoded = decode_entries_with_folds_hidden(model, mdata, test["rows"], test["columns"], folds,
                                               settings["decode_batch"], TAG)
    np.save(f"{prefix}_joint_hidden.npy", decoded)
    np.save(f"{prefix}_entries_signature.npy", test["signature"])
    del model

    # The quality-only predictor, after the shuffles the original run drew for the SpliceVI models
    scores.skip_models(settings["paper_skipped_models"]["decode"])
    grid = []
    name, predicted = ridge_by_cv(scores, train, QUALITY_ONLY, train_quality.values, test_quality.values, settings,
                                  grid)
    log(TAG, f"{name}: CV grid {[(row['setting'], round(row['cv_r_trainB'], 4)) for row in grid]}")
    scores.score(name, predicted)

    # The table, the CV grid and a summary in the log
    table = pd.DataFrame(scores.rows)
    table.to_csv(f"{prefix}_within_type_controls_qc.tsv", sep="\t", index=False)
    pd.DataFrame(grid).to_csv(f"{prefix}_within_type_controls_qc_cvgrid.tsv", sep="\t", index=False)
    log(TAG, "\n" + table[["predictor", "r", "ci_lo", "ci_hi"]].round(4).to_string())
    log(TAG, "done")


if __name__ == "__main__":
    main()

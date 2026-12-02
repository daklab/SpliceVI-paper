"""Two small tables of the held-out population evaluation (Figure 2c and the numbers about it):
    heldout_counts.tsv       the TRAIN and TEST cells of each held-out population
    oracle_threshold.tsv     whether SpliceVI's prediction stays above the population's own TRAIN pseudobulk (oracle)
                             at higher TEST-read thresholds

The second is built from the per-junction tables of score_random_cell.py. Per population, seed and threshold
(oracle_thresholds), it holds r of (predicted - p_bar) with (observed - p_bar) across the junctions whose ATSE has at
least that many TEST reads, for SpliceVI, the oracle and the best pseudobulk from other populations.

Inputs: the TMS TRAIN and TEST MuData, and out_dir/null/loco_perjunction_<key>_rep<seed>.tsv.gz. Outputs:
    out_dir/heldout_counts.tsv
    out_dir/null/oracle_threshold.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/held_out_populations/held_out_summaries.py --test_mdata <TMS test .h5mu> \\
        --train_mdata <TMS train .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.celltypes import tissue_cell_types
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "HELD-OUT SUMMARIES"
SETTINGS = setting("evaluation.held_out_populations")


def cell_counts(train_mdata: str, test_mdata: str, settings) -> pd.DataFrame:
    """TRAIN and TEST cells of each held-out population."""
    labels = {split: tissue_cell_types(read_h5mu_element(path, "obs"))
              for split, path in (("train", train_mdata), ("test", test_mdata))}
    return pd.DataFrame([dict(key=key,
                              heldout=entry["population"],
                              train_cells=int((labels["train"] == entry["population"]).sum()),
                              test_cells=int((labels["test"] == entry["population"]).sum()))
                         for key, entry in settings["populations"].items()])


def oracle_by_threshold(null_dir: str, settings) -> pd.DataFrame:
    """r of SpliceVI, the oracle and the best pseudobulk per population, seed and TEST-read threshold."""
    rows = []

    # The per-junction tables of every population and seed
    paths = sorted(os.path.join(null_dir, f"loco_perjunction_{key}_rep{seed}.tsv.gz")
                   for key in settings["populations"] for seed in settings["seeds"])
    for path in paths:
        junctions = pd.read_csv(path, sep="\t")

        # At each threshold, r of each predictor's departure from the population PSI with the observed one
        for threshold in settings["oracle_thresholds"]:
            kept = junctions[junctions.test_reads >= threshold]
            observed = kept.truth - kept.pbar
            row = dict(key=junctions.key.iloc[0],
                       seed=junctions.seed.iloc[0],
                       min_test_reads=threshold,
                       n_junctions=len(kept))
            for predictor in ("loco_decoder", "oracle", "best_comparator"):
                row[predictor] = float(np.corrcoef(observed, kept[predictor] - kept.pbar)[0, 1])
            rows.append(row)

    table = pd.DataFrame(rows)
    table["loco_minus_oracle"] = table.loco_decoder - table.oracle
    return table


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--out_dir", required=True, help="the evaluation's folder (reads null/)")
    parser.add_argument("--oracle_thresholds", type=int, nargs="+", default=SETTINGS["oracle_thresholds"],
                        help=f"default {SETTINGS['oracle_thresholds']} (evaluation.held_out_populations."
                             "oracle_thresholds)")
    return parser.parse_args()


def main():
    """Writes the cell counts and the oracle comparison by threshold."""
    arguments = parse_arguments()
    settings = dict(SETTINGS, oracle_thresholds=arguments.oracle_thresholds)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_held_out_summaries.json",
                     settings=settings)
    counts = cell_counts(arguments.train_mdata, arguments.test_mdata, settings)
    counts.to_csv(os.path.join(arguments.out_dir, "heldout_counts.tsv"), sep="\t", index=False)
    log(TAG, "\n" + counts.to_string(index=False))

    null_dir = os.path.join(arguments.out_dir, "null")
    by_threshold = oracle_by_threshold(null_dir, settings)
    by_threshold.to_csv(os.path.join(null_dir, "oracle_threshold.tsv"), sep="\t", index=False)
    above = by_threshold.assign(above=by_threshold.loco_minus_oracle > 0).groupby("min_test_reads").above
    log(TAG, "populations x seeds with SpliceVI above the oracle, by threshold:\n"
        + above.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()

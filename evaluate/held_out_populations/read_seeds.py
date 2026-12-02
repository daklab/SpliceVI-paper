"""The reading of the held-out population scores over the three training seeds (Figure 2c).

Per seed and population, the best pseudobulk from other populations is the comparator with the smallest difference
SpliceVI minus comparator over all scored junctions (nearest population in either latent space, the populations of
the same broad cell type in other tissues, the named relative). SpliceVI beats it when the 95% ATSE-bootstrap interval
of that difference lies above 0, and the cell-bootstrap interval is reported beside it. The result holds when SpliceVI
beats the best pseudobulk in at least min_populations_beaten populations in every seed.

Inputs: out_dir/rep<seed>/loco_<key>.tsv of score_held_out.py for every population and seed. Outputs in out_dir:
    reading.tsv            one row per seed and population: the best comparator, both differences and intervals
    reading_summary.tsv    per seed: populations beaten (both bootstraps), populations with SpliceVI ahead, holds

Usage:
    export PYTHONPATH=$PWD
    python evaluate/held_out_populations/read_seeds.py --out_dir <dir>
"""
import argparse
import os

import pandas as pd

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from evaluate.held_out_populations.populations import CELL_DIFFERENCE_PREFIX, COMPARATOR_PREFIXES, DIFFERENCE_PREFIX

TAG = "HELD-OUT READING"
SETTINGS = setting("evaluation.held_out_populations")
OPTIONS = {"min_populations_beaten": ("min_populations_beaten",)}


def differences(scoring_table: str, cell: bool) -> pd.DataFrame:
    """SpliceVI minus each comparator over all scored junctions, with the ATSE-bootstrap (cell=False) or the
    cell-bootstrap interval."""
    table = pd.read_csv(scoring_table, sep="\t")
    table = table[table.junctions == "all junctions"]

    # The difference rows of the chosen bootstrap, named by their comparator
    prefix = CELL_DIFFERENCE_PREFIX if cell else DIFFERENCE_PREFIX
    table = table[table.predictor.str.startswith(prefix)]
    table = table.assign(comparator=table.predictor.str[len(prefix):])

    # Only the pseudobulks of other populations count as comparators
    comparators = table.comparator.apply(lambda name: name.startswith(COMPARATOR_PREFIXES))
    return table[comparators][["heldout", "comparator", "r_junction", "ci_lo", "ci_hi"]]


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out_dir", required=True, help="the evaluation's folder (reads rep<seed>/)")
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.held_out_populations")
    return parser.parse_args()


def main():
    """Reads every population's scores per seed, picks the best comparator and writes the reading."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_read_seeds.json", settings=settings)

    rows = []
    for seed in settings["seeds"]:
        for key in settings["populations"]:
            scoring_table = os.path.join(arguments.out_dir, f"rep{seed}", f"loco_{key}.tsv")
            by_atse, by_cell = differences(scoring_table, False), differences(scoring_table, True)

            # The best comparator: the smallest SpliceVI-minus-comparator difference (ATSE bootstrap)
            best = by_atse.loc[by_atse.r_junction.idxmin()]
            cell = by_cell[by_cell.comparator == best.comparator].iloc[0]

            rows.append(dict(seed=f"rep{seed}",
                             type=key,
                             heldout=best.heldout,
                             best_comparator=best.comparator,
                             diff=best.r_junction,
                             ci_lo=best.ci_lo,
                             ci_hi=best.ci_hi,
                             beats=bool(best.ci_lo > 0),
                             cell_diff=cell.r_junction,
                             cell_ci_lo=cell.ci_lo,
                             cell_ci_hi=cell.ci_hi,
                             cell_beats=bool(cell.ci_lo > 0),
                             point_ahead=bool(best.r_junction > 0)))

    reading = pd.DataFrame(rows)
    reading.to_csv(os.path.join(arguments.out_dir, "reading.tsv"), sep="\t", index=False)

    # Per seed: how many populations SpliceVI beats, and whether the reading holds
    summary = reading.groupby("seed").agg(beats=("beats", "sum"), cell_beats=("cell_beats", "sum"),
                                          point_ahead=("point_ahead", "sum")).reset_index()
    summary["holds_seed"] = summary.beats >= settings["min_populations_beaten"]
    summary.to_csv(os.path.join(arguments.out_dir, "reading_summary.tsv"), sep="\t", index=False)
    log(TAG, "\n" + reading.round(4).to_string(index=False))
    log(TAG, "\n" + summary.to_string(index=False))
    log(TAG, "reading: " + ("holds" if summary.holds_seed.all() else "does not hold"))


if __name__ == "__main__":
    main()

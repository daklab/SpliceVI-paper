#!/usr/bin/env python3
"""The ATSEs of the planted-change test of Figure 1 (evaluate/latents): the n_atses most often observed ATSEs of a
MuData file, with the dominant and second junction of each.

Rule:
    eligible    ATSEs with at least two junctions and reads in at least min_cells cells of the selection file
    chosen      the n_atses eligible ATSEs observed in the largest fraction of cells, the most often observed first
    junctions   the dominant and second junction of each ATSE by population PSI (the junction's reads over the ATSE's
                reads, summed over all cells) of the population file
The original tables chose the ATSEs and ordered the junctions on the training file for TMS and on the test file for AB
(config/settings.yaml, data.planted_atses).

Output: a table with one row per ATSE, the most often observed first: atse (its code, the position of its id among the
sorted ATSE ids), event_id (its id), dom_j and sec_j (the column indices of its dominant and second junction),
obs_frac (the fraction of cells of the selection file with reads in it) and set ("high": the most often observed ATSEs,
as in the original tables).

Hardware: the ATSEs are ordered by observed fraction with numpy's default sort, as in the original run, and ATSEs
observed in the same number of cells come out in an order that depends on the CPU (numpy 1.26 sorts with AVX-512
instructions where the CPU has them). On other hardware the chosen ATSEs and their junctions are the same, but the
row order differs, which changes the subsets that evaluate/latents/fewer_shifts.py takes in that order. The original
tables were made on an AMD EPYC 9254 (with AVX-512, config/settings.yaml data.planted_atses.cpu_constraint) and are
reproduced exactly there. They differ on an Intel Xeon E5-2690 v4 (no AVX-512). Other CPUs with AVX-512 were not
tested.

Usage:
    export PYTHONPATH=$PWD
    python data/select_planted_atses.py --selection_mdata <train .h5mu> --population_mdata <train .h5mu> \\
        --output <run>/data/planted_atses/planted_atses_TMS.csv
    (number of ATSEs and minimum cells: config/settings.yaml, data.planted_atses)
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

from common.arrays import atse_layout, read_h5mu_element, read_layer
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "PLANTED ATSES"


def observed_cells(mdata_path: str, layout: dict) -> tuple:
    """For every ATSE, the number of cells of the file with reads in it, and the number of cells."""
    with h5py.File(mdata_path, "r") as handle:
        atse_reads = read_layer(handle, "cell_by_cluster_matrix")

    # The ATSE total is repeated on every junction of the ATSE, so its first junction tells whether a cell has reads
    first_junctions = layout["order"][layout["bounds"][:-1]]
    observing = np.asarray((atse_reads[:, first_junctions] > 0).sum(0)).ravel()
    return observing, atse_reads.shape[0]


def population_psi(mdata_path: str) -> np.ndarray:
    """The population PSI of every junction: its reads over its ATSE's reads, both summed over all cells of the file."""
    with h5py.File(mdata_path, "r") as handle:
        junction_reads = np.asarray(read_layer(handle, "cell_by_junction_matrix").sum(0)).ravel()
        atse_reads = np.asarray(read_layer(handle, "cell_by_cluster_matrix").sum(0)).ravel()
    return np.divide(junction_reads, atse_reads, out=np.zeros(len(atse_reads)), where=atse_reads > 0)


def choose_atses(observing: np.ndarray, n_cells: int, layout: dict, n_atses: int, min_cells: int) -> np.ndarray:
    """The n_atses most often observed eligible ATSEs, the most often observed first (numpy's default sort, see the
    module docstring)."""
    eligible = np.flatnonzero((layout["n_junctions"] >= 2)
                              & (observing >= min_cells))
    fractions = observing[eligible] / n_cells
    chosen = eligible[np.argsort(-fractions, kind="quicksort")[:n_atses]]

    chosen_fractions = observing[chosen] / n_cells
    log(TAG, f"{len(eligible):,} eligible ATSEs, {len(chosen)} chosen, observed fraction median "
             f"{np.median(chosen_fractions):.3f} [{chosen_fractions.min():.3f}, {chosen_fractions.max():.3f}]")
    return chosen


def atse_table(chosen: np.ndarray, observing: np.ndarray, n_cells: int, layout: dict, psi: np.ndarray) -> pd.DataFrame:
    """One row per chosen ATSE, with its dominant and second junction by population PSI."""
    rows = []
    for atse in chosen:
        junctions = layout["order"][layout["bounds"][atse]:layout["bounds"][atse + 1]]
        by_psi = junctions[np.argsort(-psi[junctions], kind="stable")]
        rows.append(dict(atse=int(atse),
                         event_id=layout["ids"][atse],
                         dom_j=int(by_psi[0]),
                         sec_j=int(by_psi[1]),
                         obs_frac=float(observing[atse] / n_cells),
                         set="high"))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection_mdata", required=True,
                        help="the MuData the ATSEs are chosen on (data.planted_atses.selection_file)")
    parser.add_argument("--population_mdata", required=True,
                        help="the MuData whose population PSI orders the junctions "
                             "(data.planted_atses.population_file)")
    parser.add_argument("--output", required=True, help="the planted ATSE table (.csv)")
    parser.add_argument("--n_atses", type=int, default=setting("data.planted_atses.n_atses"))
    parser.add_argument("--min_cells", type=int, default=setting("data.planted_atses.min_cells"))
    return parser.parse_args()


def main():
    """Choose the ATSEs and their junctions and write the table."""
    arguments = parse_arguments()
    out_dir = os.path.dirname(os.path.abspath(arguments.output))
    write_run_record(out_dir, vars(arguments),
                     file_name=f"run_info_{os.path.basename(arguments.output).split('.')[0]}.json")

    # The ATSE of every junction, and the same junctions in both files
    selection_var = read_h5mu_element(arguments.selection_mdata, "mod/splicing/var")
    population_var = read_h5mu_element(arguments.population_mdata, "mod/splicing/var")

    assert population_var.index.equals(selection_var.index), "the two files have different junctions"

    layout = atse_layout(selection_var)

    # Choose the ATSEs, then order the junctions of each
    observing, n_cells = observed_cells(arguments.selection_mdata, layout)
    chosen = choose_atses(observing, n_cells, layout, arguments.n_atses, arguments.min_cells)
    table = atse_table(chosen, observing, n_cells, layout, population_psi(arguments.population_mdata))

    table.to_csv(arguments.output, index=False)
    log(TAG, f"wrote {arguments.output}: {len(table)} ATSEs")


if __name__ == "__main__":
    main()

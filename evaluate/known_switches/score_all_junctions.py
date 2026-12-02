"""Scores every junction of the positive-control switch ATSEs across AB cell groups (switch classes supplementary
figure, third row).

The ATSEs are the primary set of evaluation.known_switches. Each is decoded with its ATSE fold hidden from the encoder,
as in score_switches.py, and the decoded PSI of all its junctions is kept. In each random half of the TEST animals, a
cell group with enough observing cells in both halves gets the decoder's read-weighted mean over half A (imputed) and
the read-pooled PSI of half B (observed). r across groups is computed per junction and over all junction x group
points of an ATSE, per split, and summarized by the median over splits.

Inputs: a saved SpliceVI model (an AB replicate) and the AB TEST MuData. With --switch_dir (the output folder of
score_switches.py for the same replicate), the scored junctions' decoded PSI, values per split and r are checked
against that script's outputs (logged).
Outputs in out_dir, for replicate <rep>:
    alljunc_cells_rep<rep>.npz        per cell: decoded PSI and reads of every junction, cell group, animal
    alljunc_splits_rep<rep>.tsv.gz    imputed and observed per junction, cell group and split
    alljunc_groups_rep<rep>.tsv       medians over the splits, groups that qualify in enough splits
    alljunc_r_rep<rep>.tsv            r across groups per ATSE (all junctions) and per junction
    run_info_score_all_junctions_rep<rep>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/known_switches/score_all_junctions.py --model_dir <AB replicate> --replicate 1 \\
        --test_mdata <AB test .h5mu> --out_dir <dir> [--switch_dir <score_switches.py output>]
    python evaluate/known_switches/score_all_junctions.py --tables_only --replicate 1 --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.celltypes import tissue_cell_types
from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import (decode_with_folds_hidden, junction_folds, load_splicevi,
                                    read_model_mudata)
from evaluate.known_switches.switches import OPTIONS, atse_table, cell_groups, donor_halves, qualifying_groups

TAG = "ALL JUNCTIONS"
SETTINGS = setting("evaluation.known_switches")


def positive_controls(settings) -> pd.DataFrame:
    """The primary ATSEs of the settings with their scored, other-inclusion and skipping junctions."""
    atses = atse_table(settings)
    return atses[atses.set == "primary"].reset_index(drop=True)


def decode(arguments, settings) -> None:
    """Decodes every junction of the positive-control ATSEs and writes alljunc_cells_rep<rep>.npz."""
    mdata = read_model_mudata(arguments.test_mdata)
    splicing = mdata["splicing"]
    junction_ids = splicing.var.index.astype(str).values
    atse_ids = splicing.var["event_id"].astype(str).values

    # Every junction of each ATSE, in the order of the junction table
    rows = []
    for atse in positive_controls(settings).itertuples():
        atse_id = atse_ids[list(junction_ids).index(atse.junction)]
        for column in np.flatnonzero(atse_ids == atse_id):
            rows.append(dict(event=atse.name,
                             atse_id=atse_id,
                             junction_id=junction_ids[column],
                             col=int(column),
                             scored=junction_ids[column] == atse.junction))
    junctions = pd.DataFrame(rows)
    columns = junctions.col.values
    log(TAG, f"{len(junctions)} junctions in {junctions.event.nunique()} ATSEs")

    # Reads, then the decoded PSI with each ATSE fold hidden
    junction_reads = sp.csr_matrix(splicing.layers["cell_by_junction_matrix"])[:, columns].toarray()
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"])[:, columns].toarray()

    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    fold_of_junction = junction_folds(splicing.var, **settings["atse_folds"])
    decoded = decode_with_folds_hidden(model, mdata, columns, fold_of_junction, settings["decode_batch"], TAG)


    # The per-cell file (the paper's array names)
    np.savez_compressed(
        f"{arguments.out_dir}/alljunc_cells_rep{arguments.replicate}.npz",
        DEC=decoded.astype(np.float32),
        K=junction_reads.astype(np.float32),
        N=atse_reads.astype(np.float32),
        sub=cell_groups(mdata.obs),
        typ=tissue_cell_types(mdata.obs),
        mouse=mdata.obs["mouse.id"].astype(str).values,
        cells=mdata.obs_names.values.astype(str),
        event=junctions.event.values,
        atse_id=junctions.atse_id.values,
        junction_id=junctions.junction_id.values,
        scored=junctions.scored.values,
        fold=fold_of_junction[columns])


def junction_roles(junctions: pd.DataFrame, settings) -> list:
    """The role of each junction: scored inclusion, other inclusion, skipping or other."""
    atses = positive_controls(settings).set_index("name")
    roles = []
    for name, junction in zip(junctions.event, junctions.junction_id):
        atse = atses.loc[name]
        roles.append("scored inclusion" if junction == atse.junction else
                     "other inclusion" if junction == atse.other_inclusion else
                     "skipping" if junction == atse.skipping else "other")
    return roles


def check_scored_decode(cells, junctions, decoded, junction_reads, switch_dir: str, replicate: int, settings) -> None:
    """Logs the largest difference between this decode and score_switches.py's for each scored junction."""
    reference = np.load(f"{switch_dir}/s111_cells_rep{replicate}.npz", allow_pickle=True)
    if not np.array_equal(reference["cells"], cells):
        log(TAG, "check: cell order differs from the scoring file, not compared")
        return

    # Per ATSE: the scored junction's decoded PSI and reads here and in the scoring file
    for name in positive_controls(settings).name:
        j = np.flatnonzero((junctions.event == name).values & junctions.scored.values)[0]
        e = list(reference["events"]).index(name)
        largest = np.abs(decoded[:, j] - reference["DEC"][:, e]).max()
        same_reads = np.array_equal(junction_reads[:, j], reference["K"][:, e])
        log(TAG, f"check {name}: max |decoded - scoring decoded| = {largest:.2e}, reads equal {same_reads}")


def check_scored_values(values: pd.DataFrame, switch_dir: str, replicate: int) -> None:
    """Logs whether the scored junctions' values per split equal score_switches.py's group values."""
    reference = pd.read_csv(f"{switch_dir}/s111_subclass_values_rep{replicate}.tsv", sep="\t")
    merged = values[values.scored].merge(reference[reference.set == "primary"],
                                         left_on=["event", "split", "group"],
                                         right_on=["event", "split", "sub"],
                                         how="outer",
                                         indicator=True)
    log(TAG, f"check against the scoring's group values: rows {merged._merge.value_counts().to_dict()}, "
             f"max |imputed - dec| {np.nanmax(np.abs(merged.imputed - merged.dec)):.2e}, "
             f"max |observed - truth| {np.nanmax(np.abs(merged.observed - merged.truth)):.2e}")


def split_values(junctions, decoded, junction_reads, atse_reads, groups, mice, settings) -> pd.DataFrame:
    """Imputed (half A) and observed (half B) PSI per junction, cell group and split."""
    rows = []
    halves = donor_halves(mice, settings)
    for name in positive_controls(settings).name:
        # The ATSE's junctions (every junction carries the same ATSE reads)
        atse_columns = np.flatnonzero((junctions.event == name).values)
        reads = atse_reads[:, atse_columns]
        if not np.allclose(reads, reads[:, :1]):
            raise ValueError(f"{name}: ATSE read totals differ between junctions")

        # Per split and qualifying group: imputed over half A, observed over half B, for every junction
        for split, half_a_animals in enumerate(halves):
            in_half_a = np.isin(mice, list(half_a_animals))
            for group, half_a, half_b in qualifying_groups(groups, in_half_a, reads[:, 0] > 0,
                                                           settings["min_cells_per_half"]):
                for j in atse_columns:
                    rows.append(dict(
                        event=name,
                        junction_id=junctions.junction_id[j],
                        scored=bool(junctions.scored[j]),
                        role=junctions.role[j],
                        split=split,
                        group=group,
                        cells_a=int(half_a.sum()),
                        cells_b=int(half_b.sum()),
                        imputed=(atse_reads[half_a, j] * decoded[half_a, j]).sum() / atse_reads[half_a, j].sum(),
                        observed=junction_reads[half_b, j].sum() / atse_reads[half_b, j].sum()))
    return pd.DataFrame(rows)


def r_summary(name, junction_id, scored, role, values: pd.DataFrame, groups_plotted: int, min_points: int) -> dict:
    """The median and quartiles over splits of r across groups, for one set of junction x group points (NaN for a
    split with fewer than min_points points or no spread)."""
    def correlation(x, y):
        """Pearson r, or NaN."""
        return float(np.corrcoef(x, y)[0, 1]) if len(x) >= min_points and np.std(x) > 0 and np.std(y) > 0 else np.nan

    per_split = [correlation(split.imputed, split.observed) for _, split in values.groupby("split")]
    return dict(event=name,
                junction_id=junction_id,
                scored=scored,
                role=role,
                r_median=float(np.nanmedian(per_split)),
                r_q25=float(np.nanquantile(per_split, 0.25)),
                r_q75=float(np.nanquantile(per_split, 0.75)),
                splits=len(per_split),
                groups_plotted=groups_plotted)


def r_table(values: pd.DataFrame, group_table: pd.DataFrame, settings) -> pd.DataFrame:
    """r across groups: all junctions of each ATSE together, then each junction."""
    rows = []
    for name in positive_controls(settings).name:
        # All junctions of the ATSE together
        atse_values = values[values.event == name]
        rows.append(r_summary(name, "all", False, "all", atse_values,
                              int(group_table[group_table.event == name].group.nunique()), settings["min_groups"]))

        # Each junction
        for (junction_id, scored, role), junction_values in atse_values.groupby(["junction_id", "scored", "role"],
                                                                                sort=False):
            plotted = group_table[(group_table.event == name) & (group_table.junction_id == junction_id)]
            rows.append(r_summary(name, junction_id, scored, role, junction_values, int(plotted.group.nunique()),
                                  settings["min_groups"]))
    return pd.DataFrame(rows)


def check_scored_r(table: pd.DataFrame, switch_dir: str, replicate: int, settings) -> None:
    """Logs the scored junction's median r next to score_switches.py's decoder r for each ATSE."""
    reference = pd.read_csv(f"{switch_dir}/s111_subclass_rep{replicate}.tsv", sep="\t")
    reference = reference[(reference.set == "primary") & (reference.method == "decoder")]
    reference_r = reference.groupby("event").r_across_subclasses.median()
    for name in positive_controls(settings).name:
        scored_r = table[(table.event == name) & table.scored].r_median.iloc[0]
        log(TAG, f"check r {name}: scored junction {scored_r:.6f} vs scoring {reference_r[name]:.6f}")


def tables(out_dir: str, replicate: int, switch_dir: str | None, settings) -> None:
    """The split, group and r tables of one replicate, from its saved cells file."""
    # The saved cells file, with each junction's role
    cells = np.load(f"{out_dir}/alljunc_cells_rep{replicate}.npz", allow_pickle=True)
    decoded, junction_reads, atse_reads = (cells[key].astype(float) for key in ("DEC", "K", "N"))
    junctions = pd.DataFrame({key: cells[key] for key in ("event", "atse_id", "junction_id", "scored")})
    junctions["role"] = junction_roles(junctions, settings)
    if switch_dir:
        check_scored_decode(cells["cells"], junctions, decoded, junction_reads, switch_dir, replicate, settings)

    # Values per split, then medians per group over the splits in which the group qualifies
    values = split_values(junctions, decoded, junction_reads, atse_reads, cells["sub"], cells["mouse"], settings)
    if switch_dir:
        check_scored_values(values, switch_dir, replicate)

    grouped = values.groupby(["event", "junction_id", "scored", "role", "group"], sort=False)
    group_table = grouped[["imputed", "observed", "cells_a", "cells_b"]].median().join(grouped.size().rename("splits"))
    group_table = group_table.reset_index()
    group_table = group_table[group_table.splits >= settings["all_junctions_min_splits"]]

    # r across groups
    correlations = r_table(values, group_table, settings)
    if switch_dir:
        check_scored_r(correlations, switch_dir, replicate, settings)

    # The three tables
    values.to_csv(f"{out_dir}/alljunc_splits_rep{replicate}.tsv.gz", sep="\t", index=False)
    group_table.to_csv(f"{out_dir}/alljunc_groups_rep{replicate}.tsv", sep="\t", index=False)
    correlations.to_csv(f"{out_dir}/alljunc_r_rep{replicate}.tsv", sep="\t", index=False)
    log(TAG, "\n" + correlations.round(3).to_string(index=False))


def parse_arguments():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", help="saved SpliceVI model (an AB replicate), not needed with --tables_only")
    parser.add_argument("--replicate", type=int, required=True, help="replicate number, used in the output names")
    parser.add_argument("--test_mdata", help="AB TEST MuData (.h5mu), not needed with --tables_only")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--switch_dir", default=None,
                        help="output folder of score_switches.py for the same replicate, to check the scored junctions")
    parser.add_argument("--tables_only", action="store_true", help="rebuild the tables from the saved cells file")
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.known_switches")
    arguments = parser.parse_args()

    # Decoding needs the model and the TEST file
    if not arguments.tables_only and not (arguments.model_dir and arguments.test_mdata):
        parser.error("--model_dir and --test_mdata are needed unless --tables_only is given")
    return arguments


def main():
    """Decodes the junctions (unless --tables_only) and writes the tables."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_score_all_junctions_rep{arguments.replicate}.json", settings=settings,
                     splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))
    if not arguments.tables_only:
        decode(arguments, settings)
    tables(arguments.out_dir, arguments.replicate, arguments.switch_dir, settings)
    log(TAG, "done")


if __name__ == "__main__":
    main()

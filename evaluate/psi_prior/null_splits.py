#!/usr/bin/env python3
"""The null test of the PSI prior supplementary figure (panel a) for one setting, PSI prior strength (kappa) and cell
type: DS between two random halves of one cell type, where every DS junction is a false one.

The cell type is one of the setting's five best-sampled types (psi_prior.best_sampled_types). Its TEST cells are split
n_splits times into two halves balanced by animal (seed split_seed + split), and SpliceVI's DS (the Figure 4 settings:
DM posterior samples) compares the halves at each delta. The DS junctions are counted at each nominal FDR with the
stable-sort rule of common/significance.py.

Outputs in out_dir:
    null_splits/<setting>_k<kappa>_t<type index>.tsv   one row per split, delta and nominal FDR
    null_splits/types_<setting>.tsv                     the five types (written by every job of the setting)

Usage:
    export PYTHONPATH=$PWD
    python evaluate/psi_prior/null_splits.py --setting ABthin --kappa 0.05 --model_dir <model> \\
        --test_mdata <AB test .h5mu> --type_index 0 --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.psi_prior.psi_prior import (SETTINGS, animal_balanced_halves, best_sampled_types, setting_cells,
                                          setting_model, setting_mudata)

TAG = "NULL SPLITS"


def ds_rows(model, mdata, first, second, identity: dict, settings) -> list:
    """For each delta and nominal FDR: the DS junctions between two groups of cells, and the ATSEs they fall in."""
    rule = settings["null_splits"]
    atse_ids = mdata["splicing"].var["event_id"].astype(str).values
    rows = []
    for delta in rule["deltas"]:
        # DS between the two groups, and the junctions observed in both
        table = model.differential_splicing(adata=mdata, idx1=first, idx2=second, delta=delta, silent=True,
                                            **settings["differential_splicing"])
        observed_both = (table.n_obs_group1 > 0) & (table.n_obs_group2 > 0)

        # The DS junctions at each nominal FDR (the original column names: events = ATSEs)
        for fdr in rule["nominal_fdrs"]:
            significant = np.asarray(significant_at_fdr(table.proba_ds, fdr), bool)
            rows.append(dict(identity,
                             n1=len(first),
                             n2=len(second),
                             delta=delta,
                             nominal_fdr=fdr,
                             junctions=len(table),
                             events=len(np.unique(atse_ids)),
                             junctions_observed_both=int(observed_both.sum()),
                             calls=int(significant.sum()),
                             any_call=bool(significant.any()),
                             events_called=len(np.unique(atse_ids[significant])) if significant.any() else 0))
    return rows


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--setting", required=True, choices=list(SETTINGS["settings"]))
    parser.add_argument("--kappa", required=True, help="the model's PSI prior strength, as in the file names (0, 0.02)")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--test_mdata", required=True, help="the TEST file of the setting's atlas")
    parser.add_argument("--type_index", required=True, type=int, choices=range(SETTINGS["null_splits"]["n_types"]))
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Splits one cell type at random and counts the DS junctions between the halves."""
    arguments = parse_arguments()
    settings, rule = SETTINGS, SETTINGS["null_splits"]
    out_dir = os.path.join(arguments.out_dir, "null_splits")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{arguments.setting}_k{arguments.kappa}_t{arguments.type_index}"
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_{stem}.json", settings=settings)

    # The setting's cells, its five best-sampled types and the chosen one
    mdata = setting_mudata(arguments.test_mdata, arguments.setting, settings)
    cell_types, animals = setting_cells(mdata)
    types = best_sampled_types(cell_types, animals, settings)
    types.to_csv(os.path.join(out_dir, f"types_{arguments.setting}.tsv"), sep="\t", index=False)
    cell_type = types.type.iloc[arguments.type_index]
    cells = np.flatnonzero(cell_types == cell_type)
    log(TAG, f"{arguments.setting} kappa {arguments.kappa}: type {arguments.type_index} {cell_type}, {len(cells)} "
             f"cells, {len(np.unique(animals[cells]))} mice")

    model = setting_model(arguments.model_dir, mdata, arguments.setting, settings)

    # DS between the halves of every split
    rows = []
    for split in range(rule["n_splits"]):
        first, second = animal_balanced_halves(cells, animals, rule["split_seed"] + split)
        identity = dict(setting=arguments.setting, kappa=float(arguments.kappa), type=cell_type, split=split)
        rows += ds_rows(model, mdata, first, second, identity, settings)
        counts = [row["calls"] for row in rows if row["split"] == split and row["delta"] == rule["deltas"][0]
                  and row["nominal_fdr"] in (0.05, 0.1)]
        log(TAG, f"split {split}: DS junctions at FDR 0.05 / 0.1 (delta {rule['deltas'][0]}): {counts}")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{stem}.tsv"), sep="\t", index=False)
    log(TAG, "done")


if __name__ == "__main__":
    main()

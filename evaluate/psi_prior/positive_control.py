#!/usr/bin/env python3
"""The positive control of the null test (PSI prior supplementary figure, panel a) for one setting: DS between the
first halves of split 0 of two DIFFERENT best-sampled cell types, with the model without a PSI prior (kappa 0). Unlike
the null test, these comparisons have real differences, so the DS test should find junctions.

The halves and the DS settings are those of null_splits.py. The pairs of type indices are in the settings
(evaluation.psi_prior.positive_control.pairs).

The DS tests sample from the model, so the random seed (evaluation.psi_prior.positive_control.seed) is set before each
test and a rerun repeats exactly. The original run did not set it, and its counts differ from a seeded run by a few
percent: the current figure panel cannot be reproduced exactly (README.md).

Output: <out_dir>/positive_control/<setting>_posctrl.tsv, one row per pair, delta and nominal FDR (with the largest DS
probability).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/psi_prior/positive_control.py --setting TMS --model_dir <kappa 0 model> --test_mdata <test .h5mu> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scvi

from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.psi_prior.psi_prior import (SETTINGS, animal_balanced_halves, best_sampled_types, setting_cells,
                                          setting_model, setting_mudata)

TAG = "POSITIVE CONTROL"


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--setting", required=True, choices=list(SETTINGS["settings"]))
    parser.add_argument("--model_dir", required=True, help="the setting's model without a PSI prior (kappa 0)")
    parser.add_argument("--test_mdata", required=True, help="the TEST file of the setting's atlas")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """DS between the split-0 halves of the configured pairs of cell types."""
    arguments = parse_arguments()
    settings, rule = SETTINGS, SETTINGS["null_splits"]
    out_dir = os.path.join(arguments.out_dir, "positive_control")
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_{arguments.setting}.json", settings=settings)

    # The setting's cells, its best-sampled types and the model
    mdata = setting_mudata(arguments.test_mdata, arguments.setting, settings)
    cell_types, animals = setting_cells(mdata)
    types = best_sampled_types(cell_types, animals, settings).type.tolist()
    model = setting_model(arguments.model_dir, mdata, arguments.setting, settings)

    rows = []
    for index_a, index_b in settings["positive_control"]["pairs"][arguments.setting]:
        # The first half of split 0 of each of the two cell types
        first = animal_balanced_halves(np.flatnonzero(cell_types == types[index_a]), animals, rule["split_seed"])[0]
        second = animal_balanced_halves(np.flatnonzero(cell_types == types[index_b]), animals, rule["split_seed"])[0]

        for delta in rule["deltas"]:
            # DS between them (the same seed for every test), and the junctions observed in both
            scvi.settings.seed = settings["positive_control"]["seed"]
            table = model.differential_splicing(adata=mdata, idx1=first, idx2=second, delta=delta, silent=True,
                                                **settings["differential_splicing"])
            observed_both = (table.n_obs_group1 > 0) & (table.n_obs_group2 > 0)

            # The DS junctions at each nominal FDR
            for fdr in rule["nominal_fdrs"]:
                significant = np.asarray(significant_at_fdr(table.proba_ds, fdr), bool)
                rows.append(dict(setting=arguments.setting,
                                 kappa=0.0,
                                 type1=types[index_a],
                                 type2=types[index_b],
                                 n1=len(first),
                                 n2=len(second),
                                 delta=delta,
                                 nominal_fdr=fdr,
                                 junctions=len(table),
                                 junctions_observed_both=int(observed_both.sum()),
                                 calls=int(significant.sum()),
                                 max_proba_ds=float(table.proba_ds.max())))

        counts = [row["calls"] for row in rows if row["type1"] == types[index_a] and row["type2"] == types[index_b]
                  and row["delta"] == rule["deltas"][0] and row["nominal_fdr"] == 0.05]
        log(TAG, f"{types[index_a]} vs {types[index_b]}: DS junctions at delta {rule['deltas'][0]}, FDR 0.05 = "
                 f"{counts}")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{arguments.setting}_posctrl.tsv"), sep="\t", index=False)
    log(TAG, "done")


if __name__ == "__main__":
    main()

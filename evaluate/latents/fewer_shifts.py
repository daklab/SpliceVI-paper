#!/usr/bin/env python3
"""The planted-change test of Figure 1c with fewer shifted ATSEs (20 and 200 instead of 2,000), SpliceVI only. The
shifted ATSEs are a random subset of the main test's 2,000 of each atlas, so they keep its selection rule. The
planted cells, the redraw and the shift (0.1) are the main test's.

    atses   -> <out_dir>/events_<DS>_n<n>.csv, the subsets (rows in the main table's order)
    (then export_latents.py --model_kind splicevi --model_dir <SpliceVI replicate 1> --dataset <DS> --test_mdata ...
     --train_mdata ... --content_only_mdata ... --planted_atses <out_dir>/events_<DS>_n<n>.csv --n_planted_atses <n>
     --inputs planted_d0.1 --out <out_dir>/emb/<DS>_splicevi_n<n>.npz, as in evaluate/latents/README.md)
    score   the AUROC of planted vs other cells (out-of-fold, folds of whole animals) with its interval over animals
            and the permutation chance level, on all TEST cells, joint and splicing latent spaces, with the main
            test's values beside it -> <out_dir>/planted_fewer.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/fewer_shifts.py atses --planted_atses TMS=<main TMS table> AB=<main AB table> \\
        --out_dir <dir>
    python evaluate/latents/fewer_shifts.py score --main_tables <score_latents.py tables> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.score_fair_test import score
from evaluate.latents.score_latents import load

TAG = "FEWER SHIFTS"
SETTINGS = setting("evaluation.latents")


def subsets(planted_atses: dict, out_dir: str, settings) -> None:
    """The random subsets of each atlas's shifted ATSEs (one permutation per atlas, its first n kept)."""
    rule = settings["fewer_shifts"]
    for prefix, path in planted_atses.items():
        atses = pd.read_csv(path)

        assert len(atses) == settings["export"]["n_planted_atses"], (path, len(atses))

        # One permutation per atlas, each subset its first n (written in the main table's order)
        order = np.random.default_rng(rule["seed"]).permutation(len(atses))
        for n in rule["sizes"]:
            atses.iloc[np.sort(order[:n])].to_csv(os.path.join(out_dir, f"events_{prefix}_n{n}.csv"), index=False)
            log(TAG, f"{prefix} {n}: observed fraction median {atses.iloc[order[:n]].obs_frac.median():.3f} "
                     f"(all 2,000: {atses.obs_frac.median():.3f})")


def score_subsets(main_tables: str, out_dir: str, settings) -> pd.DataFrame:
    """The AUROC rows of every atlas, size and latent space, with the main test's row of the same latent space."""
    rule = settings["fewer_shifts"]
    delta = rule["delta"]   # the planted shift scored (the permutation chance level is computed at chance_delta)
    model = settings["models"][rule["model"]]

    # Every atlas, size and latent space, on all TEST cells
    rows = []
    for prefix, dataset in settings["datasets"].items():
        for n in rule["sizes"]:
            path = os.path.join(out_dir, "emb", f"{prefix}_{rule['model']}_n{n}.npz")
            if not os.path.exists(path):
                continue
            data = load(path)
            cells = np.ones(len(data["label"]), bool)
            for embedding in ("joint", "splicing"):
                measures = score(data, f"{embedding}__planted_d{delta}", cells, delta, settings)
                rows.append(dict(dataset=dataset,
                                 model=model,
                                 embedding=embedding,
                                 cells="all",
                                 n_shifted=n,
                                 delta=delta,
                                 **measures))
                log(TAG, f"{dataset} {n} {embedding}: AUROC {measures['auroc']:.3f}")
    table = pd.DataFrame(rows)

    # The main test's row of the same latent space (2,000 shifted ATSEs)
    main = pd.read_csv(os.path.join(main_tables, "planted.tsv"), sep="\t")
    main = main[(main.model == model) & (main.cells == "all") & (main.delta == delta)][
        ["dataset", "embedding", "auroc", "ci_lo", "ci_hi", "chance95"]]
    main = main.add_suffix("_2000").rename(columns={"dataset_2000": "dataset", "embedding_2000": "embedding"})
    return table.merge(main, on=["dataset", "embedding"], how="left")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["atses", "score"])
    parser.add_argument("--planted_atses", nargs="+", help="atses: <prefix>=<the main test's planted ATSE table>")
    parser.add_argument("--main_tables", help="score: the main test's tables (planted.tsv of score_latents.py)")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    if arguments.step == "atses" and not arguments.planted_atses:
        parser.error("atses needs --planted_atses")
    if arguments.step == "score" and not arguments.main_tables:
        parser.error("score needs --main_tables")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(os.path.join(arguments.out_dir, "emb"), exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_fewer_shifts_{arguments.step}.json",
                     settings=SETTINGS["fewer_shifts"])
    if arguments.step == "atses":
        subsets(dict(item.split("=", 1) for item in arguments.planted_atses), arguments.out_dir, SETTINGS)
    else:
        score_subsets(arguments.main_tables, arguments.out_dir, SETTINGS).to_csv(
            os.path.join(arguments.out_dir, "planted_fewer.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()

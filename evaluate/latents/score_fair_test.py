"""Scores the planted-change test on the ATSEs inside tuVI / TRVI's input (Figure 1c open markers, Figure 1e and
their numbers): how well each model's latent space tells planted cells apart from the others, on the cells tuVI and
TRVI embed.

The measures are the main test's (score_latents.py): out-of-fold AUROC with its 95% interval over animals, and at the
chance shift the permutation chance level within cell type and animal.

    inside   tuVI, TRVI and SpliceVI on the shifted ATSEs inside the input, beside the main test's values
             -> planted_tu_events.tsv
    more     scQuint and LeafletFA (live programs) on the same ATSEs, and on the main test's ATSEs on the same cells
             -> planted_tu_events_more.tsv (and emb/<DS>_leafletfa_live.npz)
    draws    SpliceVI, tuVI and TRVI on each random draw of the eligible ATSEs, at the chance shift
             -> draws/draws_auroc.tsv, draws/draws_summary.tsv

Inputs, in --fair_test_dir (the folder of fair_test_atses.py): emb/<DS>_<model>.npz (export_latents.py with the
shifted ATSEs, and embed_scquint.py), inputs/<DS>_TEST_obs.npz (its counts), leafletfa/<DS>/factors_<input>.npz
(LeafletFA's projection of the inputs with its fit frozen) and draws/emb/<DS>_<model>_draw<k>.npz. Also the main
test's embeddings, planted.tsv and the LeafletFA fits.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/score_fair_test.py inside --fair_test_dir <dir> --main_tables <score_latents.py tables>
    python evaluate/latents/score_fair_test.py more --fair_test_dir <dir> --main_embeddings <dir> --fits_dir <dir>
    python evaluate/latents/score_fair_test.py draws --fair_test_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.score_latents import leafletfa_live, load
from evaluate.latents.scoring import planted_auroc

TAG = "FAIR TEST"
SETTINGS = setting("evaluation.latents")
KEYS = ["dataset", "model", "embedding", "cells", "delta"]
CELLS = "crec_cells"   # the cells tuVI and TRVI embed (the name of that cell set in the tables)


def score(data: dict, key: str, cells, delta: float, settings) -> dict:
    """The planted-change measures of one embedding (data[key]) on the given cells."""
    planted, animals = data["planted"].astype(int)[cells], data["mouse"].astype(str)[cells]

    # The groups the chance level permutes labels within: cell type and animal (the folds are whole animals)
    groups = np.char.add(np.char.add(data["label"].astype(str)[cells], "||"), animals)
    embedding = np.asarray(data[key], np.float64)[cells]
    return planted_auroc(embedding, planted, animals, groups, delta, settings)[0]


def model_cells(directory: str, dataset: str, suffix: str = "") -> np.ndarray:
    """The cells tuVI and TRVI embed, from the tuVI embedding file."""
    return load(os.path.join(directory, "emb", f"{dataset}_tuvi{suffix}.npz"))["in_model"]


def inside(arguments, settings) -> pd.DataFrame:
    """tuVI, TRVI and SpliceVI on the shifted ATSEs inside the input, every latent space and shift, with the main
    test's values beside them."""
    rows = []
    for prefix, dataset in settings["datasets"].items():
        cells = model_cells(arguments.fair_test_dir, prefix)
        for model in settings["fair_test"]["inside_models"]:
            path = os.path.join(arguments.fair_test_dir, "emb", f"{prefix}_{model}.npz")
            if not os.path.exists(path):
                continue
            data = load(path)

            # Every latent space and shift
            for embedding in sorted({key.split("__")[0] for key in data if "__" in key}):
                for delta in settings["planted_deltas"]:
                    rows.append(dict(dataset=dataset,
                                     model=settings["models"][model],
                                     embedding=embedding,
                                     cells=CELLS,
                                     delta=delta,
                                     **score(data, f"{embedding}__planted_d{delta}", cells, delta, settings)))
                    log(TAG, f"{rows[-1]}")

    # The main test's values beside them
    main = pd.read_csv(os.path.join(arguments.main_tables, "planted.tsv"), sep="\t")
    return pd.DataFrame(rows).merge(main, on=KEYS, how="left", suffixes=("_tu_events", "_record"))


def leafletfa_projection(arguments, prefix: str, dataset: str, settings) -> dict:
    """LeafletFA's latent space of the shifted inputs (its fit frozen, cells re-ordered as the TEST file): the log
    program weights centered per cell, restricted to the live programs and centered again."""
    labels = load(os.path.join(arguments.fair_test_dir, "inputs", f"{prefix}_TEST_obs.npz"))

    # The fit's live programs
    seed = settings["leafletfa"]["seeds"][0]
    fit = os.path.join(arguments.fits_dir, dataset, settings["leafletfa"]["fit"].format(seed=seed))
    live = np.flatnonzero(np.load(os.path.join(fit, "fit", "fit.npz"))["phi"].mean(0)
                          > settings["leafletfa"]["live_min_phi"])

    out = {key: labels[key] for key in ("cells", "label", "mouse", "planted")}
    position = {cell: i for i, cell in enumerate(labels["cells"].astype(str))}
    for delta in settings["planted_deltas"]:
        name = f"planted_d{delta}"

        # The program weights of the shifted input, in the TEST file's cell order
        factors = load(os.path.join(arguments.fair_test_dir, "leafletfa", prefix, f"factors_{name}.npz"))
        order = np.array([position[cell] for cell in factors["cell_id"].astype(str)])
        phi = np.empty_like(factors["phi"])
        phi[order] = factors["phi"]

        # Log weights centered per cell, live programs only, centered again
        values = np.log(np.clip(phi, 1e-6, None))
        values = (values - values.mean(1, keepdims=True))[:, live]
        out[f"splicing__{name}"] = (values - values.mean(1, keepdims=True)).astype(np.float32)

    log(TAG, f"{dataset}: LeafletFA live programs {[int(i) + 1 for i in live]}")
    return out


def more(arguments, settings) -> pd.DataFrame:
    """scQuint and LeafletFA on the shifted ATSEs inside the input and on the main test's ATSEs, on the same cells."""
    rows = []
    for prefix, dataset in settings["datasets"].items():
        cells = model_cells(arguments.fair_test_dir, prefix)
        labels = load(os.path.join(arguments.fair_test_dir, "inputs", f"{prefix}_TEST_obs.npz"))

        # LeafletFA's latent space on this test's input (saved) and on the main test's
        live = leafletfa_projection(arguments, prefix, dataset, settings)
        np.savez_compressed(os.path.join(arguments.fair_test_dir, "emb", f"{prefix}_leafletfa_live.npz"), **live)
        main_live = leafletfa_live(arguments.fits_dir, prefix, dataset, settings["leafletfa"]["seeds"][0], settings)[0]

        # Each method on both ATSE sets
        for name, this_test, main_test in (
                ("scQuint", load(os.path.join(arguments.fair_test_dir, "emb", f"{prefix}_scquint.npz")),
                 load(os.path.join(arguments.main_embeddings, f"{prefix}_scquint.npz"))),
                (settings["leafletfa_live_name"], live, main_live)):
            for atse_set, data in (("tu_events", this_test), ("record", main_test)):
                assert np.array_equal(data["cells"].astype(str), labels["cells"].astype(str)) and \
                    np.array_equal(data["planted"], labels["planted"]), f"{name} {atse_set}: cells differ"

                for delta in settings["planted_deltas"]:
                    rows.append(dict(dataset=dataset,
                                     model=name,
                                     embedding="splicing",
                                     cells=CELLS,
                                     atse_set=atse_set,
                                     delta=delta,
                                     **score(data, f"splicing__planted_d{delta}", cells, delta, settings)))
                    log(TAG, f"{rows[-1]}")

    # The two ATSE sets side by side
    table = pd.DataFrame(rows)
    this_test = table[table.atse_set == "tu_events"].drop(columns="atse_set")
    main_test = table[table.atse_set == "record"].drop(columns="atse_set")
    return this_test.merge(main_test, on=KEYS, suffixes=("_tu_events", "_record"))


def draws(arguments, settings) -> tuple:
    """SpliceVI, tuVI and TRVI on each random draw at the chance shift, and per dataset and model the mean, range
    and number of draws, with whether SpliceVI is ahead of tuVI / TRVI (and its interval above theirs) in every
    draw."""
    fair_test = settings["fair_test"]
    delta = settings["chance_delta"]
    folder = os.path.join(arguments.fair_test_dir, "draws")

    # Each model on each draw
    rows = []
    for prefix, dataset in settings["datasets"].items():
        for draw in range(1, fair_test["draws"]["n"] + 1):
            cells = model_cells(folder, prefix, f"_draw{draw}")
            for model in fair_test["draw_models"]:
                data = load(os.path.join(folder, "emb", f"{prefix}_{model}_draw{draw}.npz"))
                rows.append(dict(dataset=dataset,
                                 draw=draw,
                                 model=settings["models"][model],
                                 embedding="splicing",
                                 cells=CELLS,
                                 n_events=fair_test["draws"]["size"],
                                 delta=delta,
                                 **score(data, f"splicing__planted_d{delta}", cells, delta, settings)))
                log(TAG, f"{rows[-1]}")
    table = pd.DataFrame(rows)

    # Per dataset and model: mean, range and number of draws
    summary = table.groupby(["dataset", "model"], sort=False).auroc.agg(["mean", "min", "max", "size"]).reset_index()

    # Whether SpliceVI is ahead of each compared model (and its interval above theirs) in every draw
    splicevi = settings["models"][fair_test["splicevi"]]
    for dataset in settings["datasets"].values():
        mine = table[(table.dataset == dataset) & (table.model == splicevi)].set_index("draw")
        for model in [settings["models"][name] for name in fair_test["compared_with"]]:
            other = table[(table.dataset == dataset) & (table.model == model)].set_index("draw")
            at = (summary.dataset == dataset) & (summary.model == model)
            summary.loc[at, "splicevi_ahead_every_draw"] = bool((mine.auroc.loc[other.index] > other.auroc).all())
            summary.loc[at, "splicevi_ci_above_every_draw"] = bool((mine.ci_lo.loc[other.index] > other.ci_hi).all())
    return table, summary


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["inside", "more", "draws"])
    parser.add_argument("--fair_test_dir", required=True)
    parser.add_argument("--main_tables", help="inside: the folder of the main test's tables (planted.tsv)")
    parser.add_argument("--main_embeddings", help="more: the main test's embeddings (<DS>_scquint.npz)")
    parser.add_argument("--fits_dir", help="more: the LeafletFA fits (<dataset>/<fit>/fit/fit.npz)")
    return parser.parse_args()


def main():
    """Runs one step and writes its tables."""
    arguments = parse_arguments()
    settings = SETTINGS
    write_run_record(arguments.fair_test_dir, vars(arguments),
                     file_name=f"run_info_score_fair_test_{arguments.step}.json", settings=settings)
    if arguments.step == "inside":
        inside(arguments, settings).to_csv(os.path.join(arguments.fair_test_dir, "planted_tu_events.tsv"), sep="\t",
                                           index=False)
    elif arguments.step == "more":
        more(arguments, settings).to_csv(os.path.join(arguments.fair_test_dir, "planted_tu_events_more.tsv"), sep="\t",
                                         index=False)
    else:
        table, summary = draws(arguments, settings)
        table.to_csv(os.path.join(arguments.fair_test_dir, "draws", "draws_auroc.tsv"), sep="\t", index=False)
        summary.to_csv(os.path.join(arguments.fair_test_dir, "draws", "draws_summary.tsv"), sep="\t", index=False)
    log(TAG, "done")


if __name__ == "__main__":
    main()

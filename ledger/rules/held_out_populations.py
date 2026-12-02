"""Ledger numbers of the held-out population evaluation (evaluate/held_out_populations/): how well SpliceVI predicts
the junction usage of a TMS tissue-cell type population left out of its training (Figure 2c), as r across junctions
of the predicted and the observed departure from the PSI of the other populations, on the population's TEST cells,
for three training seeds."""
import numpy as np
import pandas as pd

from common.config import get, load_config, setting
from ledger.ledger_rows import Number, count, decimal, one_row

# The held-out populations (keys of evaluation.held_out_populations.populations) -> the macros' population name
POPULATIONS = {
    "spleenB": "SpleenB",
    "heartEndo": "HeartEndo",
    "diaphMuscle": "Diaphragm",
    "tongueKera": "TongueKer",
}

# The predictor labels of the scoring tables: SpliceVI trained without the population, and the null that decodes
# each cell from the latent of a random TRAIN cell of another population
DECODER = "LOCO decoder"
NULL = "null (random training cell)"

SCORE = ("r across the junctions whose ATSE has enough TEST reads in the population, of the predicted and the observed "
         "departure from the PSI of the other populations' TRAIN cells")


def population_keys(settings) -> list:
    """The held-out populations, which must be those of the settings."""
    keys = list(settings["populations"])

    assert sorted(keys) == sorted(POPULATIONS), keys

    return keys


def decoder_r(sources, key: str, seed: int) -> float:
    """SpliceVI's r on all scored junctions of one population, for the model of one training seed."""
    scores = sources.table("held_out_populations.scores", {"key": key, "seed": seed})
    return float(one_row(scores, junctions="all junctions", predictor=DECODER).r_junction)


def null_r(sources, key: str, seed: int) -> float:
    """The null's r on all scored junctions of one population and training seed (ATSE-bootstrap rows, where the point
    estimate is the plain r)."""
    scores = sources.table("held_out_populations.random_cell", {"key": key, "seed": seed})
    values = scores[(scores.bootstrap == "event") & (scores.kind == "r") & (scores.predictor == NULL)].value

    # The null's r is written twice, both rows the same
    assert len(values) >= 1 and values.nunique() == 1, (key, seed, values.tolist())

    return float(values.iloc[0])


def range_numbers(name: str, by_population: pd.Series, what: str, sources: tuple) -> list:
    """The lowest and highest of a mean over seeds across the held-out populations."""
    lowest, highest = by_population.min(), by_population.max()
    return [Number(f"{name}Min", lowest, decimal(lowest), "r",
                   f"The lowest over the held-out TMS populations of {what}", sources),
            Number(f"{name}Max", highest, decimal(highest), "r",
                   f"The highest over the held-out TMS populations of {what}", sources)]


def r_numbers(sources, settings) -> list:
    """SpliceVI's r and the null's r per population (mean over the seeds), lowest and highest over the populations."""
    keys, seeds = population_keys(settings), settings["seeds"]

    # The mean over the training seeds per population
    decoder = pd.Series({key: np.mean([decoder_r(sources, key, seed) for seed in seeds]) for key in keys})
    null = pd.Series({key: np.mean([null_r(sources, key, seed) for seed in seeds]) for key in keys})

    return (range_numbers("LocoR", decoder,
                          f"SpliceVI's {SCORE}, with the model trained without the population (mean over "
                          f"{len(seeds)} training seeds)", ("held_out_populations.scores",))
            + range_numbers("LocoNullR", null,
                            f"the same r of a null that decodes each TEST cell of the population from the latent of a "
                            f"random TRAIN cell of another population (mean over {len(seeds)} training seeds)",
                            ("held_out_populations.random_cell",)))


def gain_numbers(sources, settings) -> list:
    """The smallest and largest difference between SpliceVI and the best pseudobulk, over populations and seeds."""
    reading = sources.table("held_out_populations.reading")

    assert len(reading) == len(settings["populations"]) * len(settings["seeds"]), len(reading)

    # The smallest and largest difference
    what = ("difference between SpliceVI's r and the r of the best TRAIN pseudobulk from other populations, over the "
            "held-out TMS populations and training seeds")
    lowest, highest = reading["diff"].min(), reading["diff"].max()
    return [Number("LocoGainMin", lowest, decimal(lowest), "r", f"The smallest {what}", "held_out_populations.reading"),
            Number("LocoGainMax", highest, decimal(highest), "r", f"The largest {what}",
                   "held_out_populations.reading")]


def cell_numbers(sources, settings) -> list:
    """The TEST cells of each held-out population."""
    counts = sources.table("held_out_populations.counts").set_index("key")
    names = get(load_config(), "figure_inputs.inputs.fig2.loco_types")   # the populations' names in the figures

    found = []
    for key in population_keys(settings):
        cells = int(counts.loc[key, "test_cells"])

        assert counts.loc[key, "heldout"] == settings["populations"][key]["population"], key

        found.append(Number(f"LocoTestCells{POPULATIONS[key]}", cells, count(cells), "cells",
                            f"{names[key]}: the TEST cells of the held-out TMS population, which are scored",
                            "held_out_populations.counts"))
    return found


def numbers(sources) -> list:
    """The held-out population numbers."""
    settings = setting("evaluation.held_out_populations")
    return r_numbers(sources, settings) + gain_numbers(sources, settings) + cell_numbers(sources, settings)

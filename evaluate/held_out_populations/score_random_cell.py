"""Compares SpliceVI's prediction for a held-out population with a prediction that knows nothing about the population
(the null of the held-out population supplementary figure), for one held-out population and one training seed (TMS).

The null decodes each of the population's TEST cells from the latent of one TRAIN cell of another population, drawn at
random (posterior mean, computed from that cell's own full input). Nothing of the held-out cell is used. The null is
scored as score_held_out.py scores the decoder, beside SpliceVI (every ATSE's fold hidden, as there), the seed's best
pseudobulk from other populations (reading.tsv of read_seeds.py) and the population's own TRAIN pseudobulk (oracle).
Each r and the differences SpliceVI minus null and null minus best pseudobulk have intervals from resampling ATSEs and
from resampling the population's TEST cells. SpliceVI's r is checked against the scoring's table of the same seed.

Inputs: the model trained without the population, the TMS TRAIN and TEST MuData, and in out_dir the outputs of
score_held_out.py and read_seeds.py. Outputs in out_dir/null/:
    loco_null_<key>_rep<seed>.tsv              r and the differences, with both intervals
    loco_perjunction_<key>_rep<seed>.tsv.gz    one row per scored junction: TEST reads, observed PSI, p_bar, predictions
    run_info_score_random_cell_<key>_rep<seed>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/held_out_populations/score_random_cell.py --population spleenB --seed 1 \\
        --model_dir <model without the population> --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import (decode_with_folds_hidden, junction_folds, load_splicevi, read_model_mudata,
                                    register_mudata)
from evaluate.held_out_populations.populations import (DECODER, ORACLE, RANDOM_CELL_OPTIONS, atse_bootstrap_samples,
                                                       atse_sums, best_comparator_profile, bootstrap_r, cell_bootstrap,
                                                       decode_from_latents, entry_values, latent_means, pseudobulk_of,
                                                       r_of_sums, read_held_out_entries, read_train_pseudobulks,
                                                       read_weighted_mean, scored_junctions)

TAG = "HELD-OUT RANDOM CELL"
SETTINGS = setting("evaluation.held_out_populations")
NULL = "null (random training cell)"


def random_cell_latents(model, train_mdata_path: str, train: dict, n_cells: int, settings) -> np.ndarray:
    """One latent per held-out TEST cell: the joint latent mean of a random TRAIN cell of another population."""
    train_mdata = register_mudata(model, read_model_mudata(train_mdata_path), setting("evaluation.splicevi_setup"))
    donors = np.random.default_rng(settings["null_seed"]).choice(np.flatnonzero(train["kept"]), n_cells, replace=True)

    # The drawn TRAIN cells in file order, batched as in the paper's run (a cell drawn twice is repeated in place)
    order = np.argsort(donors, kind="stable")
    means = latent_means(model, train_mdata, donors[order], settings["decode_batch"])
    latents = np.zeros((n_cells, means.shape[1]), np.float32)
    latents[order] = means
    return latents


def result_rows(identity: dict, entries: dict, population_psi, table: dict, settings) -> list:
    """r of each predictor and the two differences, with ATSE-bootstrap and then cell-bootstrap intervals."""
    scored = scored_junctions(entries, settings)
    n_junctions = int(scored.sum())
    resamples = atse_bootstrap_samples(entries, scored, settings)
    sums = {name: atse_sums(entries, population_psi, by_junction, scored) for name, (by_junction, _) in table.items()}
    pairs = ((DECODER, NULL), (NULL, next(name for name in table if name.startswith("best comparator"))))
    rows = []

    def row(predictor, kind, value, samples, bootstrap):
        """One table row: the value with its 95% bootstrap interval."""
        return dict(**identity,
                    predictor=predictor,
                    kind=kind,
                    value=value,
                    ci_lo=float(np.nanpercentile(samples, 2.5)),
                    ci_hi=float(np.nanpercentile(samples, 97.5)),
                    n_junctions=n_junctions,
                    bootstrap=bootstrap)

    # ATSE bootstrap (labelled "event" in the tables)
    for name in table:
        samples = np.array([r_of_sums(sums[name][sample]) for sample in resamples])
        rows.append(row(name, "r", r_of_sums(sums[name]), samples, "event"))

    # The differences of SpliceVI and the null, and of the null and the best pseudobulk
    for first, second in pairs:
        samples = np.array([r_of_sums(sums[first][sample]) - r_of_sums(sums[second][sample]) for sample in resamples])
        rows.append(row(f"DIFF {first} minus {second}", "diff", r_of_sums(sums[first]) - r_of_sums(sums[second]),
                        samples, "event"))

    # Cell bootstrap: the decoders' means are recomputed over the resampled cells
    by_resample = pd.DataFrame([{name: bootstrap_r(entries, population_psi, by_junction, by_entry, resample)
                                 for name, (by_junction, by_entry) in table.items()}
                                for resample in cell_bootstrap(entries, settings)])
    for name in table:
        rows.append(row(name, "r", float(by_resample[name].mean()), by_resample[name], "cell"))

    for first, second in pairs:
        differences = by_resample[first] - by_resample[second]
        rows.append(row(f"DIFF {first} minus {second}", "diff", float(differences.mean()), differences, "cell"))
    return rows


def check_against_scoring(rows: pd.DataFrame, scoring_table: str, best: str) -> None:
    """Logs SpliceVI's, the best pseudobulk's and the oracle's r next to the scoring's values for the same seed."""
    stored = pd.read_csv(scoring_table, sep="\t")
    stored = stored[stored.junctions == "all junctions"].set_index("predictor").r_junction
    by_atse = rows[rows.bootstrap == "event"].set_index("predictor").value
    for name, here, there in (("SpliceVI", by_atse[DECODER], stored[DECODER]),
                              ("best", by_atse[f"best comparator: {best}"], stored[best]),
                              ("oracle", by_atse[ORACLE], stored[ORACLE])):
        log(TAG, f"check {name}: recomputed {here:.6f} vs scoring {there:.6f} (difference {here - there:.1e})")


def per_junction_table(var, entries: dict, train: dict, table: dict, profiles: dict, key: str, seed: str,
                       best: str, settings) -> pd.DataFrame:
    """One row per scored junction: TEST reads, observed PSI, p_bar and the four predictions."""
    junctions = np.flatnonzero(scored_junctions(entries, settings))
    rows = pd.DataFrame(dict(
        junction_id=var.index.astype(str)[junctions],
        event_id=var["event_id"].astype(str).values[junctions],
        gene=var["gene_name"].astype(str).values[junctions],
        test_reads=entries["test_atse_reads"][junctions],
        truth=entries["observed"][junctions],
        pbar=train["population_psi"][junctions],
        loco_decoder=table[DECODER][0][junctions],
        null=table[NULL][0][junctions],
        best_comparator=profiles["best"][junctions],
        oracle=profiles["oracle"][junctions]))
    rows.insert(0, "seed", seed)
    rows.insert(0, "key", key)
    rows["best_comparator_name"] = best
    return rows


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--population", required=True, choices=list(SETTINGS["populations"]),
                        help="key of the held-out population (evaluation.held_out_populations.populations)")
    parser.add_argument("--seed", type=int, required=True, choices=SETTINGS["seeds"], help="training seed")
    parser.add_argument("--model_dir", required=True, help="the SpliceVI model trained without the population")
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--out_dir", required=True,
                        help="the evaluation's folder (reads reading.tsv and rep<seed>/, writes into null/)")
    add_setting_options(parser, SETTINGS, RANDOM_CELL_OPTIONS, "evaluation.held_out_populations")
    return parser.parse_args()


def main():
    """Reads the data, decodes SpliceVI and the null, scores and writes the tables."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, RANDOM_CELL_OPTIONS, arguments)
    key, seed = arguments.population, f"rep{arguments.seed}"
    population = settings["populations"][key]["population"]
    out_dir = os.path.join(arguments.out_dir, "null")
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_score_random_cell_{key}_{seed}.json",
                     settings=settings, splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # TRAIN pseudobulks, the seed's best pseudobulk from other populations and the oracle
    train = read_train_pseudobulks(arguments.train_mdata, population)
    reading = pd.read_csv(os.path.join(arguments.out_dir, "reading.tsv"), sep="\t")
    best = reading[(reading.seed == seed) & (reading.type == key)].best_comparator.iloc[0]
    profiles = dict(best=best_comparator_profile(train, population, best), oracle=pseudobulk_of(train, [population]))
    log(TAG, f"{population}, seed {seed}, best comparator: {best}")

    # SpliceVI with every ATSE's fold hidden, and the null decoded from random TRAIN cells' latents
    mdata = read_model_mudata(arguments.test_mdata)
    entries = read_held_out_entries(mdata, population)
    log(TAG, f"TEST cells of the held-out population: {len(entries['cells'])}")

    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    decoded = decode_with_folds_hidden(model, mdata, np.arange(mdata["splicing"].n_vars),
                                       junction_folds(mdata["splicing"].var, **settings["atse_folds"]),
                                       settings["decode_batch"], TAG, cells=entries["cells"])
    decoder_values = entry_values(decoded, entries)
    log(TAG, "SpliceVI decoded")

    latents = random_cell_latents(model, arguments.train_mdata, train, len(entries["cells"]), settings)
    null_values = entry_values(decode_from_latents(model, mdata, entries["cells"], latents, settings["decode_batch"]),
                               entries)
    log(TAG, "null decoded")

    # Scores, checked against the scoring of the same seed, and the per-junction table
    table = {DECODER: (read_weighted_mean(entries, decoder_values), decoder_values),
             NULL: (read_weighted_mean(entries, null_values), null_values),
             f"best comparator: {best}": (profiles["best"], None), ORACLE: (profiles["oracle"], None)}
    rows = pd.DataFrame(result_rows(dict(heldout=population, key=key, seed=seed), entries, train["population_psi"],
                                    table, settings))
    check_against_scoring(rows, os.path.join(arguments.out_dir, seed, f"loco_{key}.tsv"), best)
    rows.to_csv(f"{out_dir}/loco_null_{key}_{seed}.tsv", sep="\t", index=False)
    per_junction_table(mdata["splicing"].var, entries, train, table, profiles, key, seed, best, settings).to_csv(
        f"{out_dir}/loco_perjunction_{key}_{seed}.tsv.gz", sep="\t", index=False)
    log(TAG, "\n" + rows.round(4).to_string(index=False))
    log(TAG, "done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The Figure 2a test applied to every junction of every ATSE of the AB TEST cells (the genome-wide imputation
supplementary figure and its numbers), over the three AB replicates.

    decode   one replicate: every junction decoded with its ATSE fold hidden from the encoder (as score_switches.py),
             kept where the cell has reads on the junction's ATSE, as ATSE reads x decoded PSI, and summed per
             sample = (cell group, animal), with the junction reads, ATSE reads and observing cells per sample
             -> group_sums_{W,K,N,C}_rep<rep>.npz, samples_rep<rep>.txt. Replicate 1 also writes
             samples_data.npz (samples, junctions, TRAIN population PSI, folds, TEST reads)
    score    every replicate: in each random half of the TEST animals, cell groups with at least min_cells_per_half
             observing cells in both halves. Imputed = read-weighted mean decoded PSI over half A, raw = read-pooled
             PSI of half A (the split-half ceiling), observed = read-pooled PSI of half B. Per junction, r across the
             qualifying groups (at least min_groups) per split. The junction's r is the median over the splits x
             replicates (at least min_valid_imputed), the ceiling the median over the splits (at least
             min_valid_ceiling). A junction varies when the median over splits of the SD of observed PSI across
             groups is at least min_sd_observed. Pooled: r over all qualifying junction x group points of the
             departures from the TRAIN population PSI, per split. ATSE level: one junction per ATSE, the one with the
             most TEST reads. The positive-control junctions are compared with score_switches.py's results.
             -> per_junction.tsv.gz, summary.tsv, controls.tsv, pooled_per_split.tsv

Inputs: the AB replicates, the AB TEST and TRAIN MuData, and for score the s111_subclass_rep<rep>.tsv tables of
score_switches.py (--switch_dir).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/known_switches/score_every_atse.py decode --model_dir <AB replicate> --replicate 1 \\
        --test_mdata <AB test .h5mu> --train_mdata <AB train .h5mu> --out_dir <dir>
    python evaluate/known_switches/score_every_atse.py score --switch_dir <score_switches.py output> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import decode_entries_with_folds_hidden, junction_folds, load_splicevi, read_model_mudata
from evaluate.known_switches.switches import atse_table, cell_groups, donor_halves

TAG = "EVERY ATSE"
SETTINGS = setting("evaluation.known_switches")


# ----------------------------------------------------------------------------------------------------------------------
# Decoding one replicate
# ----------------------------------------------------------------------------------------------------------------------
def train_population_psi(train_mdata: str, n_junctions: int, chunk: int):
    """The TRAIN read-pooled PSI of every junction (column sums of the junction reads over those of the ATSE reads,
    read in chunks) and the TRAIN ATSE reads."""
    import h5py
    sums = []
    with h5py.File(train_mdata, "r") as handle:
        for layer in ("cell_by_junction_matrix", "cell_by_cluster_matrix"):
            group = handle["mod"]["splicing"]["layers"][layer]
            assert tuple(group.attrs["shape"])[1] == n_junctions

            # Column sums, adding the stored values chunk by chunk (the original summation order)
            total = np.zeros(n_junctions)
            n_values = group["data"].shape[0]
            for start in range(0, n_values, chunk):
                end = min(start + chunk, n_values)
                total += np.bincount(group["indices"][start:end],
                                     weights=group["data"][start:end].astype(np.float64), minlength=n_junctions)
            sums.append(total)

    # Population PSI = junction reads / ATSE reads
    return sums[0] / np.maximum(sums[1], 1e-12), sums[1]


def test_reads(splicing) -> tuple:
    """The TEST junction reads and ATSE reads (sparse, explicit zeros removed), checked: every junction read has
    ATSE reads."""
    junction_reads = sp.csr_matrix(splicing.layers["cell_by_junction_matrix"]).astype(np.float64)
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"]).astype(np.float64)
    atse_reads.eliminate_zeros()
    atse_reads.sort_indices()
    junction_reads.eliminate_zeros()

    has_reads = (junction_reads > 0).astype(np.int8)
    assert (has_reads - has_reads.multiply(atse_reads > 0)).nnz == 0, "junction reads without ATSE reads"

    del has_reads

    return junction_reads, atse_reads


def sample_matrix(mdata) -> tuple:
    """The samples (cell group, animal) in order of first appearance, and the samples x cells matrix that sums cells
    into samples."""
    samples = pd.Series([f"{group}\t{animal}" for group, animal in
                         zip(cell_groups(mdata.obs), mdata.obs["mouse.id"].astype(str).values)])
    sample_codes, sample_names = pd.factorize(samples)
    to_sample = sp.csr_matrix((np.ones(mdata.n_obs), (sample_codes, np.arange(mdata.n_obs))),
                              shape=(len(sample_names), mdata.n_obs))
    return sample_names, to_sample


def write_samples_data(arguments, splicing, sample_names, fold_of_junction, atse_reads, settings) -> None:
    """samples_data.npz (replicate 1 only): samples, junctions, TRAIN population PSI, folds and TEST reads."""
    population_psi, train_atse_reads = train_population_psi(arguments.train_mdata, splicing.n_vars,
                                                            settings["every_atse"]["train_read_chunk"])
    np.savez_compressed(f"{arguments.out_dir}/samples_data.npz",
                        samples=np.array(sample_names, dtype=str),
                        junction_id=splicing.var.index.astype(str).values,
                        event_id=splicing.var["event_id"].astype(str).values,
                        pbar=population_psi,
                        train_atse_reads=train_atse_reads,
                        fold=fold_of_junction,
                        test_reads=np.asarray(atse_reads.sum(0)).ravel())


def decode(arguments, settings) -> None:
    """Decodes every observed (cell, junction) of one replicate and writes the sums per sample."""
    mdata = read_model_mudata(arguments.test_mdata)
    splicing = mdata["splicing"]
    n_junctions = splicing.n_vars
    junction_reads, atse_reads = test_reads(splicing)
    log(TAG, f"{mdata.n_obs} TEST cells, {n_junctions} junctions, {atse_reads.nnz:,} observed (cell, junction)")

    # The decoded PSI at every (cell, junction) with ATSE reads, each with its ATSE fold hidden
    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    fold_of_junction = junction_folds(splicing.var, **settings["atse_folds"])
    rows = np.repeat(np.arange(mdata.n_obs), np.diff(atse_reads.indptr))
    decoded = decode_entries_with_folds_hidden(model, mdata, rows, atse_reads.indices, fold_of_junction,
                                               settings["decode_batch"], TAG).astype(np.float64)

    # ATSE reads x decoded PSI, and which (cell, junction) entries are observed
    weighted = sp.csr_matrix((atse_reads.data * decoded, atse_reads.indices, atse_reads.indptr), shape=atse_reads.shape)
    observing = sp.csr_matrix((np.ones_like(atse_reads.data), atse_reads.indices, atse_reads.indptr),
                              shape=atse_reads.shape)

    # Sums per sample (cell group, animal)
    sample_names, to_sample = sample_matrix(mdata)
    replicate = arguments.replicate
    sp.save_npz(f"{arguments.out_dir}/group_sums_W_rep{replicate}.npz", (to_sample @ weighted).tocsr())
    for name, matrix in (("K", junction_reads), ("N", atse_reads), ("C", observing)):
        sp.save_npz(f"{arguments.out_dir}/group_sums_{name}_rep{replicate}.npz", (to_sample @ matrix).tocsr())

    # The data shared by every replicate, written once
    if replicate == 1:
        write_samples_data(arguments, splicing, sample_names, fold_of_junction, atse_reads, settings)

    pd.Series(np.array(sample_names, dtype=str)).to_csv(f"{arguments.out_dir}/samples_rep{replicate}.txt", index=False,
                                                      header=False)
    log(TAG, f"replicate {replicate} done")


# ----------------------------------------------------------------------------------------------------------------------
# Scoring every replicate
# ----------------------------------------------------------------------------------------------------------------------
def masked_r(x, y, mask, min_groups: int):
    """Pearson r per column over the rows where mask (NaN with fewer than min_groups rows or no variance), the SD of y
    over those rows, and their number."""
    n = mask.sum(0)

    # Means over the masked rows
    x_masked, y_masked = np.where(mask, x, 0.0), np.where(mask, y, 0.0)
    x_mean, y_mean = x_masked.sum(0) / np.maximum(n, 1), y_masked.sum(0) / np.maximum(n, 1)

    # Centered values and their cross products
    dx, dy = np.where(mask, x - x_mean, 0.0), np.where(mask, y - y_mean, 0.0)
    sxy, sxx, syy = (dx * dy).sum(0), (dx * dx).sum(0), (dy * dy).sum(0)

    # r, NaN with too few rows or no variance
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sxy / np.sqrt(sxx * syy)
    r[(n < min_groups) | (sxx <= 1e-24) | (syy <= 1e-24)] = np.nan

    # SD of y over the masked rows
    sd = np.sqrt(syy / np.maximum(n - 1, 1))
    sd[n < min_groups] = np.nan
    return r, sd, n


def read_sample_sums(out_dir: str):
    """The sample tables of every replicate: the decoded sums per replicate, and the data sums (checked equal between
    the replicates)."""
    replicates = sorted(int(name.split("rep")[1].split(".")[0]) for name in os.listdir(out_dir)
                        if name.startswith("group_sums_W_rep"))

    # The data sums (reads, ATSE reads, observing cells) must be the same in every replicate
    data = {name: sp.load_npz(f"{out_dir}/group_sums_{name}_rep1.npz") for name in ("K", "N", "C")}
    for replicate in replicates:
        assert open(f"{out_dir}/samples_rep{replicate}.txt").read() == open(f"{out_dir}/samples_rep1.txt").read()
        for name, matrix in data.items():
            assert abs(sp.load_npz(f"{out_dir}/group_sums_{name}_rep{replicate}.npz") - matrix).max() == 0, (replicate, name)

    # The decoded sums of each replicate
    weighted = {replicate: sp.load_npz(f"{out_dir}/group_sums_W_rep{replicate}.npz") for replicate in replicates}
    return replicates, data, weighted


def sample_groups(samples) -> tuple:
    """Each sample's cell group and animal (samples are "<group>\t<animal>"), the cell groups, and each sample's
    group index."""
    sample_group = np.array([sample.split("\t")[0] for sample in samples])
    sample_animal = np.array([sample.split("\t")[1] for sample in samples])
    groups = np.unique(sample_group)
    group_of_sample = pd.Series(np.arange(len(groups)), index=groups)[sample_group].values
    return sample_animal, groups, group_of_sample


def half_matrix(in_half, group_of_sample, n_groups: int):
    """The groups x samples matrix that sums the samples of one half into their cell groups."""
    n_samples = len(group_of_sample)
    return sp.csr_matrix((in_half.astype(float), (group_of_sample, np.arange(n_samples))),
                         shape=(n_groups, n_samples))


def half_sums(to_half, data) -> tuple:
    """Junction reads, ATSE reads and observing cells per cell group of one half (dense)."""
    return tuple(np.asarray((to_half @ data[name]).todense()) for name in ("K", "N", "C"))


def pooled_departures(replicate: int, split: int, imputed, observed, raw, population_psi, points,
                      scored_junctions) -> dict:
    """r of the departures from the TRAIN population PSI over every qualifying (group, junction) point: imputed
    against observed, and raw half A against observed."""
    x = (imputed - population_psi[None, :])[points]
    y = (observed - population_psi[None, :])[points]
    x_raw = (raw - population_psi[None, :])[points]
    return dict(rep=replicate,
                split=split,
                points=int(points.sum()),
                junctions=int(scored_junctions.sum()),
                r_departure_imputed=float(np.corrcoef(x, y)[0, 1]),
                r_departure_raw=float(np.corrcoef(x_raw, y)[0, 1]))


def split_correlations(samples_data, replicates, data, weighted, settings) -> tuple:
    """Per split: r per junction (imputed per replicate, raw half A), the SD of observed PSI and the qualifying
    groups. Also the pooled departure correlations."""
    min_cells, min_groups = settings["min_cells_per_half"], settings["min_groups"]
    samples, population_psi = samples_data["samples"], samples_data["pbar"]

    # The samples' groups and animals, and the random halves of the animals
    sample_animal, groups, group_of_sample = sample_groups(samples)
    halves = donor_halves(sample_animal, settings)

    # The result arrays: per replicate x split x junction (imputed), per split x junction (the rest)
    n_splits, n_junctions = len(halves), len(samples_data["junction_id"])
    imputed_r = np.full((len(replicates), n_splits, n_junctions), np.nan)
    raw_r, sd_observed = np.full((n_splits, n_junctions), np.nan), np.full((n_splits, n_junctions), np.nan)
    n_groups, pooled = np.zeros((n_splits, n_junctions)), []

    for split, half_a in enumerate(halves):
        # Sums per cell group in half A and in half B
        in_a = np.isin(sample_animal, list(half_a))
        to_a = half_matrix(in_a, group_of_sample, len(groups))
        to_b = half_matrix(~in_a, group_of_sample, len(groups))
        reads_a, atse_a, cells_a = half_sums(to_a, data)
        reads_b, atse_b, cells_b = half_sums(to_b, data)

        # Groups with enough observing cells in both halves
        qualifying = (cells_a >= min_cells) & (cells_b >= min_cells)

        # Observed PSI (half B) and raw PSI (half A, the split-half ceiling)
        with np.errstate(invalid="ignore", divide="ignore"):
            observed, raw = reads_b / atse_b, reads_a / atse_a
        raw_r[split], sd_observed[split], n_groups[split] = masked_r(raw, observed, qualifying, min_groups)
        scored_junctions = qualifying.sum(0) >= min_groups

        # Imputed PSI per replicate (read-weighted decoded PSI over half A), its r and the pooled departures
        for index, replicate in enumerate(replicates):
            with np.errstate(invalid="ignore", divide="ignore"):
                imputed = np.asarray((to_a @ weighted[replicate]).todense()) / atse_a
            imputed_r[index, split] = masked_r(imputed, observed, qualifying, min_groups)[0]
            points = qualifying & scored_junctions[None, :]
            pooled.append(pooled_departures(replicate, split, imputed, observed, raw, population_psi, points,
                                            scored_junctions))

        log(TAG, f"split {split}: {int(scored_junctions.sum()):,} junctions with >= {min_groups} groups; pooled r "
                 f"imputed {pooled[-1]['r_departure_imputed']:.3f}, raw {pooled[-1]['r_departure_raw']:.3f}")
    return imputed_r, raw_r, sd_observed, n_groups, pd.DataFrame(pooled)


def per_junction(samples_data, imputed_r, raw_r, sd_observed, n_groups, settings) -> pd.DataFrame:
    """Per junction: r imputed and ceiling (medians over valid splits), groups, observed SD, and the flags."""
    rule = settings["every_atse"]
    n_junctions = imputed_r.shape[2]

    # Valid splits per junction (finite r)
    valid_imputed, valid_raw = np.isfinite(imputed_r).sum((0, 1)), np.isfinite(raw_r).sum(0)

    # Medians over the valid splits (x replicates for imputed)
    table = pd.DataFrame(dict(
        junction_id=samples_data["junction_id"],
        event_id=samples_data["event_id"],
        pbar_train=samples_data["pbar"],
        test_atse_reads=samples_data["test_reads"],
        r_imputed=np.where(valid_imputed >= rule["min_valid_imputed"],
                           np.nanmedian(imputed_r.reshape(-1, n_junctions), 0), np.nan),
        r_imputed_rep1=np.nanmedian(imputed_r[0], 0),
        r_ceiling=np.where(valid_raw >= rule["min_valid_ceiling"], np.nanmedian(raw_r, 0), np.nan),
        valid_imputed=valid_imputed,
        valid_ceiling=valid_raw,
        groups_median=np.median(n_groups, 0),
        sd_observed_median=np.nanmedian(sd_observed, 0)))

    # Scored, varying, and one representative junction per ATSE (the one with the most TEST reads)
    table["scored"] = table.r_imputed.notna() & table.r_ceiling.notna()
    table["varies"] = table.sd_observed_median >= rule["min_sd_observed"]
    top = (table[table.scored]
           .sort_values("test_atse_reads", ascending=False, kind="stable")
           .groupby("event_id").head(1).index)   # ties: the reads are the ATSE's total
    table["atse_representative"] = table.index.isin(top)
    return table


def summary(table: pd.DataFrame, pooled: pd.DataFrame, replicates, settings) -> pd.DataFrame:
    """Medians, quartiles and shares at the junction and ATSE level, with and without the variation filter, and the
    pooled departure correlations."""
    minimum = settings["every_atse"]["min_sd_observed"]
    rows = []

    # Junction and ATSE level, with and without the variation filter
    for level, base in (("junction", table.scored), ("ATSE", table.atse_representative)):
        for name, chosen in (("all scored", base), (f"SD observed >= {minimum}", base & table.varies)):
            subset = table[chosen]

            # Distribution of r imputed and of the ceiling
            for column in ("r_imputed", "r_ceiling"):
                rows.append(dict(level=level,
                                 filter=name,
                                 metric=column,
                                 n=len(subset),
                                 atses=subset.event_id.nunique(),
                                 median=subset[column].median(),
                                 q25=subset[column].quantile(0.25),
                                 q75=subset[column].quantile(0.75),
                                 share_ge_0_5=(subset[column] >= 0.5).mean()))

            # Imputed against the ceiling
            rows.append(dict(level=level, filter=name, metric="r_imputed / r_ceiling (medians)", n=len(subset),
                             median=subset.r_imputed.median() / subset.r_ceiling.median()))
            rows.append(dict(level=level, filter=name, metric="share r_imputed >= r_ceiling", n=len(subset),
                             median=(subset.r_imputed >= subset.r_ceiling).mean()))

    # The pooled departure correlations (median, min and max over splits)
    groups = f"junctions with >= {settings['min_groups']} qualifying groups"
    rows.append(dict(level="pooled",
                     filter=groups,
                     metric="r departure imputed (median over splits x reps)",
                     median=pooled.r_departure_imputed.median(),
                     q25=pooled.r_departure_imputed.min(),
                     q75=pooled.r_departure_imputed.max(),
                     n=int(pooled.points.median())))
    rows.append(dict(level="pooled",
                     filter=groups,
                     metric="r departure raw half A (median over splits)",
                     median=pooled[pooled.rep == replicates[0]].r_departure_raw.median(),
                     q25=pooled.r_departure_raw.min(),
                     q75=pooled.r_departure_raw.max(),
                     n=int(pooled.points.median())))
    return pd.DataFrame(rows)


def positive_controls(table: pd.DataFrame, switch_dir: str, replicates, settings) -> pd.DataFrame:
    """The positive-control junctions: their r here, their percentile among the varying junctions, and their r in
    score_switches.py (Figure 2a)."""
    # score_switches.py's results per replicate
    results = pd.concat([pd.read_csv(f"{switch_dir}/s111_subclass_rep{replicate}.tsv", sep="\t")
                         .assign(rep=replicate) for replicate in replicates])
    raw = results[(results.set == "primary")
                  & (results.method == "raw half-A pseudobulk")
                  & (results.rep == replicates[0])]
    decoder = results[(results.set == "primary") & (results.method == "decoder")]

    # Each positive-control junction's row here, with its percentile among the varying junctions
    varying = table[table.scored & table.varies]
    rows = []
    for atse in atse_table(settings).query("set == 'primary'").itertuples():
        row = table[table.junction_id == atse.junction].iloc[0]
        rows.append(dict(
            event=atse.name,
            junction_id=atse.junction,
            r_imputed=row.r_imputed,
            r_ceiling=row.r_ceiling,
            sd_observed=row.sd_observed_median,
            varies=bool(row.varies),
            percentile_among_varying=(float((varying.r_imputed < row.r_imputed).mean() * 100)
                                      if np.isfinite(row.r_imputed) else np.nan),
            decoder_r_across_subclasses_median=float(decoder[decoder.event == atse.name].r_across_subclasses.median()),
            raw_r_across_subclasses_median=float(raw[raw.event == atse.name].r_across_subclasses.median())))
    return pd.DataFrame(rows)


def score(arguments, settings) -> None:
    """Scores every junction over the replicates and writes the four tables."""
    out_dir = arguments.out_dir

    # The decode step's sums
    samples_data = np.load(f"{out_dir}/samples_data.npz", allow_pickle=True)
    replicates, data, weighted = read_sample_sums(out_dir)
    log(TAG, f"{len(samples_data['samples'])} samples, {len(samples_data['junction_id'])} junctions; replicates {replicates}")

    # r per split, then per junction
    imputed_r, raw_r, sd_observed, n_groups, pooled = split_correlations(samples_data, replicates, data, weighted,
                                                                         settings)
    table = per_junction(samples_data, imputed_r, raw_r, sd_observed, n_groups, settings)

    # The four tables
    table.to_csv(f"{out_dir}/per_junction.tsv.gz", sep="\t", index=False, float_format="%.6g")
    pooled.to_csv(f"{out_dir}/pooled_per_split.tsv", sep="\t", index=False)
    summary(table, pooled, replicates, settings).to_csv(f"{out_dir}/summary.tsv", sep="\t", index=False,
                                                        float_format="%.5g")
    positive_controls(table, arguments.switch_dir, replicates, settings).to_csv(
        f"{out_dir}/controls.tsv", sep="\t", index=False, float_format="%.5g")
    log(TAG, "done")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["decode", "score"])
    parser.add_argument("--model_dir", help="decode: the AB replicate")
    parser.add_argument("--replicate", type=int, help="decode: its number (1 also writes samples_data.npz)")
    parser.add_argument("--test_mdata", help="decode: the AB TEST file")
    parser.add_argument("--train_mdata", help="decode: the AB TRAIN file (population PSI)")
    parser.add_argument("--switch_dir", help="score: the output folder of score_switches.py")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # Each step's required options
    needed = {"decode": ["model_dir", "replicate", "test_mdata", "train_mdata"], "score": ["switch_dir"]}
    missing = [f"--{name}" for name in needed[arguments.step] if getattr(arguments, name) is None]
    if missing:
        parser.error(f"{arguments.step} needs {' '.join(missing)}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    suffix = f"_rep{arguments.replicate}" if arguments.step == "decode" else ""
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_every_atse_{arguments.step}{suffix}.json",
                     settings=SETTINGS)
    (decode if arguments.step == "decode" else score)(arguments, SETTINGS)


if __name__ == "__main__":
    main()

"""How many independent counts the reads on an ATSE in a cell are worth, measured from the data (the splicing coverage
supplementary figure, panels c and d), for one dataset's TEST cells.

Reads of one ATSE in one cell are correlated (intra-cell correlation rho), so n reads carry the information of fewer
independent counts, the effective counts M_eff.

For every observed (cell, ATSE) with n >= 2 reads, the junction reads are compared with the leave-one-cell-out PSI of
the cell's tissue-cell type. A Dirichlet-multinomial with intra-cell correlation rho is fitted on a grid of logit rho,
per read bin (2-4, 5-9, 10-19, 20-49, 50+ reads):
    pooled         one rho per bin over all ATSEs
    within ATSE    an additive model, logit rho = a_ATSE + b_bin, fitted by coordinate ascent over the ATSEs with
                   enough pairs in at least two bins (the rho of a bin is read at the median a_ATSE)
The effective counts of a bin are M_eff = n / (1 + (n - 1) rho) at the bin's median n. Beside them: the share of
pairs with at least 95% of the reads on one junction (all or none), observed and expected under a multinomial and
under the fitted Dirichlet-multinomials, on a random subsample of cells.

Outputs in <out_dir>/<DS>_TEST/: molecules_per_event.tsv (per read bin), molecules_per_event_summary.txt,
effective_molecules.tsv (per cell: the sum of M_eff over its observed ATSEs, n = 1 counting as 1).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/splicing_coverage/effective_counts_measured.py --dataset TMS --mdata <TMS test .h5mu> \\
        --out_dir <dir>
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem
from scipy.stats import betabinom, binom

from common.arrays import read_csr_group
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "EFFECTIVE COUNTS"
SETTINGS = setting("evaluation.splicing_coverage.measured")


def read_bin(reads, edges) -> np.ndarray:
    """The read bin of each n (n >= 2)."""
    return np.digitize(reads, edges)


def read_data(mdata_path: str, rng, settings) -> dict:
    """Junction reads, ATSE totals (checked against the stored ones on a random sample of cells), the ATSE layout,
    the reads per tissue-cell type and the population PSI."""
    with h5py.File(mdata_path, "r") as handle:
        splicing = handle["mod"]["splicing"]
        obs, var = read_elem(handle["obs"]), read_elem(splicing["var"])
        junction_reads = read_csr_group(splicing["layers"]["cell_by_junction_matrix"], dtype=np.float32)
        stored_totals = read_csr_group(splicing["layers"]["cell_by_cluster_matrix"], dtype=np.float32)
    n_cells, n_junctions = junction_reads.shape

    # The ATSE of each junction, and the junctions of each ATSE in sorted order
    codes = var["event_id"].astype("category").cat.codes.values.astype(np.int64)
    n_atses = int(codes.max()) + 1
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_atses + 1))

    # Each cell's ATSE totals, as the sums of the ATSE's junction reads
    to_atse = sp.csr_matrix((np.ones(n_junctions, np.float32), (np.arange(n_junctions), codes)),
                            shape=(n_junctions, n_atses))
    totals = (junction_reads @ to_atse).tocsr()
    totals.eliminate_zeros()

    # The ATSE totals are the sums of their junctions' reads (checked on a random sample of cells)
    sample = rng.choice(n_cells, min(settings["check_cells"], n_cells), replace=False)

    assert np.allclose(stored_totals[sample].toarray(), totals[sample].toarray()[:, codes]), \
        "ATSE totals differ from cell_by_cluster_matrix"

    # Reads and observing cells per tissue-cell type
    group_codes, group_names = pd.factorize((obs["tissue"].astype(str) + " | "
                                             + obs["broad_cell_type"].astype(str)).values)
    membership = sp.csr_matrix((np.ones(n_cells, np.float32), (np.arange(n_cells), group_codes)),
                               shape=(n_cells, len(group_names)))

    # Which cells observe each ATSE, and how many
    observed = totals.copy()
    observed.data[:] = 1.0
    cells_observing = np.asarray(observed.sum(0)).ravel()

    log(TAG, f"{n_cells} cells, {n_junctions} junctions, {n_atses} ATSEs, "
             f"{(cells_observing >= settings['min_cells_per_atse']).sum()} observed in >= "
             f"{settings['min_cells_per_atse']} cells, {len(group_names)} tissue-cell types")
    return dict(junction_reads=junction_reads,
                totals=totals,
                n_cells=n_cells,
                n_atses=n_atses,
                order=order,
                bounds=bounds,
                junctions_per_atse=np.diff(bounds),
                group=group_codes,
                group_junction_reads=(membership.T @ junction_reads).toarray(),
                group_atse_reads=(membership.T @ totals).toarray(),
                group_observing=(membership.T @ observed).toarray(),
                kept_atses=cells_observing >= settings["min_cells_per_atse"])


def leave_one_out_psi(data, cells, atses, junctions, reads, totals, settings):
    """The PSI of each junction entry in the cell's tissue-cell type without the cell, clipped, and whether the rest
    of the type has enough reads and cells."""
    group = data["group"][cells]

    # The rest of the cell's type: its ATSE reads and observing cells without the cell
    other_reads = data["group_atse_reads"][group, atses] - totals
    other_cells = data["group_observing"][group, atses] - 1
    valid = (other_reads >= settings["loo_min_reads"]) & (other_cells >= settings["loo_min_cells"])

    # The junction's PSI in the rest of the type
    psi = (data["group_junction_reads"][group, junctions] - reads) / np.maximum(other_reads, 1e-9)
    return np.clip(psi, settings["psi_clip"], 1 - settings["psi_clip"]), valid


def pair_entries(data, cells_in_block, settings):
    """For the pairs (cell, ATSE) of a sorted block of cells with >= 2 reads on a kept ATSE: the pairs, their
    junction entries (reads, leave-one-out PSI renormalized within the pair) and whether the pair is valid."""
    # The (cell, ATSE) pairs of the block with an ATSE total
    coo = data["totals"][cells_in_block].tocoo()
    cells, atses, totals = cells_in_block[coo.row], coo.col, coo.data.astype(np.int64)

    # Keep pairs with >= 2 reads on a kept ATSE
    kept = (totals >= 2) & data["kept_atses"][atses]
    cells, atses, totals = cells[kept], atses[kept], totals[kept]
    if len(totals) == 0:
        return None

    # One entry per junction of each pair's ATSE: its pair index and junction column
    dense = data["junction_reads"][cells_in_block].toarray()
    repeats = data["junctions_per_atse"][atses]
    pair = np.repeat(np.arange(len(totals)), repeats)
    starts = data["bounds"][atses]
    offsets = np.arange(repeats.sum()) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    junctions = data["order"][np.repeat(starts, repeats) + offsets]

    # The entries' reads and their pair's total
    position = np.searchsorted(cells_in_block, cells)
    reads = dense[position[pair], junctions].astype(np.float64)
    pair_totals = totals[pair].astype(np.float64)

    # Leave-one-out PSI per entry, renormalized to sum to 1 within each pair
    psi, valid = leave_one_out_psi(data, cells[pair], atses[pair], junctions, reads, pair_totals, settings)
    psi_sum = np.zeros(len(totals))
    np.add.at(psi_sum, pair, psi)
    psi = psi / psi_sum[pair]

    # A pair is valid when every one of its entries is
    pair_valid = np.ones(len(totals), bool)
    np.logical_and.at(pair_valid, pair, valid)

    return dict(cells=cells,
                atses=atses,
                totals=totals,
                pair=pair,
                junctions=junctions,
                reads=reads,
                pair_totals=pair_totals,
                psi=psi,
                valid=pair_valid)


def grid_log_likelihoods(data, settings) -> dict:
    """Pass over all cells: the Dirichlet-multinomial log likelihood of every (ATSE, read bin) on the rho grid, the
    pairs per (ATSE, bin), their reads, all-or-none counts, and the reads of each bin."""
    import torch

    # The grid of logit rho and the matching Dirichlet-multinomial precision phi
    lowest, highest, step = settings["logit_rho_grid"]
    grid = np.arange(lowest, highest + 1e-4, step)
    rho = 1 / (1 + np.exp(-grid))
    phi = torch.tensor((1 - rho) / rho, dtype=torch.float64)

    # Accumulators per (ATSE, read bin)
    n_bins, n_atses = len(settings["read_bin_labels"]), data["n_atses"]
    log_likelihood = torch.zeros(n_atses * n_bins, len(grid), dtype=torch.float64)
    pairs, all_or_none = np.zeros(n_atses * n_bins, np.int64), np.zeros(n_atses * n_bins, np.int64)
    reads_of_bin = {b: [] for b in range(n_bins)}
    n_pairs, n_dropped = 0, 0

    # Pass over the cells in blocks
    for start in range(0, data["n_cells"], settings["cell_chunk"]):
        end = min(start + settings["cell_chunk"], data["n_cells"])
        entries = pair_entries(data, np.arange(start, end), settings)
        if entries is None:
            continue

        # The block's pairs, their read bins and (ATSE, bin) keys
        totals, valid = entries["totals"], entries["valid"]
        n_pairs += len(totals)
        n_dropped += (~valid).sum()
        bins = read_bin(totals, settings["read_bin_edges"])
        key = entries["atses"] * n_bins + bins

        # Dirichlet-multinomial log likelihood per pair on the grid
        reads = torch.tensor(entries["reads"])[:, None]
        alpha = torch.tensor(entries["psi"])[:, None] * phi[None, :]
        per_entry = torch.lgamma(reads + alpha) - torch.lgamma(alpha)
        per_pair = torch.zeros(len(totals), len(grid), dtype=torch.float64).index_add_(
            0, torch.tensor(entries["pair"]), per_entry)
        per_pair += (torch.lgamma(phi)[None, :]
                     - torch.lgamma(torch.tensor(totals.astype(np.float64))[:, None] + phi[None, :]))

        # Add the valid pairs to their (ATSE, bin)
        log_likelihood.index_add_(0, torch.tensor(key[valid]), per_pair[torch.tensor(valid)])
        np.add.at(pairs, key[valid], 1)

        # All-or-none pairs: at least the threshold share of the reads on one junction
        largest = np.zeros(len(totals))
        np.maximum.at(largest, entries["pair"], entries["reads"])
        np.add.at(all_or_none, key[valid], (largest >= settings["all_or_none"] * totals)[valid].astype(np.int64))

        # The reads of the valid pairs of each bin (for the bins' median reads)
        for b in range(n_bins):
            selected = valid & (bins == b)
            if selected.any():
                reads_of_bin[b].append(totals[selected])

    log(TAG, f"{n_pairs:,} pairs with n >= 2 on kept ATSEs, {n_dropped:,} dropped (leave-one-out group too small)")
    return dict(grid=grid,
                log_likelihood=log_likelihood.numpy().reshape(n_atses, n_bins, len(grid)),
                pairs=pairs.reshape(n_atses, n_bins),
                all_or_none=all_or_none.reshape(n_atses, n_bins),
                reads_of_bin=reads_of_bin,
                n_pairs=n_pairs,
                n_dropped=n_dropped)


def curvature_se(row, index, step) -> float:
    """The standard error of logit rho from the curvature of the log likelihood around its grid maximum."""
    if 0 < index < len(row) - 1:
        second = (row[index + 1] - 2 * row[index] + row[index - 1]) / step ** 2
        return float(np.sqrt(-1 / second)) if second < 0 else np.nan
    return np.nan


def within_atse_fit(fit, settings) -> tuple:
    """The additive model logit rho = a_ATSE + b_bin (b of the first bin fixed at 0) on grid indices, by coordinate
    ascent, over the ATSEs with enough pairs in at least two bins. Returns (a indices, b offsets, ATSEs used, and
    the per-bin deviations of the ATSEs with enough pairs in every bin)."""
    log_likelihood, n_grid = fit["log_likelihood"], len(fit["grid"])

    # Which (ATSE, bin) have enough pairs, and each one's own best grid point
    enough = fit["pairs"] >= settings["min_pairs_per_bin"]
    best = log_likelihood.argmax(2)

    # Per-bin deviations of the ATSEs with enough pairs in every bin
    in_every_bin = enough.all(1)
    deviation = fit["grid"][best][in_every_bin] - fit["grid"][best][in_every_bin].mean(1, keepdims=True)

    # Start values: a_ATSE at its mean best index, every b at 0
    used = np.flatnonzero(enough.sum(1) >= 2)
    a = np.array([int(np.round(np.mean(best[atse][enough[atse]]))) for atse in used])
    b = np.zeros(log_likelihood.shape[1], int)

    for _ in range(settings["coordinate_sweeps"]):
        # Best a_ATSE for the current offsets b
        candidates = np.arange(n_grid)
        index = np.clip(candidates[None, None, :] + b[None, :, None], 0, n_grid - 1)
        score = np.zeros((len(used), n_grid))
        for bin_index in range(log_likelihood.shape[1]):
            score += np.where(enough[used, bin_index][:, None],
                              log_likelihood[used, bin_index][:, index[0, bin_index]], 0)
        a = score.argmax(1)

        # Best offset b of each bin (after the first) for the current a
        for bin_index in range(1, log_likelihood.shape[1]):
            best_offset, best_value = b[bin_index], -np.inf
            for offset in range(-n_grid + 1, n_grid):
                value = np.where(enough[used, bin_index],
                                 log_likelihood[used, bin_index, np.clip(a + offset, 0, n_grid - 1)], 0).sum()
                if value > best_value:
                    best_value, best_offset = value, offset
            b[bin_index] = best_offset
    return a, b, used, deviation, in_every_bin.sum()


def effective_counts(rho, reads) -> np.ndarray:
    """M_eff = n / (1 + (n - 1) rho)."""
    return 1 / (rho * (1 - 1 / reads) + 1 / reads)


def expected_all_or_none(data, rho_pooled, rng, settings) -> tuple:
    """On a random subsample of cells: the observed share of all-or-none pairs per bin, and the expected one under a
    multinomial, under the first bin's Dirichlet-multinomial and under each bin's own."""
    n_bins = len(settings["read_bin_labels"])

    # The random subsample of cells and the accumulators per bin
    subsample = np.sort(rng.choice(data["n_cells"], min(settings["subsample"], data["n_cells"]), replace=False))
    expected = {name: np.zeros(n_bins) for name in ("multinomial", "first_bin", "own_bin")}
    observed, counted = np.zeros(n_bins), np.zeros(n_bins)
    phi_first = (1 - rho_pooled[0]) / rho_pooled[0]

    for start in range(0, len(subsample), settings["subsample_chunk"]):
        entries = pair_entries(data, subsample[start:start + settings["subsample_chunk"]], settings)
        if entries is None:
            continue

        # The block's pairs, their bins, and the read count a junction needs for all or none
        totals, valid, pair = entries["totals"], entries["valid"], entries["pair"]
        bins = read_bin(totals, settings["read_bin_edges"])
        threshold = np.ceil(settings["all_or_none"] * entries["pair_totals"]) - 1

        # The chance of all or none per entry under each model
        psi, n = entries["psi"], entries["pair_totals"]
        phi_own = ((1 - rho_pooled) / rho_pooled)[bins][pair]
        tails = dict(multinomial=binom.sf(threshold, n, psi),
                     first_bin=betabinom.sf(threshold, n, psi * phi_first, (1 - psi) * phi_first),
                     own_bin=betabinom.sf(threshold, n, psi * phi_own, (1 - psi) * phi_own))

        # Expected all-or-none pairs per bin, summed over each pair's entries
        for name, tail in tails.items():
            per_pair = np.zeros(len(totals))
            np.add.at(per_pair, pair, tail)
            np.add.at(expected[name], bins[valid], per_pair[valid])

        # Observed all-or-none pairs per bin
        largest = np.zeros(len(totals))
        np.maximum.at(largest, pair, entries["reads"])
        np.add.at(observed, bins[valid], (largest >= settings["all_or_none"] * totals)[valid])
        np.add.at(counted, bins[valid], 1)
    return expected, observed, counted


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--mdata", required=True, help="the TEST MuData")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--threads", type=int, default=SETTINGS["threads"], help="torch threads")
    return parser.parse_args()


def fitted_bins(fit, settings) -> dict:
    """Per read bin: the pooled rho with its standard error, the median and mean reads, and the within-ATSE additive
    model's rho at the median a_ATSE, with the M_eff of each and the slopes of M_eff against the median reads."""
    labels, step = settings["read_bin_labels"], settings["logit_rho_grid"][2]
    rho_grid = 1 / (1 + np.exp(-fit["grid"]))

    # Pooled rho per bin, its standard error, and the bins' read numbers
    pooled = fit["log_likelihood"].sum(0)
    pooled_best = pooled.argmax(1)
    rho_pooled = rho_grid[pooled_best]
    se_pooled = np.array([curvature_se(pooled[b], pooled_best[b], step) for b in range(len(labels))])
    reads_of_bin = fit["reads_of_bin"]
    median_reads = np.array([np.median(np.concatenate(reads_of_bin[b])) if reads_of_bin[b] else np.nan
                             for b in range(len(labels))])
    mean_reads = np.array([np.concatenate(reads_of_bin[b]).mean() if reads_of_bin[b] else np.nan
                           for b in range(len(labels))])

    # Within ATSEs: the additive model, rho at the median a_ATSE
    a, b, used, deviation, n_every_bin = within_atse_fit(fit, settings)
    b_logit = b * step
    rho_within = 1 / (1 + np.exp(-(np.median(fit["grid"][a]) + b_logit)))

    # Effective counts at each bin's median reads
    meff_pooled = effective_counts(rho_pooled, median_reads)
    meff_within = effective_counts(rho_within, median_reads)

    return dict(rho_pooled=rho_pooled,
                se_pooled=se_pooled,
                median_reads=median_reads,
                mean_reads=mean_reads,
                b_logit=b_logit,
                rho_within=rho_within,
                meff_pooled=meff_pooled,
                meff_within=meff_within,
                slope_pooled=np.polyfit(median_reads, meff_pooled, 1)[0],
                slope_within=np.polyfit(median_reads, meff_within, 1)[0],
                used=used,
                deviation=deviation,
                n_every_bin=n_every_bin)


def bin_table(fit, bins: dict, expected, observed, counted, settings) -> pd.DataFrame:
    """The table per read bin (molecules_per_event.tsv), with the all-or-none shares of the subsample."""
    pairs_of_bin, all_or_none_of_bin = fit["pairs"].sum(0), fit["all_or_none"].sum(0)
    # The paper's column names
    return pd.DataFrame({
        # reads and the pooled fit
        "bin": settings["read_bin_labels"],
        "n_pairs": pairs_of_bin,
        "median_n": bins["median_reads"],
        "mean_n": bins["mean_reads"],
        "rho_pooled": bins["rho_pooled"],
        "se_logit_rho_pooled": bins["se_pooled"],
        "M_eff_pooled": bins["meff_pooled"],
        "M_eff_over_n_pooled": bins["meff_pooled"] / bins["median_reads"],
        # the within-ATSE additive model
        "b_bin_logit_within_event_additive": bins["b_logit"],
        "rho_within_event_additive": bins["rho_within"],
        "M_eff_within_event": bins["meff_within"],
        "within_event_dev_logit_i": bins["deviation"].mean(0),
        "within_event_dev_se_i": bins["deviation"].std(0, ddof=1) / np.sqrt(max(bins["n_every_bin"], 1)),
        # all-or-none shares
        "all_or_none_observed_all": all_or_none_of_bin / np.maximum(pairs_of_bin, 1),
        "all_or_none_observed_subsample": observed / np.maximum(counted, 1),
        "all_or_none_expected_multinomial": expected["multinomial"] / np.maximum(counted, 1),
        "all_or_none_expected_DM_rho_lowbin": expected["first_bin"] / np.maximum(counted, 1),
        "all_or_none_expected_DM_rho_own": expected["own_bin"] / np.maximum(counted, 1),
        "n_pairs_subsample": counted})


def write_summary(path: str, data, fit, bins: dict, table: pd.DataFrame, settings) -> None:
    """molecules_per_event_summary.txt: the counts of cells, ATSEs and pairs, the slopes, and the table."""
    with open(path, "w") as handle:
        handle.write(f"cells {data['n_cells']}; events kept (>={settings['min_cells_per_atse']} observed cells) "
                     f"{data['kept_atses'].sum()}; pairs n>=2 {fit['n_pairs']}; dropped (LOO group <"
                     f"{settings['loo_min_cells']} cells or <{settings['loo_min_reads']} reads) {fit['n_dropped']}\n")
        handle.write(f"pooled: slope of M_eff vs median n = {bins['slope_pooled']:.5f}; within-event additive: slope = "
                     f"{bins['slope_within']:.5f}; additive model on {len(bins['used'])} events "
                     f"({bins['n_every_bin']} events with >={settings['min_pairs_per_bin']} pairs in all five bins); "
                     f"rho_low (2-4 bin) = {bins['rho_pooled'][0]:.5f}\n")
        handle.write(table.to_string(index=False) + "\n")


def per_cell_effective_counts(data, meff_within, dataset: str, settings) -> pd.DataFrame:
    """Effective counts per (cell, ATSE) and per cell (n = 1 counts as 1, n >= 2 as its bin's within-ATSE M_eff):
    effective_molecules.tsv."""
    totals = data["totals"].tocsr()

    # M_eff per (cell, ATSE), summed per cell (cells without an observed ATSE get 0)
    per_entry = np.where(totals.data >= 2, np.asarray(meff_within)[read_bin(np.maximum(totals.data, 2),
                                                                             settings["read_bin_edges"])], 1.0)
    per_cell = np.add.reduceat(per_entry, totals.indptr[:-1]) if totals.nnz else np.zeros(data["n_cells"])
    per_cell[np.diff(totals.indptr) == 0] = 0

    return pd.DataFrame([dict(dataset=dataset,
                              split="TEST",
                              cells=data["n_cells"],
                              observed_events_per_cell_median=float(np.median(np.diff(totals.indptr))),
                              reads_per_observed_event_median=float(np.median(totals.data)),
                              M_eff_per_observed_event_median=float(np.median(per_entry)),
                              M_eff_per_observed_event_mean=float(per_entry.mean()),
                              effective_molecules_per_cell_median=float(np.median(per_cell)),
                              effective_molecules_per_cell_mean=float(per_cell.mean()))])


def main():
    """Fits rho per read bin and writes the tables."""
    import torch
    arguments = parse_arguments()
    settings = SETTINGS
    torch.set_num_threads(arguments.threads)
    out_dir = os.path.join(arguments.out_dir, f"{arguments.dataset}_TEST")
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name="run_info_effective_counts_measured.json", settings=settings)
    rng = np.random.default_rng(settings["seed"])

    # The data, the likelihood on the rho grid, and the fitted rho per bin
    data = read_data(arguments.mdata, rng, settings)
    fit = grid_log_likelihoods(data, settings)
    bins = fitted_bins(fit, settings)

    log(TAG, f"pooled rho {np.round(bins['rho_pooled'], 4)}, M_eff {np.round(bins['meff_pooled'], 2)}; within ATSE "
             f"rho {np.round(bins['rho_within'], 4)}, M_eff {np.round(bins['meff_within'], 2)} "
             f"({len(bins['used'])} ATSEs)")

    # All-or-none shares on the subsample, then the tables
    expected, observed, counted = expected_all_or_none(data, bins["rho_pooled"], rng, settings)
    table = bin_table(fit, bins, expected, observed, counted, settings)
    table.to_csv(os.path.join(out_dir, "molecules_per_event.tsv"), sep="\t", index=False)
    write_summary(os.path.join(out_dir, "molecules_per_event_summary.txt"), data, fit, bins, table, settings)
    per_cell_effective_counts(data, bins["meff_within"], arguments.dataset, settings).to_csv(
        os.path.join(out_dir, "effective_molecules.tsv"), sep="\t", index=False)
    log(TAG, "done")


if __name__ == "__main__":
    main()

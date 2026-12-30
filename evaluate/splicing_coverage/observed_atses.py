"""How many ATSEs a cell observes, and how detection depends on the expression of the ATSE's gene (the splicing
coverage supplementary figure, panels a and e).

An ATSE is observed in a cell when the sum of its junctions' reads in that cell is at least 1.

    counts <DS>   per TEST cell: observed ATSEs by that rule, and by the stored ATSE totals at each ATSE's first
                  junction (the two rules agree) -> counts_<DS>_TEST.tsv.gz, counts_<DS>_TEST_summary.tsv
    detect <DS>   for every TEST cell and ATSE: observed or not, and log1p(CP10k) of the ATSE's gene in the cell (raw
                  counts / cell total over the model's genes x 10^4), in bins of 0.5 -> per cell and bin the ATSEs and
                  how many are observed (panel_e_<DS>_percell.tsv.gz), pooled (panel_e_<DS>_pooled.tsv)
    easysci       EasySci per nucleus (the nuclei of the metacell membership table, junctions of the strict set: those
                  passing the ATSE filter and lifted to mm39) and per metacell (the all-nuclei metacell MuData that
                  data/build_mudata.py makes, data/README.md)
                  -> panel_a_easysci_v2_{nucleus,metacell}.tsv.gz, panel_a_easysci_v2_summary.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/splicing_coverage/observed_atses.py counts --dataset TMS --mdata <TMS test .h5mu> --out_dir <dir>
    python evaluate/splicing_coverage/observed_atses.py detect --dataset TMS --mdata <TMS test .h5mu> --out_dir <dir>
    python evaluate/splicing_coverage/observed_atses.py easysci --mdata <all-nuclei metacell .h5mu> --out_dir <dir>
        (the nucleus counts and membership table default to paths.data.easysci_nucleus_junction_counts and
        paths.data.easysci_metacell_membership)
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_csr_group
from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record

TAG = "OBSERVED ATSES"
SETTINGS = setting("evaluation.splicing_coverage")


def single_precision(group) -> sp.csr_matrix:
    """A sparse matrix stored in an h5py group, in single precision."""
    return read_csr_group(group, dtype=np.float32)


def atse_maps(atse_ids) -> tuple:
    """The ATSE code of each junction, the number of ATSEs, the junction -> ATSE matrix and each ATSE's first
    junction."""
    codes = pd.Series(atse_ids).astype("category").cat.codes.values.astype(np.int64)
    n_atses = int(codes.max()) + 1
    to_atse = sp.csr_matrix((np.ones(len(codes), np.float32), (np.arange(len(codes)), codes)),
                            shape=(len(codes), n_atses))
    first = pd.Series(np.arange(len(codes))).groupby(codes).first().values
    return codes, n_atses, to_atse, first


def quartiles(values) -> dict:
    """Median, mean and quartiles."""
    return dict(median=float(np.median(values)),
                mean=float(np.mean(values)),
                q25=float(np.quantile(values, 0.25)),
                q75=float(np.quantile(values, 0.75)))


def counts(arguments) -> None:
    """Observed ATSEs per cell under both rules."""
    with h5py.File(arguments.mdata, "r") as handle:
        splicing = handle["mod/splicing"]
        var = read_elem(splicing["var"])
        junction_reads = single_precision(splicing["layers/cell_by_junction_matrix"])
        atse_reads = single_precision(splicing["layers/cell_by_cluster_matrix"])
    _, n_atses, to_atse, first = atse_maps(var["event_id"].astype(str).values)

    # Rule A: an ATSE is observed when its junction reads sum to more than 0
    totals = (junction_reads @ to_atse).tocsr()
    totals.eliminate_zeros()
    by_junction_sum = np.diff(totals.indptr)

    # Rule B: the stored ATSE total at the ATSE's first junction (stored entries, and entries above 0)
    at_first_junction = atse_reads[:, first].tocsr()
    stored = np.diff(at_first_junction.indptr)
    positive = at_first_junction.copy()
    positive.eliminate_zeros()
    by_stored_totals = np.diff(positive.indptr)

    # Per cell (the original column names)
    stem = os.path.join(arguments.out_dir, f"counts_{arguments.dataset}_TEST")
    pd.DataFrame(dict(cell=np.arange(len(by_junction_sum)),
                      events_ruleA_junction_sum=by_junction_sum,
                      events_ruleB_cluster_first_junction=by_stored_totals,
                      ruleB_stored_entries=stored)).to_csv(f"{stem}.tsv.gz", sep="\t", index=False)

    # Summary over cells
    summary = dict(dataset=arguments.dataset,
                   split="TEST",
                   cells=len(by_junction_sum),
                   n_atse=n_atses,
                   n_junctions=junction_reads.shape[1],
                   ruleA_median=float(np.median(by_junction_sum)),
                   ruleA_mean=float(by_junction_sum.mean()),
                   ruleB_median=float(np.median(by_stored_totals)),
                   ruleB_mean=float(by_stored_totals.mean()),
                   ruleB_stored_median=float(np.median(stored)),
                   ruleB_stored_mean=float(stored.mean()),
                   cells_rules_equal=int((by_junction_sum == by_stored_totals).sum()),
                   abs_diff_cluster_vs_junction_sum=float(abs(positive - totals).sum()),
                   share_atse_median_ruleA=float(np.median(by_junction_sum) / n_atses),
                   cells_zero_events=int((by_junction_sum == 0).sum()))
    pd.DataFrame([summary]).to_csv(f"{stem}_summary.tsv", sep="\t", index=False)
    log(TAG, f"{summary}")


def expression_bins(values, edges) -> np.ndarray:
    """The bin of each expression value: 0 for not detected, then (0, 0.5], (0.5, 1.0], ... and the last for above."""
    bins = np.digitize(values, edges, right=True) + 1
    bins[values <= 0] = 0
    return bins


def detect(arguments) -> None:
    """Per cell and expression bin: the ATSEs and how many are observed, and the same pooled over cells."""
    detection = SETTINGS["detection"]
    with h5py.File(arguments.mdata, "r") as handle:
        splicing = handle["mod/splicing"]
        var = read_elem(splicing["var"])
        junction_reads = single_precision(splicing["layers/cell_by_junction_matrix"])
        expression = single_precision(handle["mod/rna/X"])
        genes = read_elem(handle["mod/rna/var"])

    sample = expression.data[:detection["integer_check_values"]]

    assert np.allclose(sample, np.round(sample)), "rna X is not integer counts"

    # Each cell's ATSE totals
    _, n_atses, to_atse, first = atse_maps(var["event_id"].astype(str).values)
    totals = (junction_reads @ to_atse).tocsr()
    totals.eliminate_zeros()

    # The gene of each ATSE, among the model's genes
    position = pd.Series(np.arange(len(genes)), index=genes["gene_id"].astype(str).values)
    gene_of_atse = position.reindex(var["gene_id"].astype(str).values[first]).values
    has_gene = ~np.isnan(gene_of_atse)
    gene_of_atse = gene_of_atse[has_gene].astype(np.int64)
    log(TAG, f"{n_atses} ATSEs, {has_gene.sum()} with their gene among the model's genes")

    # Log-normalized expression
    cell_totals = np.asarray(expression.sum(1)).ravel()
    normalized = (sp.diags(detection["scale"] / np.maximum(cell_totals, 1)) @ expression).tocsr()
    normalized.data = np.log1p(normalized.data)

    # Per cell and bin, in chunks of cells
    edges = np.arange(detection["bin_width"], detection["max_expression"] + 1e-4, detection["bin_width"])
    labels = ["0"] + [f"({edge - detection['bin_width']:.1f},{edge:.1f}]" for edge in edges] + \
             [f">{detection['max_expression']:.1f}"]
    n_bins = len(labels)
    rows, pooled_pairs, pooled_observed = [], np.zeros(n_bins), np.zeros(n_bins)
    chunk = detection["cell_chunk"]
    for start in range(0, totals.shape[0], chunk):
        end = min(start + chunk, totals.shape[0])

        # Each (cell, ATSE)'s gene expression bin, and whether the ATSE is observed
        bins = expression_bins(normalized[start:end].toarray()[:, gene_of_atse], edges)
        observed = totals[start:end].toarray()[:, has_gene] > 0

        # Per cell: ATSEs and observed ATSEs in each bin
        for row in range(end - start):
            in_bin = np.bincount(bins[row], minlength=n_bins)
            observed_in_bin = np.bincount(bins[row], weights=observed[row], minlength=n_bins)
            pooled_pairs += in_bin
            pooled_observed += observed_in_bin
            for b in np.flatnonzero(in_bin):
                rows.append((start + row, b, int(in_bin[b]), int(observed_in_bin[b])))

    # Per cell and bin (the original column names)
    per_cell = pd.DataFrame(rows, columns=["cell", "bin_idx", "n_events", "n_observed"])
    per_cell["bin"] = np.array(labels)[per_cell.bin_idx]
    per_cell["frac_observed"] = per_cell.n_observed / per_cell.n_events
    per_cell.to_csv(os.path.join(arguments.out_dir, f"panel_e_{arguments.dataset}_percell.tsv.gz"), sep="\t",
                    index=False)

    # Pooled over cells
    pooled = pd.DataFrame(dict(bin_idx=np.arange(n_bins),
                               bin=labels,
                               pairs=pooled_pairs.astype(np.int64),
                               observed=pooled_observed.astype(np.int64)))
    pooled["pooled_frac_observed"] = pooled.observed / pooled.pairs.clip(lower=1)
    pooled.to_csv(os.path.join(arguments.out_dir, f"panel_e_{arguments.dataset}_pooled.tsv"), sep="\t", index=False)


def easysci(arguments) -> None:
    """Observed ATSEs per EasySci nucleus and per metacell."""
    # Per-nucleus junction reads of the EasySci build
    with h5py.File(arguments.nucleus_counts, "r") as handle:
        reads = single_precision(handle["X"])
        names = read_elem(handle["obs"]).index.astype(str).values
        var = read_elem(handle["var"])

    assert pd.Index(names).is_unique

    # Keep the junctions of strict ATSEs with an mm39 position (others get 0 reads)
    strict = var["s129_atse_pass"].values.astype(bool) & var["mm39"].notna().values
    reads = (reads @ sp.diags(strict.astype(np.float32))).tocsr()

    # The nuclei of the metacells, in the membership table's order
    membership = pd.read_csv(arguments.membership, sep="\t",
                             usecols=["sample", "unit", "heldout"])
    rows = pd.Series(np.arange(len(names)), index=names).reindex(membership["sample"].astype(str).values)

    assert rows.notna().all(), "membership nuclei missing from the count file"

    reads = reads[rows.values.astype(np.int64)]

    # Observed ATSEs per nucleus
    atse_ids = var["event_id"].astype(str).values
    _, n_atses, to_atse, _ = atse_maps(atse_ids)
    totals = (reads @ to_atse).tocsr()
    totals.eliminate_zeros()
    per_nucleus = np.diff(totals.indptr)
    n_strict = len(set(atse_ids[strict]))

    pd.DataFrame(dict(nucleus=membership["sample"].values,
                      unit=membership["unit"].values,
                      heldout=membership["heldout"].values,
                      events_observed=per_nucleus,
                      reads_on_events=np.asarray(totals.sum(1)).ravel())).to_csv(
        os.path.join(arguments.out_dir, "panel_a_easysci_v2_nucleus.tsv.gz"), sep="\t", index=False)

    # Per metacell, from the all-nuclei metacell MuData
    with h5py.File(arguments.mdata, "r") as handle:
        splicing = handle["mod/splicing"]
        metacell_var = read_elem(splicing["var"])
        metacell_reads = single_precision(splicing["layers/cell_by_junction_matrix"])
        metacells = read_elem(splicing["obs"]).index.astype(str).values

    # Observed ATSEs per metacell
    _, n_metacell_atses, metacell_to_atse, _ = atse_maps(metacell_var["event_id"].astype(str).values)
    metacell_totals = (metacell_reads @ metacell_to_atse).tocsr()
    metacell_totals.eliminate_zeros()
    per_metacell = np.diff(metacell_totals.indptr)
    pd.DataFrame(dict(unit=metacells,
                      events_observed=per_metacell,
                      reads_on_events=np.asarray(metacell_totals.sum(1)).ravel())).to_csv(
        os.path.join(arguments.out_dir, "panel_a_easysci_v2_metacell.tsv.gz"), sep="\t", index=False)

    # Summary of both levels
    nuclei_per_metacell = membership.groupby("unit").size()
    pd.DataFrame([dict(level="nucleus",
                       units=len(per_nucleus),
                       n_atse=n_atses,
                       n_atse_strict=n_strict,
                       **quartiles(per_nucleus)),
                  dict(level="metacell",
                       units=len(per_metacell),
                       n_atse=n_metacell_atses,
                       n_atse_strict=n_strict,
                       nuclei_per_unit_median=float(nuclei_per_metacell.median()),
                       **quartiles(per_metacell))]).to_csv(
        os.path.join(arguments.out_dir, "panel_a_easysci_v2_summary.tsv"), sep="\t", index=False)
    log(TAG, f"{len(per_nucleus):,} nuclei, {len(per_metacell):,} metacells")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["counts", "detect", "easysci"])
    parser.add_argument("--dataset", choices=["TMS", "AB"], help="counts, detect: the dataset")
    parser.add_argument("--mdata", help="counts, detect: the TEST MuData. easysci: the all-nuclei metacell MuData")
    data_paths = load_config()["paths"]["data"]
    parser.add_argument("--nucleus_counts", default=data_paths["easysci_nucleus_junction_counts"],
                        help="easysci: junction reads per nucleus (default paths.data.easysci_nucleus_junction_counts)")
    parser.add_argument("--membership", default=data_paths["easysci_metacell_membership"],
                        help="easysci: nucleus -> metacell table (default paths.data.easysci_metacell_membership)")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()
    if arguments.step in ("counts", "detect") and not (arguments.dataset and arguments.mdata):
        parser.error(f"{arguments.step} needs --dataset and --mdata")
    if arguments.step == "easysci" and not arguments.mdata:
        parser.error("easysci needs --mdata")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    suffix = f"_{arguments.dataset}" if arguments.dataset else ""
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_observed_atses_{arguments.step}{suffix}.json", settings=SETTINGS)
    {"counts": counts, "detect": detect, "easysci": easysci}[arguments.step](arguments)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A per-animal quasi-binomial pseudobulk test per junction (the "count test"), the model-free comparison for SpliceVI's
DS junctions in Figure 4: its top k junctions per cell-type pair (k = SpliceVI's DS junctions at FDR 0.05 for that pair)
are written as DS tables, so that validate_ds_junctions.py checks them against the unseen nuclei exactly as it checks
SpliceVI.

The test, per pair (A vs B) and junction with >= 1 ATSE read in each cell type: a binomial GLM of the per-animal counts
(junction reads out of ATSE reads), logit(PSI) ~ cell type + animal (one column per animal, no intercept), with the
dispersion phi = Pearson chi2 / residual degrees of freedom (at least 1). The cell-type term is tested by the
quasi-likelihood ratio statistic (deviance difference / phi) referred to F(1, residual df). A likelihood ratio is used
because the Wald test returns p near 1 for the clearest differences (a junction used almost always in one cell type and
almost never in the other). A junction without residual degrees of freedom gets p = 1.

Modes:
    test   per pair, on the training nuclei's pseudobulk: <out_dir>/pvalues/<pair>.tsv.gz (intron, p, the training
           reads' raw dPSI, animals with ATSE reads in A and B, statistic, phi, residual df, and the chi2(1) p for
           reference). --task i --n_tasks n runs every n-th pair, and pairs already written are skipped.
    topk   per SpliceVI run: <out_dir>/<out_name>/<pair>/DS.csv.gz in SpliceVI's DS format (proba_ds 1 for the top k by
           p and -1e9 otherwise, so significance at FDR 0.05 returns exactly k, est_prob1 - est_prob2 = the training
           dPSI, n_obs_group1 / 2 = animals with ATSE reads), and <out_dir>/<out_name>.tsv (k per pair). out_name is
           topk_<run folder name>[_support<K>] by default. With --min_support K, only junctions with reads in >= K
           metacells of both cell types compete, k is SpliceVI's DS junctions among them, and n_obs_group1 / 2 are
           those metacell counts.

Usage:
    python evaluate/easysci/count_test.py test --pseudobulk_dir <training nuclei pairs> --out_dir <dir>
    python evaluate/easysci/count_test.py topk --out_dir <dir> --splicevi_dir <run> \
        --mdata <EasySci training nuclei .h5mu>
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.config import setting
from common.leafcutter import leafcutter_intron_names, read_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.pseudobulk.raw_effects import pooled_psi_differences

TAG = "COUNT TEST"
FDR = setting("differential_testing.fdr")   # k = SpliceVI's DS junctions at this posterior expected FDR
NOT_IN_TOP_K = -1e9                          # proba_ds of the junctions outside the top k


# ----------------------------------------------------------------------------------------------------------------------
# The test
# ----------------------------------------------------------------------------------------------------------------------

def quasi_binomial_test(successes, trials, design):
    """Quasi-likelihood ratio test of the first column of the design in a binomial GLM of successes out of trials.

    Returns (statistic, phi, residual df, p, p_chi2) with statistic = (deviance without the term - deviance with it) /
    phi and phi = Pearson chi2 / residual df of the full model (at least 1). p refers the statistic to F(1, residual
    df), which carries the uncertainty of phi estimated from few animals. p_chi2 refers it to chi2(1) and is written
    for reference only. Rows with no trials and all-zero animal columns are dropped first. A junction without residual
    df gets p = 1, and a fit that fails gives (NaN, NaN, 0, 1, 1).
    """
    import statsmodels.api as sm
    from scipy.stats import chi2
    from scipy.stats import f as f_distribution

    # Rows with trials, and the animal columns that still have a sample
    with_trials = trials > 0
    design = design[with_trials]
    design = design[:, np.r_[True, design[:, 1:].sum(0) > 0]]
    endog = np.c_[successes[with_trials], trials[with_trials] - successes[with_trials]]

    try:
        # The full model (cell type and animals), its dispersion, and the model without the cell-type term
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = sm.GLM(endog, design, family=sm.families.Binomial()).fit()
            residual_df = float(full.df_resid)
            phi = max(1.0, float(full.pearson_chi2 / max(residual_df, 1)))
            animals_only = sm.GLM(endog, design[:, 1:], family=sm.families.Binomial()).fit()
            statistic = max(animals_only.deviance - full.deviance, 0.0) / phi

        # p from F(1, residual df), and from chi2(1) for reference
        p_chi2 = float(chi2.sf(statistic, 1))
        p = float(f_distribution.sf(statistic, 1, residual_df)) if residual_df > 0 else 1.0
        return (statistic, phi, residual_df, (p if np.isfinite(p) else 1.0),
                (p_chi2 if np.isfinite(p_chi2) else 1.0))
    except Exception:   # statsmodels raises several error types on a singular fit
        return np.nan, np.nan, 0.0, 1.0, 1.0


def test_pair(pair_dir: str, type_a: str, type_b: str) -> pd.DataFrame:
    """The test for every junction of a pair with ATSE reads in both cell types."""
    counts = read_leafcutter_counts(os.path.join(pair_dir, "leafcutter_counts.txt.gz"))
    raw, atse_reads, columns_a, columns_b = pooled_psi_differences(counts, type_a, type_b)

    # Design: the cell-type term (1 for A), then one column per animal (each animal has one sample of A and one of B)
    n_animals = len(columns_a)
    cell_type_term = np.r_[np.ones(n_animals), np.zeros(n_animals)]
    design = np.c_[cell_type_term, np.vstack([np.eye(n_animals), np.eye(n_animals)])]

    # Junction reads (successes) and ATSE reads (trials) per sample, and the animals with reads in each cell type
    successes = counts[columns_a + columns_b].values.astype(float)
    trials = atse_reads[columns_a + columns_b].values.astype(float)
    animals_a, animals_b = ((trials[:, :n_animals] > 0).sum(1),
                            (trials[:, n_animals:] > 0).sum(1))

    # The test of every junction with ATSE reads in both cell types
    tested = np.flatnonzero((raw.nA > 0).values & (raw.nB > 0).values)
    results = np.array([quasi_binomial_test(successes[i], trials[i], design) for i in tested]).reshape(-1, 5)

    return pd.DataFrame({"intron": counts.index[tested],
                         "p": results[:, 3],
                         "raw_dpsi": raw.raw_dpsi.values[tested],
                         "mice_A": animals_a[tested],
                         "mice_B": animals_b[tested],
                         "stat": results[:, 0],
                         "phi": results[:, 1],
                         "df_resid": results[:, 2],
                         "p_F": results[:, 3],
                         "p_chi2": results[:, 4]})


def run_test(arguments) -> None:
    """Test every pair of this task (every n-th pair), skipping pairs already written."""
    # This task's pairs: every n_tasks-th pair from its index on
    pairs = sorted(p for p in os.listdir(arguments.pseudobulk_dir) if "__vs__" in p)[arguments.task::arguments.n_tasks]

    os.makedirs(os.path.join(arguments.out_dir, "pvalues"), exist_ok=True)
    write_run_record(os.path.join(arguments.out_dir, "pvalues"), vars(arguments),
                     file_name=f"run_info_task{arguments.task}.json")

    for pair in pairs:
        out = os.path.join(arguments.out_dir, "pvalues", f"{pair}.tsv.gz")
        if os.path.exists(out):
            log(TAG, f"{pair} exists, skipped")
            continue

        type_a, type_b = pair.split("__vs__")
        table = test_pair(os.path.join(arguments.pseudobulk_dir, pair), type_a, type_b)
        table.to_csv(out, sep="\t", index=False)
        log(TAG, f"{pair}: {len(table):,} junctions tested, {(table.p < 0.05).sum():,} with p < 0.05, "
                 f"{(table.df_resid <= 0).sum():,} without residual df")


# ----------------------------------------------------------------------------------------------------------------------
# The top k junctions per pair, as DS tables
# ----------------------------------------------------------------------------------------------------------------------

def junction_of_intron(mdata_path: str) -> dict:
    """{LeafCutter intron name: (junction_id, gene_name)} from the splicing var of a MuData file."""
    splicing_var = read_h5mu_element(mdata_path, "mod/splicing/var")[["junction_id", "event_id", "gene_name"]]
    splicing_var = splicing_var.astype(str)
    return dict(zip(leafcutter_intron_names(splicing_var), zip(splicing_var.junction_id, splicing_var.gene_name)))


def top_k_table(pvalues: pd.DataFrame, splicevi_ds: pd.DataFrame, junction_of: dict, min_support: int):
    """The count test's DS table of one pair, with its top k junctions marked, and k."""
    significant = significant_at_fdr(splicevi_ds.proba_ds, FDR)   # over all junctions, as SpliceVI's own tables
    table = pvalues[pvalues.intron.isin(junction_of)].copy()
    table["junction_id"] = table.intron.map(lambda intron: junction_of[intron][0])

    # With --min_support, only read-supported junctions compete, for both methods
    if min_support > 0:
        supported = np.minimum(splicevi_ds.n_obs_group1, splicevi_ds.n_obs_group2).values >= min_support
        k = int((significant & supported).sum())
        metacells = splicevi_ds[supported].set_index("junction_id")[["n_obs_group1", "n_obs_group2"]]
        table = table[table.junction_id.isin(metacells.index)].copy()
    else:
        k = int(significant.sum())

    # The top k by p (ties in table order), in SpliceVI's DS format
    table = table.sort_values("p", kind="stable").reset_index(drop=True)
    table["proba_ds"] = np.where(np.arange(len(table)) < k, 1.0, NOT_IN_TOP_K)
    table["gene_name"] = table.intron.map(lambda intron: junction_of[intron][1])
    table["est_prob1"], table["est_prob2"] = table.raw_dpsi.fillna(0), 0.0
    if min_support > 0:
        table["n_obs_group1"], table["n_obs_group2"] = metacells.loc[table.junction_id].values.T
    else:
        table["n_obs_group1"], table["n_obs_group2"] = table.mice_A, table.mice_B
    return table, k


def run_topk(arguments) -> None:
    """Write the top-k DS tables of every pair that has both the test and the SpliceVI run."""
    junction_of = junction_of_intron(arguments.mdata)

    # The output folder: --out_name, or named after the SpliceVI run and the read support
    run = os.path.basename(os.path.normpath(arguments.splicevi_dir))
    folder = arguments.out_name or (f"topk_{run}"
                                    + (f"_support{arguments.min_support}" if arguments.min_support > 0 else ""))
    write_run_record(os.path.join(arguments.out_dir, folder), vars(arguments))

    rows = []
    for name in sorted(n for n in os.listdir(os.path.join(arguments.out_dir, "pvalues")) if n.endswith(".tsv.gz")):
        pair = name.replace(".tsv.gz", "")
        ds_path = os.path.join(arguments.splicevi_dir, pair, "DS.csv.gz")
        if not os.path.exists(ds_path):
            continue

        # The pair's test p-values and SpliceVI's DS table, which sets k
        splicevi_ds = pd.read_csv(ds_path, usecols=["junction_id", "proba_ds", "n_obs_group1", "n_obs_group2"])
        pvalues = pd.read_csv(os.path.join(arguments.out_dir, "pvalues", name), sep="\t")
        table, k = top_k_table(pvalues, splicevi_ds, junction_of, arguments.min_support)

        # The top-k table in SpliceVI's DS format, and the pair's summary
        pair_dir = os.path.join(arguments.out_dir, folder, pair)
        os.makedirs(pair_dir, exist_ok=True)
        columns = ["junction_id", "gene_name", "proba_ds", "est_prob1", "est_prob2", "n_obs_group1", "n_obs_group2",
                   "p"]
        table[columns].to_csv(os.path.join(pair_dir, "DS.csv.gz"), index=False)
        rows.append(dict(pair=pair,
                         splicevi_calls=k,
                         count_test_tested=len(table),
                         count_test_calls=int(min(k, len(table))),
                         p_at_k=float(table.p.iloc[k - 1]) if 0 < k <= len(table) else np.nan))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(arguments.out_dir, f"{folder}.tsv"), sep="\t", index=False)
    log(TAG, f"{folder}: {len(summary)} pairs, median k {summary.splicevi_calls.median():.0f}, pairs where fewer "
             f"junctions were tested than k: {(summary.count_test_tested < summary.splicevi_calls).sum()}")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["test", "topk"])
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--pseudobulk_dir", help="test: the training nuclei's pair folders")
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--n_tasks", type=int, default=1)
    parser.add_argument("--splicevi_dir", help="topk: the SpliceVI DS run that sets k per pair")
    parser.add_argument("--mdata", help="topk: the EasySci training-nuclei MuData (junction ids and ATSEs)")
    parser.add_argument("--min_support", type=int, default=0,
                        help="topk: only junctions with reads in >= K metacells of both cell types")
    parser.add_argument("--out_name", default=None, help="topk: name of the output folder and summary table")
    arguments = parser.parse_args()

    # Each mode's required options
    if arguments.mode == "test" and not arguments.pseudobulk_dir:
        parser.error("test needs --pseudobulk_dir")
    if arguments.mode == "topk" and not (arguments.splicevi_dir and arguments.mdata):
        parser.error("topk needs --splicevi_dir and --mdata")
    return arguments


def main():
    """Run the test or write the top-k tables."""
    arguments = parse_arguments()

    run_test(arguments) if arguments.mode == "test" else run_topk(arguments)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Follow-up comparisons of SpliceVI and the pseudobulk count test on the downsampled AB data (Figure 3e and the DS
settings supplementary figure, and their numbers). Only existing results are scored: SpliceVI's DS with the DM
posterior sample, and the count test's p-values (evaluate/easysci/count_test.py test on the downsampled pseudobulk).

SpliceVI's curve is its read-supported one (read support = min(n_obs_group1, n_obs_group2) >= 3), ranked by proba_ds.
The test's is ranked by p among junctions with downsampled |dPSI| >= 0.1. Curves pool the pairs, take ties together
and report the real junctions at the deepest point with precision >= each target.

    1. Reference A (full-depth LeafCutter finds the junction, among introns it tested) and reference B (full-depth
       pooled dPSI >= 0.1 in the method's direction, among junctions with >= 20 full-depth ATSE reads in each cell
       type): real junctions at each precision target, SpliceVI's operating point (expected FDR 0.05, read support
       >= 3) and the test's own DS junctions (per pair Benjamini-Hochberg < 0.05, |dPSI| >= 0.1)
       -> curves_A_B.tsv
    2. The Figure 4e design: per pair, SpliceVI's read-supported DS junctions at expected FDR 0.05 against as many of
       the test's smallest p among the same read-supported junctions. Share true per method, by the pair's rare cell
       types (fewer than rare_metacells metacells) -> fig4e_design_per_pair.tsv, fig4e_design_summary.tsv,
       metacells_per_type.tsv
    3. Reference A at precision 0.7: the real junctions both methods find, only SpliceVI, only the test, and the
       junctions the test cannot test (overlap_at_0_7.tsv). Curves within strata of read support, of the donor groups
       with reads in the less-covered cell type, and of the pair's total downsampled reads (strata_A.tsv)
    4. A check that the test's pseudobulk is the sum of the downsampled metacells per donor group and cell type, for one
       pair (same_reads_check.tsv)

Usage:
    export PYTHONPATH=$PWD
    python evaluate/downsampled_allen/count_test_followups.py --full_depth_pairs <pairs_full> \\
        --thinned_pairs <pairs_thinned> --splicevi_de_ds_dir <splicevi_de_ds> \\
        --downsampled_mdata <downsampled .h5mu> --count_test_dir <count test dir> --out_dir <dir>

The SpliceVI DS run is the settings' splicevi_run (<run>/<setting> inside --splicevi_de_ds_dir).
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import setting
from common.leafcutter import (junction_to_intron, leafcutter_significant, read_leafcutter_counts,
                               read_leafcutter_results)
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.downsampled_allen.full_depth_truth import benjamini_hochberg, junction_psi_differences, ranked_cuts

TAG = "COUNT TEST FOLLOW-UPS"
FDR = setting("differential_testing.fdr")
DELTA_PSI = setting("differential_testing.delta_psi")
SETTINGS = setting("evaluation.downsampled_allen.count_test_followups")


# ----------------------------------------------------------------------------------------------------------------------
# The junction table
# ----------------------------------------------------------------------------------------------------------------------
def own_significant(results: pd.DataFrame) -> pd.Series:
    """The test's own DS flag per intron (before the |dPSI| filter): Benjamini-Hochberg adjusted p < fdr within the
    pair, over its tested junctions."""
    tested = results.p.notna()
    adjusted = pd.Series(np.nan, index=results.index)
    adjusted[tested] = benjamini_hochberg(results.p[tested].values)
    return adjusted < FDR


def pair_rows(arguments, pair: str, intron_of: dict, settings) -> pd.DataFrame:
    """Per junction of one pair: SpliceVI's and the test's scores and effects, read support, the test's donor groups,
    references A and B. Reads --full_depth_pairs, --splicevi_de_ds_dir and --count_test_dir."""
    type_a, type_b = pair.split("__vs__")

    # Full depth: what LeafCutter tested and found (reference A), and the pooled dPSI (reference B)
    full_dir = os.path.join(arguments.full_depth_pairs, pair)
    leafcutter = read_leafcutter_results(full_dir)
    tested, real = set(leafcutter.index), leafcutter_significant(leafcutter, FDR, DELTA_PSI)
    full_depth = junction_psi_differences(full_dir, type_a, type_b)

    # SpliceVI on the downsampled data, with its FDR 0.05 flag
    ds = pd.read_csv(os.path.join(arguments.splicevi_de_ds_dir, settings["splicevi_run"], pair, "DS.csv.gz"))
    ds["intron"] = ds.junction_id.astype(str).map(intron_of)
    ds["call05"] = np.asarray(significant_at_fdr(ds.proba_ds, FDR))

    # The count test's p-values on the downsampled pseudobulk
    test = pd.read_csv(os.path.join(arguments.count_test_dir, "pvalues", f"{pair}.tsv.gz"),
                       sep="\t").set_index("intron")

    # One row per SpliceVI junction, with the test's values beside it
    rows = pd.DataFrame({"pair": pair,
                         "intron": ds.intron.values,
                         "p_sv": ds.proba_ds.values,
                         "dpsi_sv": (ds.est_prob1 - ds.est_prob2).values,
                         "support": np.minimum(ds.n_obs_group1, ds.n_obs_group2).values,
                         "call05": ds.call05.values})
    matched = test.reindex(rows.intron)
    rows["p_ct"], rows["dpsi_ct"] = matched.p.values, matched.raw_dpsi.values
    rows["groups_min"] = np.minimum(matched.mice_A.values, matched.mice_B.values)

    # Reference A: LeafCutter at full depth
    rows["lc_tested"], rows["lc_real"] = rows.intron.isin(tested).values, rows.intron.isin(real).values

    # Reference B: the full-depth pooled dPSI, among junctions with enough full-depth reads
    reference = full_depth.reindex(rows.intron)
    min_reads = settings["min_full_reads"]
    rows["full_dpsi"] = reference.raw_dpsi.values
    rows["scored_B"] = ((reference.nA >= min_reads)
                        & (reference.nB >= min_reads)
                        & np.isfinite(reference.raw_dpsi)).values

    # The test's own DS junctions: BH-adjusted p < 0.05 and |dPSI| >= 0.1
    rows["own_ct"] = rows.intron.map(own_significant(test)).fillna(False).values & (np.abs(rows.dpsi_ct) >= DELTA_PSI)
    return rows


def junction_table(arguments, settings) -> tuple:
    """Every junction of every pair, with references B per method and the pair's downsampled reads, and the reads.
    Reads --downsampled_mdata, --full_depth_pairs and --thinned_pairs, and the options of pair_rows."""
    intron_of = junction_to_intron(arguments.downsampled_mdata)
    pairs = sorted(pair for pair in os.listdir(arguments.full_depth_pairs) if "__vs__" in pair)
    junctions = pd.concat([pair_rows(arguments, pair, intron_of, settings) for pair in pairs], ignore_index=True)

    # Reference B per method: the full-depth dPSI is at least 0.1 in the method's direction
    junctions["B_sv"] = np.sign(junctions.dpsi_sv) * junctions.full_dpsi >= DELTA_PSI
    junctions["B_ct"] = np.sign(junctions.dpsi_ct) * junctions.full_dpsi >= DELTA_PSI

    # Each pair's total downsampled junction reads (for the strata)
    pair_reads = {pair: float(read_leafcutter_counts(os.path.join(arguments.thinned_pairs, pair,
                                                                  "leafcutter_counts.txt.gz")).values.sum())
                  for pair in pairs}
    junctions["pair_reads"] = junctions.pair.map(pair_reads)
    log(TAG, f"{len(junctions):,} junction x pair rows; {junctions.p_ct.notna().sum():,} with a test p")
    return junctions, pairs, pair_reads, intron_of


# ----------------------------------------------------------------------------------------------------------------------
# Curves
# ----------------------------------------------------------------------------------------------------------------------
def at_targets(score, real, ascending: bool, targets) -> dict:
    """Real junctions at the deepest point with each precision target, and the first tied block."""
    n_ranked, real_at, precision, _, _ = ranked_cuts(np.asarray(score, float), np.asarray(real, bool), ascending)
    out = {}
    for target in targets:
        reached = np.flatnonzero(precision >= target)
        out[f"real_at_{target}"] = int(real_at[reached.max()]) if len(reached) else 0
    out.update(candidates=len(score), first_block=int(n_ranked[0]), first_block_precision=float(precision[0]))
    return out


def curves_a_b(junctions: pd.DataFrame, settings) -> pd.DataFrame:
    """Section 1: every curve under references A and B, and the two operating points."""
    support = settings["min_support"]
    rows = []

    # The ranked curves: label -> (junctions ranked, score column, rank ascending, method)
    candidates = {
        "SpliceVI (support >= 3)": (
            junctions.support >= support, "p_sv", False, "sv"),
        "SpliceVI (support >= 3, |dPSI| >= 0.1)": (
            (junctions.support >= support) & (junctions.dpsi_sv.abs() >= DELTA_PSI), "p_sv", False, "sv"),
        "Test (|dPSI| >= 0.1)": (
            junctions.p_ct.notna() & (junctions.dpsi_ct.abs() >= DELTA_PSI), "p_ct", True, "ct"),
        "Test (no |dPSI| filter)": (
            junctions.p_ct.notna(), "p_ct", True, "ct")}

    def references(method: str):
        """(reference, universe, real) for references A and B of one method."""
        return (("A", junctions.lc_tested, junctions.lc_real),
                ("B", junctions.scored_B, junctions[f"B_{method}"]))

    # Real junctions at each precision target, per curve and reference
    for label, (chosen, score, ascending, method) in candidates.items():
        for reference, universe, real in references(method):
            subset = junctions[chosen & universe]
            rows.append(dict(curve=label, reference=reference,
                             **at_targets(subset[score].values, real[chosen & universe].values, ascending,
                                          settings["precision_targets"])))

    # The operating points: SpliceVI at expected FDR 0.05, and the test's own DS junctions
    operating = (("SpliceVI operating point (expected FDR 0.05, support >= 3)",
                  junctions.call05 & (junctions.support >= support), "sv"),
                 ("Test own calls (BH < 0.05, |dPSI| >= 0.1)", junctions.own_ct, "ct"))
    for label, chosen, method in operating:
        for reference, universe, real in references(method):
            scored = chosen & universe
            rows.append(dict(curve=label,
                             reference=reference,
                             candidates=int(chosen.sum()),
                             scored=int(scored.sum()),
                             real=int((scored & real).sum()),
                             precision=float((scored & real).sum() / scored.sum())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# The Figure 4e design
# ----------------------------------------------------------------------------------------------------------------------
def metacells_per_type(mdata: str) -> tuple:
    """Metacells per cell type of the downsampled data, and each metacell's cell type."""
    import h5py
    with h5py.File(mdata, "r") as handle:
        group = handle["obs"]["broad_cell_type"]
        cell_types = group["categories"][()].astype(str)[group["codes"][()]]
    return pd.Series(cell_types).value_counts(), cell_types


def figure4e_design(junctions: pd.DataFrame, metacells: pd.Series, settings) -> tuple:
    """Section 2: per pair, SpliceVI's read-supported DS junctions against as many of the test's, and the summary."""
    support = settings["min_support"]
    rare = set(metacells.index[metacells < settings["rare_metacells"]])
    rows = []
    for pair, group in junctions.groupby("pair", sort=False):
        # SpliceVI's read-supported DS junctions of the pair (k of them)
        splicevi = group[group.call05 & (group.support >= support)]
        k = len(splicevi)
        if not k:
            continue

        # The test's k best read-supported junctions
        test = group[(group.support >= support) & group.p_ct.notna()].sort_values("p_ct", kind="stable").head(k)

        # Share real under each reference, per method
        row = dict(pair=pair, k=k, rare_types=sum(name in rare for name in pair.split("__vs__")))
        for method, chosen in (("sv", splicevi), ("ct", test)):
            scored_b, scored_a = chosen[chosen.scored_B], chosen[chosen.lc_tested]
            row.update({f"n_B_{method}": len(scored_b),
                        f"true_B_{method}": float(scored_b[f"B_{method}"].mean()) if len(scored_b) else np.nan,
                        f"n_A_{method}": len(scored_a),
                        f"true_A_{method}": float(scored_a.lc_real.mean()) if len(scored_a) else np.nan})
        rows.append(row)
    per_pair = pd.DataFrame(rows)

    # Summary over the pairs with enough scored junctions, overall and by the number of rare cell types
    summary = []
    for reference in ("B", "A"):
        enough = per_pair[(per_pair[f"n_{reference}_sv"] >= settings["min_scored_per_pair"])
                          & (per_pair[f"n_{reference}_ct"] >= settings["min_scored_per_pair"])]
        for label, subset in [("all", enough)] + [(f"{n} rare", enough[enough.rare_types == n]) for n in (0, 1, 2)]:
            splicevi, test = subset[f"true_{reference}_sv"], subset[f"true_{reference}_ct"]
            summary.append(dict(reference=reference,
                                group=label,
                                pairs=len(subset),
                                splicevi_median=splicevi.median(),
                                test_median=test.median(),
                                pairs_splicevi_higher=int((splicevi > test).sum()),
                                pairs_tied=int((splicevi == test).sum())))
    return per_pair, pd.DataFrame(summary)


# ----------------------------------------------------------------------------------------------------------------------
# Overlap and strata under reference A
# ----------------------------------------------------------------------------------------------------------------------
def top_real(junctions: pd.DataFrame, chosen, score: str, ascending: bool, target: float) -> set:
    """The real (pair, intron) junctions down to the deepest point with precision >= target (reference A)."""
    subset = junctions[chosen & junctions.lc_tested]
    n_ranked, _, precision, order, _ = ranked_cuts(subset[score].values.astype(float), subset.lc_real.values,
                                                   ascending)
    reached = np.flatnonzero(precision >= target)
    if not len(reached):
        return set()
    top = subset.iloc[order[: n_ranked[reached.max()]]]
    return {(pair, intron) for pair, intron, real in zip(top.pair, top.intron, top.lc_real) if real}


def overlap(junctions: pd.DataFrame, settings) -> dict:
    """Section 3: the real junctions found by both, only SpliceVI, only the test, and the untestable junctions."""
    target = settings["overlap_precision"]

    # Each method's real junctions down to the target precision
    splicevi = top_real(junctions, junctions.support >= settings["min_support"], "p_sv", False, target)
    test = top_real(junctions, junctions.p_ct.notna() & (junctions.dpsi_ct.abs() >= DELTA_PSI), "p_ct", True, target)

    # Junctions LeafCutter tested at full depth but the test could not test
    untestable = junctions[junctions.p_ct.isna() & junctions.lc_tested]

    return dict(real_both=len(splicevi & test),
                real_splicevi_only=len(splicevi - test),
                real_test_only=len(test - splicevi),
                lc_tested_junctions=int(junctions.lc_tested.sum()),
                untestable_lc_tested=len(untestable),
                untestable_no_read_in_a_type=int((untestable.groups_min.isna()).sum()),
                untestable_no_df=int(untestable.groups_min.notna().sum()),
                splicevi_real_at_0_7_in_untestable=len(splicevi & set(zip(untestable.pair, untestable.intron))))


def strata(junctions: pd.DataFrame, pair_reads: dict, settings) -> pd.DataFrame:
    """Section 3: both methods' curves within strata of read support, donor groups and the pair's reads."""
    # The strata: read support, the test's donor groups, and the pair's reads (tertiles)
    junctions["sup_bin"] = pd.cut(junctions.support, [2, 9, 49, np.inf], labels=["3-9", "10-49", "50+"]).astype(str)
    junctions["grp_bin"] = np.where(junctions.p_ct.isna(), "untestable",
                                    pd.cut(junctions.groups_min, [0, 2, 4, np.inf], labels=["1-2", "3-4", "5+"])
                                    .astype(str))
    tertiles = pd.qcut(pd.Series(pair_reads), 3, labels=["low", "mid", "high"])
    junctions["reads_bin"] = junctions.pair.map(tertiles).astype(str)

    # Both methods' curves within each stratum (reference A)
    rows = []
    for stratum in ("sup_bin", "grp_bin", "reads_bin"):
        for value, subset in junctions[junctions.lc_tested].groupby(stratum):
            for label, chosen, score, ascending in (
                    ("SpliceVI", subset.support >= settings["min_support"], "p_sv", False),
                    ("Test", subset.p_ct.notna() & (subset.dpsi_ct.abs() >= DELTA_PSI), "p_ct", True)):
                candidates = subset[chosen]
                if len(candidates) < settings["min_stratum_candidates"]:
                    rows.append(dict(stratum=stratum, bin=value, method=label, candidates=len(candidates)))
                    continue
                rows.append(dict(stratum=stratum, bin=value, method=label,
                                 **at_targets(candidates[score].values, candidates.lc_real.values, ascending,
                                              settings["precision_targets"]),
                                 real_total=int(candidates.lc_real.sum())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# The same-reads check
# ----------------------------------------------------------------------------------------------------------------------
def same_reads_check(thinned_pairs: str, mdata: str, pairs, intron_of: dict, cell_types, settings) -> dict:
    """Section 4: the test's pseudobulk of one pair equals the downsampled metacells summed per donor group and cell
    type, for every junction."""
    import h5py
    from anndata.io import read_elem
    pair = settings["same_reads_pair"]
    if not os.path.exists(os.path.join(thinned_pairs, pair)):
        pair = pairs[0]

    # The metacells' donor groups and junction reads
    with h5py.File(mdata, "r") as handle:
        obs = handle["obs"]
        animal = (obs["animal"]["categories"][()].astype(str)[obs["animal"]["codes"][()]]
                  if "categories" in obs["animal"] else obs["animal"][()].astype(str))
        group = handle["mod/splicing/layers/cell_by_junction_matrix"]
        reads = sp.csr_matrix((group["data"][()], group["indices"][()], group["indptr"][()]),
                              shape=tuple(group.attrs["shape"]))
        var = read_elem(handle["mod/splicing/var"])

    # The test's pseudobulk of the pair, and each LeafCutter intron's junction column
    counts = read_leafcutter_counts(os.path.join(thinned_pairs, pair, "leafcutter_counts.txt.gz"))
    position = pd.Series(range(len(var)), index=[intron_of.get(junction) for junction in var.junction_id.astype(str)])

    # Every pseudobulk column must equal its metacells' reads summed
    differing = checked = 0
    for cell_type in pair.split("__vs__"):
        for column in [name for name in counts.columns if name.startswith(cell_type + "|")]:
            # The column's metacells (cell type and donor group) and their summed reads
            donor_group = column.split("|", 1)[1]
            cells = np.flatnonzero((cell_types == cell_type) & (animal == donor_group))
            summed = np.asarray(reads[cells].sum(0)).ravel()

            # The pseudobulk rows with a junction in the data
            positions = position.reindex(counts.index).values
            known = ~np.isnan(positions)

            # Values that differ between the summed metacells and the pseudobulk
            differing += int((np.abs(summed[positions[known].astype(int)]
                                     - counts[column].values[known]) > 1e-6).sum())
            checked += int(known.sum())

    log(TAG, f"check same reads ({pair}): {checked:,} junction x donor-group values, {differing} differ")
    return dict(pair=pair, values_checked=checked, values_differing=differing)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full_depth_pairs", required=True, help="the pair folders at full depth (pairs_full)")
    parser.add_argument("--thinned_pairs", required=True, help="the pair folders at downsampled depth (pairs_thinned)")
    parser.add_argument("--splicevi_de_ds_dir", required=True,
                        help="the SpliceVI DE / DS runs (evaluate/splicevi_de_ds), holding the run of the settings "
                             "(evaluation.downsampled_allen.count_test_followups.splicevi_run, <run>/<setting>)")
    parser.add_argument("--downsampled_mdata", required=True, help="the downsampled data (junctions, metacells)")
    parser.add_argument("--count_test_dir", required=True, help="count_test.py test on the downsampled pseudobulk")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Writes the follow-up tables."""
    arguments = parse_arguments()
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)
    write_run_record(out, vars(arguments), file_name="run_info_count_test_followups.json", settings=SETTINGS)

    # Section 1: the junction table and the curves under references A and B
    junctions, pairs, pair_reads, intron_of = junction_table(arguments, SETTINGS)
    curves_a_b(junctions, SETTINGS).to_csv(os.path.join(out, "curves_A_B.tsv"), sep="\t", index=False)

    # Section 2: the Figure 4e design
    metacells, cell_types = metacells_per_type(arguments.downsampled_mdata)
    metacells.rename("metacells").to_csv(os.path.join(out, "metacells_per_type.tsv"), sep="\t")
    per_pair, summary = figure4e_design(junctions, metacells, SETTINGS)
    per_pair.to_csv(os.path.join(out, "fig4e_design_per_pair.tsv"), sep="\t", index=False)
    summary.to_csv(os.path.join(out, "fig4e_design_summary.tsv"), sep="\t", index=False)

    # Section 3: overlap and strata
    pd.DataFrame([overlap(junctions, SETTINGS)]).to_csv(os.path.join(out, "overlap_at_0_7.tsv"), sep="\t", index=False)
    strata(junctions, pair_reads, SETTINGS).to_csv(os.path.join(out, "strata_A.tsv"), sep="\t", index=False)

    # Section 4: the same-reads check
    pd.DataFrame([same_reads_check(arguments.thinned_pairs, arguments.downsampled_mdata, pairs, intron_of,
                                   cell_types, SETTINGS)]).to_csv(os.path.join(out, "same_reads_check.tsv"), sep="\t",
                                                                  index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""How often the unseen EasySci nuclei agree with the DS junctions found on the training nuclei: the tables of Figure
4d-e, of the transfer panel in the EasySci validation supplementary figure, and of the numbers printed on the
LeafCutter comparison scatter plots.

A DS junction is confirmed when the unseen nuclei's pooled dPSI is at least 0.1 (in some tables also 0.05) in the
same direction as the method's dPSI. Only junctions that enter validation count, that is, junctions with enough
unseen reads in each cell type ("checkable" in the tables). Every table is built from the outputs of earlier scripts:
    validate_ds_junctions.py   per validation run, ds_validation.tsv and ds_junctions_and_baseline.tsv.gz
    figure4_tables.py          pair_groups.tsv and the SpliceVI against LeafCutter tables
    the pseudobulk of the training nuclei (evaluate/pseudobulk/), for the raw training dPSI of the transfer models

Outputs in --out_dir (the folder and file names the figures and the ledger read):
    fig4c_untestable_size/summary.tsv     DS junctions LeafCutter could not test, against depth-matched junctions
                                          SpliceVI did not find
    fig4d_confirmed/per_pair.tsv, summary.tsv   the same per pair and pair group, confirmed at 0.1 and 0.05
    fig4e_confirmed/per_pair.tsv, summary.tsv   SpliceVI against the count test at the same number of junctions
    unseen_confirmed/transfer_group_confirmed.tsv, _per_pair.tsv   the transfer models by pair group
    unseen_confirmed/transfer_pooled.tsv  the transfer models' untestable DS junctions pooled over pairs
    unseen_confirmed/annotations.tsv      r, sign agreement and share confirmed, per scatter group

Usage:
    python evaluate/easysci/figure4_confirmed.py --validation_dir <validation>/ds --figure4_dir <dir> \\
        --training_pseudobulk_dir <training nuclei pairs> --mdata <EasySci training nuclei .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import load_config, setting
from common.leafcutter import read_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record
from evaluate.easysci.figure4_tables import cell_type_groups, read_obs
from evaluate.easysci.transfer_by_pair_group import GROUP_ORDER, per_pair
from evaluate.pseudobulk.raw_effects import pooled_psi_differences

TAG = "FIGURE 4 CONFIRMED"
SETTINGS = setting("evaluation.easysci_figure4.confirmed")
FDR_LABEL = f"FDR {setting('differential_testing.fdr'):g}"
SIZE_GROUPS = ("both large", "one small", "both small")


def read_junctions(validation_dir: str, run: str, group: str) -> pd.DataFrame:
    """The DS junctions (group "ds_junction") or baseline junctions ("baseline") of a validation run at the FDR level
    of the paper."""
    # round_trip: the values exactly as written (the default parser can differ in the last digit)
    table = pd.read_csv(os.path.join(validation_dir, run, "ds_junctions_and_baseline.tsv.gz"), sep="\t",
                        float_precision="round_trip")
    return table[(table.threshold == FDR_LABEL) & (table.group == group)].drop(columns=["threshold", "group"])


def read_validation(validation_dir: str, run: str) -> pd.DataFrame:
    """A validation run's per-pair table at the FDR level of the paper, indexed by pair."""
    table = pd.read_csv(os.path.join(validation_dir, run, "ds_validation.tsv"), sep="\t")
    return table[table.threshold == FDR_LABEL].set_index("pair")


def add_agreement(junctions: pd.DataFrame, settings) -> pd.DataFrame:
    """The junctions with per-junction sign agreement and whether each is confirmed (one column per threshold)."""
    junctions = junctions.copy()
    signed = np.sign(junctions.dpsi) * junctions.raw_dpsi   # the unseen dPSI in SpliceVI's direction
    junctions["sign"] = (np.sign(junctions.dpsi) == np.sign(junctions.raw_dpsi)).astype(float)
    for column, delta in settings["confirm_thresholds"].items():
        junctions[column] = (signed >= delta).astype(float)
    return junctions


def size_groups(figure4_dir: str) -> pd.Series:
    """The size part of each pair's group (both large, one small, both small), from figure4_tables.py."""
    groups = pd.read_csv(os.path.join(figure4_dir, "pair_groups.tsv"), sep="\t").set_index("pair").group
    return groups.str.extract(rf"^({'|'.join(SIZE_GROUPS)})")[0]


def per_pair_shares(junctions_by_set: dict, settings) -> pd.DataFrame:
    """Per pair and junction set: the number of junctions, the sign agreement and the share of junctions confirmed."""
    columns = ["sign"] + list(settings["confirm_thresholds"])
    aggregations = dict(n=("sign", "size"), **{column: (column, "mean") for column in columns})
    return pd.concat([junctions.groupby("pair").agg(**aggregations).add_suffix("_" + name)
                      for name, junctions in junctions_by_set.items()], axis=1)


# ----------------------------------------------------------------------------------------------------------------------
# Figure 4d-e
# ----------------------------------------------------------------------------------------------------------------------
def untestable_size(untestable, baseline, validation: pd.DataFrame, settings) -> pd.DataFrame:
    """Figure 4d: pooled r, the share confirmed at 0.1 and the sizes of the untestable DS junctions and of the
    depth-matched baseline, all and at depth, then the medians over the pairs Figure 4d draws."""
    def stats(junctions, label):
        """One row of the table: the pooled measures of a set of junctions."""
        same = np.sign(junctions.dpsi) * junctions.raw_dpsi >= settings["confirm_thresholds"]["conf10"]
        return dict(set=label,
                    n=len(junctions),
                    pairs=junctions.pair.nunique(),
                    r=float(np.corrcoef(junctions.dpsi, junctions.raw_dpsi)[0, 1]),
                    share_same_ge_0_1=float(same.mean()),
                    sign_agree=float((np.sign(junctions.dpsi) == np.sign(junctions.raw_dpsi)).mean()),
                    median_abs_raw=float(junctions.raw_dpsi.abs().median()),
                    median_abs_splicevi=float(junctions.dpsi.abs().median()))

    # Pooled over pairs: all junctions that enter validation, and those with more unseen reads (the original labels)
    deep = settings["deep_reads"]
    is_deep = lambda junctions: (junctions.nA >= deep) & (junctions.nB >= deep)   # noqa: E731
    rows = [stats(untestable, "untestable calls, checkable (>= 5 reads per cell type)"),
            stats(baseline, "uncalled depth-matched baseline, checkable"),
            stats(untestable[is_deep(untestable)], f"untestable calls, >= {deep} unseen reads per cell type"),
            stats(baseline[is_deep(baseline)], f"baseline, >= {deep} unseen reads per cell type")]

    # The medians over the pairs Figure 4d draws
    drawn = validation[validation.untestable_n_checkable >= settings["min_per_pair"]]
    rows.append(dict(set=f"per pair, pairs with >= {settings['min_per_pair']} checkable untestable calls (Fig 4c)",
                     n=int(drawn.untestable_n_checkable.sum()),
                     pairs=len(drawn),
                     r=float(drawn.untestable_r_raw.median()),
                     r_baseline=float(drawn.baseline_r_raw.median()),
                     pairs_total=int(len(validation)),
                     pairs_untestable_r_above_baseline=int((drawn.untestable_r_raw > drawn.baseline_r_raw).sum())))
    return pd.DataFrame(rows)


def untestable_by_pair(untestable, baseline, validation, groups, settings):
    """Figure 4d: per pair drawn, the share confirmed of the untestable DS junctions and of the baseline, and their
    medians per pair group."""
    # Per pair drawn (enough untestable DS junctions entering validation)
    pairs = per_pair_shares(dict(calls=untestable, uncalled=baseline), settings)
    pairs = pairs[pairs.index.isin(validation.index[validation.untestable_n_checkable >= settings["min_per_pair"]])]
    pairs = pairs.reset_index()
    pairs["group"] = pairs.pair.map(groups)

    # Medians over all pairs and per pair group
    rows = []
    for name, subset in [("all", pairs)] + [(group, pairs[pairs.group == group]) for group in SIZE_GROUPS]:
        rows.append(dict(group=name,
                         pairs=len(subset),
                         conf10_calls_median=subset.conf10_calls.median(),
                         conf10_uncalled_median=subset.conf10_uncalled.median(),
                         conf10_pairs_calls_higher=int((subset.conf10_calls > subset.conf10_uncalled).sum()),
                         conf10_pairs_uncalled_higher_or_tied=int((subset.conf10_calls
                                                                   <= subset.conf10_uncalled).sum()),
                         conf05_calls_median=subset.conf05_calls.median(),
                         conf05_uncalled_median=subset.conf05_uncalled.median(),
                         conf10_uncalled_min=subset.conf10_uncalled.min(),
                         conf10_uncalled_max=subset.conf10_uncalled.max(),
                         conf10_calls_min=subset.conf10_calls.min()))
    return pairs, pd.DataFrame(rows)


def against_count_test(junctions_by_method: dict, groups, settings):
    """Figure 4e: per pair with enough junctions of both methods, the share confirmed for SpliceVI and the count
    test, and per pair group their medians, the pairs where SpliceVI is higher and the pooled r."""
    # Per pair with enough junctions of both methods
    pairs = per_pair_shares(junctions_by_method, settings).reset_index()
    pairs["group"] = pairs.pair.map(groups)
    enough = np.all([pairs[f"n_{method}"] >= settings["min_per_pair"] for method in junctions_by_method], axis=0)
    pairs = pairs[enough].reset_index(drop=True)

    rows = []
    for name, subset in [("all", pairs)] + [(group, pairs[pairs.group == group]) for group in SIZE_GROUPS]:
        row = dict(group=name, pairs=len(subset))

        # Medians of each measure and the pairs where SpliceVI is higher or tied
        for measure in ["sign"] + list(settings["confirm_thresholds"]):
            row[f"{measure}_splicevi_median"] = subset[f"{measure}_splicevi"].median()
            row[f"{measure}_count_test_median"] = subset[f"{measure}_count_test"].median()
            row[f"{measure}_pairs_splicevi_higher"] = int((subset[f"{measure}_splicevi"]
                                                           > subset[f"{measure}_count_test"]).sum())
            row[f"{measure}_pairs_tied"] = int((subset[f"{measure}_splicevi"]
                                                == subset[f"{measure}_count_test"]).sum())

        # Pooled over the group's pairs, per method
        for method, junctions in junctions_by_method.items():
            in_pairs = junctions[junctions.pair.isin(subset.pair)]
            row[f"r_{method}"] = float(np.corrcoef(in_pairs.dpsi, in_pairs.raw_dpsi)[0, 1])
            row[f"calls_{method}"] = len(in_pairs)
            row[f"conf10_pooled_{method}"] = float(in_pairs.conf10.mean())
        rows.append(row)
    return pairs, pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# The transfer models and the scatter annotations
# ----------------------------------------------------------------------------------------------------------------------
def transfer_by_group(arguments, settings_transfer) -> tuple:
    """The transfer models' sign agreement and share confirmed of untestable DS junctions per pair, and the DM-sample
    medians per pair group and over all pairs."""
    # Per pair, from transfer_by_pair_group.py
    groups = cell_type_groups(read_obs(arguments.mdata), arguments.cell_type_mapping,
                              setting("evaluation.easysci_figure4.small_metacells"))
    options = argparse.Namespace(fdr=setting("differential_testing.fdr"), min_entered=settings_transfer["min_entered"])
    pairs = per_pair(arguments.validation_dir, groups, options, with_confirmed=True)
    pairs = pairs[["pair", "group", "model", "option", "n_called", "untestable_n_checkable", "untestable_sign",
                   "untestable_confirmed"]]

    # The DM posterior sample's medians per pair group and over all pairs (the original column names)
    sample = pairs[pairs.option == "DM sample"]
    measures = ["untestable_sign", "untestable_confirmed"]
    table = pd.concat([sample.groupby(["group", "model"])[measures].median().reset_index(),
                       sample.groupby("model")[measures].median().reset_index().assign(group="all pairs")],
                      ignore_index=True)
    table = table.rename(columns={"untestable_sign": "DS untestable sign (DM sample)",
                                  "untestable_confirmed": "DS untestable confirmed (DM sample)"})
    table["group"] = pd.Categorical(table.group, GROUP_ORDER, ordered=True)
    return pairs, table.sort_values(["group", "model"])


def transfer_pooled(arguments, settings) -> pd.DataFrame:
    """Each transfer model's untestable DS junctions that enter validation, pooled over pairs: sign agreement and
    share confirmed, those of the raw training-nuclei dPSI (junctions without training reads count as not
    confirmed), and the same on the junctions both models find."""
    # Each model's untestable DS junctions entering validation, with the raw training-nuclei dPSI
    untestable = {}
    for model, run in settings["transfer_pooled_runs"].items():
        junctions = read_junctions(arguments.validation_dir, run, "ds_junction")
        junctions["train"] = np.nan
        for pair, rows in junctions.groupby("pair", sort=False):
            type_a, type_b = pair.split("__vs__")
            counts = read_leafcutter_counts(os.path.join(arguments.training_pseudobulk_dir, pair,
                                                         "leafcutter_counts.txt.gz"))
            effects = pooled_psi_differences(counts, type_a, type_b)[0]
            junctions.loc[rows.index, "train"] = effects.raw_dpsi.reindex(rows.intron).values
        untestable[model] = junctions[junctions.checkable & ~junctions.lc_tested]
        log(TAG, f"{model}: {len(junctions)} DS junctions, {len(untestable[model])} untestable entering validation")

    def agreement(junctions, estimate):
        """Sign agreement and share confirmed of an estimate against the unseen nuclei's raw dPSI."""
        return dict(calls=len(junctions),
                    sign=float((np.sign(estimate) == np.sign(junctions.raw_dpsi)).mean()),
                    validated=float((np.sign(estimate) * junctions.raw_dpsi
                                     >= settings["confirm_thresholds"]["conf10"]).mean()))

    # Each model's own junctions, beside the raw training dPSI on the same junctions (the original set labels)
    rows = []
    for model, junctions in untestable.items():
        training = junctions.train.fillna(0)
        rows.append(dict(model=model,
                         set="own calls",
                         **agreement(junctions, junctions.dpsi),
                         raw_train_sign=float((np.sign(training) == np.sign(junctions.raw_dpsi)).mean()),
                         raw_train_validated=float((np.sign(training) * junctions.raw_dpsi
                                                    >= settings["confirm_thresholds"]["conf10"]).mean()),
                         no_training_reads=int(junctions.train.isna().sum())))

    # The junctions both models find
    keys = [set(zip(junctions.pair, junctions.junction_id)) for junctions in untestable.values()]
    shared = keys[0] & keys[1]
    for model, junctions in untestable.items():
        both = junctions[[key in shared for key in zip(junctions.pair, junctions.junction_id)]]
        rows.append(dict(model=model, set="calls both models make", **agreement(both, both.dpsi)))
    return pd.DataFrame(rows)


def scatter_annotations(figure4_dir: str, settings) -> pd.DataFrame:
    """Per DS option and scatter group (found by SpliceVI only, both, LeafCutter only, neither), over the introns
    LeafCutter tested that enter validation: each method's r with the unseen raw dPSI, sign agreement and confirmed
    share."""
    min_reads = setting("evaluation.easysci_validation.min_reads")
    rows = []
    for option, name in settings["annotation_tables"].items():
        # The introns that enter validation, and which method finds each DS
        table = pd.read_csv(os.path.join(figure4_dir, f"{name}.tsv"), sep="\t")
        table = table[(table.reads_A_unseen >= min_reads) & (table.reads_B_unseen >= min_reads)]
        splicevi, leafcutter = (table.splicevi_call.astype(bool),
                                table.leafcutter_call.astype(bool))

        # Each scatter group, measured for both methods
        for group, selected in (("SpliceVI only", splicevi & ~leafcutter),
                                ("Both", splicevi & leafcutter),
                                ("LeafCutter only", ~splicevi & leafcutter),
                                ("Neither", ~splicevi & ~leafcutter)):
            subset = table[selected]
            for method in ("splicevi", "leafcutter"):
                estimate = subset[f"{method}_dpsi"]
                rows.append(dict(table=name,
                                 setting=option,
                                 group=group,
                                 method=method,
                                 n=len(subset),
                                 r=(float(np.corrcoef(estimate, subset.raw_dpsi_unseen)[0, 1]) if len(subset) > 2
                                    else np.nan),
                                 sign=float((np.sign(estimate) == np.sign(subset.raw_dpsi_unseen)).mean()),
                                 confirmed=float((np.sign(estimate) * subset.raw_dpsi_unseen
                                                  >= settings["confirm_thresholds"]["conf10"]).mean())))
    return pd.DataFrame(rows)


def write(table: pd.DataFrame, out_dir: str, folder: str, name: str) -> None:
    """Writes a table to out_dir/folder/name."""
    os.makedirs(os.path.join(out_dir, folder), exist_ok=True)
    table.to_csv(os.path.join(out_dir, folder, name), sep="\t", index=False)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--validation_dir", required=True,
                        help="the DS validation runs (evaluate/easysci/validation/ds), named as in the settings")
    parser.add_argument("--figure4_dir", required=True, help="outputs of figure4_tables.py")
    parser.add_argument("--training_pseudobulk_dir", required=True,
                        help="pseudobulk pair folders of the training nuclei")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (metacells per cell type)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cell_type_mapping",
                        default=load_config()["paths"]["data"]["easysci_allen_cell_type_mapping"])
    return parser.parse_args()


def main():
    """Builds and writes every table."""
    arguments = parse_arguments()
    settings = SETTINGS
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_figure4_confirmed.json", settings=settings)
    groups = size_groups(arguments.figure4_dir)

    # Figure 4d: the untestable DS junctions and the depth-matched baseline
    run = settings["untestable_run"]
    ds_junctions = read_junctions(arguments.validation_dir, run, "ds_junction")
    baseline = read_junctions(arguments.validation_dir, run, "baseline")
    validation = read_validation(arguments.validation_dir, run)
    untestable = add_agreement(ds_junctions[ds_junctions.checkable & ~ds_junctions.lc_tested], settings)
    baseline_entering = add_agreement(baseline[baseline.checkable], settings)
    write(untestable_size(untestable, baseline_entering, validation, settings), arguments.out_dir,
          "fig4c_untestable_size", "summary.tsv")
    pairs, summary = untestable_by_pair(untestable, baseline_entering, validation, groups, settings)
    write(pairs, arguments.out_dir, "fig4d_confirmed", "per_pair.tsv")
    write(summary, arguments.out_dir, "fig4d_confirmed", "summary.tsv")

    # Figure 4e: SpliceVI against the count test
    by_method = {}
    for method, method_run in settings["count_test_runs"].items():
        junctions = read_junctions(arguments.validation_dir, method_run, "ds_junction")
        by_method[method] = add_agreement(junctions[junctions.checkable], settings)
    pairs, summary = against_count_test(by_method, groups, settings)
    write(pairs, arguments.out_dir, "fig4e_confirmed", "per_pair.tsv")
    write(summary, arguments.out_dir, "fig4e_confirmed", "summary.tsv")

    # The transfer models and the scatter annotations
    pairs, table = transfer_by_group(arguments, setting("evaluation.easysci_transfer.by_pair_group"))
    write(pairs, arguments.out_dir, "unseen_confirmed", "transfer_group_confirmed_per_pair.tsv")
    write(table, arguments.out_dir, "unseen_confirmed", "transfer_group_confirmed.tsv")
    write(transfer_pooled(arguments, settings), arguments.out_dir, "unseen_confirmed", "transfer_pooled.tsv")
    write(scatter_annotations(arguments.figure4_dir, settings), arguments.out_dir, "unseen_confirmed",
          "annotations.tsv")
    log(TAG, "done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""How many DE genes and DS junctions each method finds, per data set and depth, and how the sets overlap (numbers in
the Results on the downsampled AB data and on EasySci). Only existing results are read.

Rules, as in the scoring of each data set:
    DESeq2       adjusted p < fdr, among the genes DESeq2 tested
    LeafCutter   cluster p.adjust < fdr (clusters tested successfully) and |intron dPSI| >= delta_psi
    SpliceVI     significant at posterior expected FDR fdr (common/significance.py) over all junctions (or genes) of a
                 pair. Read support >= 3 = min(n_obs_group1, n_obs_group2) >= 3, applied after. DS from the DM
                 posterior sample runs, DE from the ZINB expected runs (the paper's settings)
    count test   its top-k DS tables (evaluate/easysci/count_test.py topk, k = SpliceVI's read-supported DS
                 junctions per pair), with the same rule
Data sets: the downsampled AB run (45 pairs, with DESeq2 and LeafCutter at full and downsampled depth and SpliceVI on
the downsampled data), and EasySci (the training nuclei, with the transfer model with fine-tuned decoders). A DS
junction's ATSE is its LeafCutter cluster, and its gene the ATSE's gene id. An EasySci DS junction is untestable by
LeafCutter when its cluster was not tested successfully in that pair.

    counts       -> call_counts_long.tsv.gz (every DE gene and DS junction per pair), call_counts.tsv (per data set,
                    depth and method: pairs, totals, median per pair, unique genes and ATSEs, untestable ATSEs) and
                    sources.tsv (an md5 per group of input files)
    extensions   -> call_overlaps.tsv (gene and ATSE overlaps between the sets, DS gene ids named with the genome
                    annotation), call_counts_ext.tsv (SpliceVI on the full-depth AB data, and DE with |log2 fold
                    change| >= 1), sources_ext.tsv

The SpliceVI runs are the settings' <run>/<setting> folders inside --splicevi_de_ds_dir (evaluate/splicevi_de_ds), the
count test's top-k tables the settings' count_test_run inside --count_test_dir.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/significant_counts/significant_counts.py counts --splicevi_de_ds_dir <splicevi_de_ds> \\
        --full_depth_pairs <pairs_full> --thinned_pairs <pairs_thinned> --downsampled_mdata <downsampled .h5mu> \\
        --training_pseudobulk_dir <EasySci training nuclei pairs> --count_test_dir <count test dir> \\
        --easysci_mdata <EasySci training .h5mu> --out_dir <dir>
    python evaluate/significant_counts/significant_counts.py extensions --splicevi_de_ds_dir <splicevi_de_ds> \\
        --full_depth_pairs <pairs_full> --thinned_pairs <pairs_thinned> --full_depth_mdata <full-depth .h5mu> \\
        --training_pseudobulk_dir <EasySci training nuclei pairs> --out_dir <dir>
"""
import argparse
import hashlib
import os
import re

import numpy as np
import pandas as pd

from common.config import load_config, setting
from common.leafcutter import junction_to_intron, leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.pseudobulk.read_deseq2_results import read_deseq2

TAG = "SIGNIFICANT COUNTS"
FDR = setting("differential_testing.fdr")
DELTA_PSI = setting("differential_testing.delta_psi")
SETTINGS = setting("evaluation.significant_counts")
SUPPORT = "SpliceVI, read support >= 3"


def atse_of(intron: str) -> str:
    """The ATSE (LeafCutter cluster) of an intron name."""
    return intron.split(":")[3]


def gene_name_of(atse: str, names: dict) -> str:
    """The gene name of an ATSE from the annotation (its gene id, version stripped), or the ATSE itself if unknown."""
    return names.get(gene_id_of(atse).split(".")[0], atse)


def gene_id_of(atse: str) -> str:
    """The gene id of an ATSE (clu_<gene id>_atse_<k>)."""
    return atse.split("clu_")[1].split("_atse")[0]


class CountTable:
    """The long table (one row per data set, depth, method, kind, pair and feature, plus one marker row per pair), and
    the input files read."""

    def __init__(self):
        """An empty table."""
        self.rows, self.used = [], set()

    def add(self, dataset, depth, method, kind, pair, features, untestable=None) -> None:
        """The features of one pair (and the pair's marker row)."""
        # One row per feature
        for feature in features:
            self.rows.append(dict(dataset=dataset,
                                  depth=depth,
                                  method=method,
                                  kind=kind,
                                  pair=pair,
                                  feature=feature,
                                  untestable=(untestable.get(feature) if untestable is not None else np.nan)))

        # The marker row, so pairs with no features still count
        self.rows.append(dict(dataset=dataset, depth=depth, method=method, kind=kind, pair=pair, feature=None,
                              untestable=np.nan))

    def splicevi_ds(self, path: str, intron_of: dict, support: int = 0) -> list:
        """SpliceVI's DS junctions (as introns) of one table, optionally with read support."""
        self.used.add(path)
        return read_splicevi_ds(path, intron_of, support)

    def splicevi_de(self, path: str) -> list:
        """SpliceVI's DE genes of one table."""
        self.used.add(path)
        table = pd.read_csv(path).drop_duplicates("gene_name").reset_index(drop=True)
        return table.gene_name[np.asarray(significant_at_fdr(table.proba_de, FDR))].tolist()

    def pseudobulk(self, dataset, depth, pair, pair_dir) -> pd.DataFrame:
        """DESeq2's DE genes and LeafCutter's DS junctions of one pair folder. Returns LeafCutter's results."""
        self.used.update([f"{pair_dir}/deseq2.tsv.gz", f"{pair_dir}/leafcutter_cluster_significance.txt",
                          f"{pair_dir}/leafcutter_effect_sizes.txt"])

        deseq2 = read_deseq2(pair_dir)
        self.add(dataset, depth, "DESeq2", "DE", pair, deseq2.index[deseq2.padj < FDR])
        leafcutter = read_leafcutter_results(pair_dir)
        self.add(dataset, depth, "LeafCutter", "DS", pair, sorted(leafcutter_significant(leafcutter, FDR, DELTA_PSI)))
        return leafcutter


def read_splicevi_ds(path: str, intron_of: dict, support: int = 0):
    """The DS table's junctions as introns (unique, mapped ones), and those significant at FDR (with read support)."""
    table = pd.read_csv(path)
    table["intron"] = table.junction_id.astype(str).map(intron_of)
    table = table.dropna(subset=["intron"]).drop_duplicates("intron").reset_index(drop=True)

    # Significant at the FDR, and optionally with read support
    significant = np.asarray(significant_at_fdr(table.proba_ds, FDR)).copy()
    if support:
        significant &= (np.minimum(table.n_obs_group1, table.n_obs_group2) >= support).values
    return table.intron[significant].tolist()


def write_sources(path: str, used) -> None:
    """One md5 per group of input files (the same file in every pair folder is one group)."""
    # Group the files: a path with a pair folder stands for the same file in every pair
    groups = {}
    for name in sorted(file for file in used if os.path.exists(file)):
        key = name.replace(name.split("/")[-2], "<pair>") if "__vs__" in name else name
        groups.setdefault(key, []).append(name)

    # One md5 over each group's files concatenated
    with open(path, "w") as handle:
        handle.write("source\tn_files\tconcat_md5\n")
        for key, names in sorted(groups.items()):
            digest = hashlib.md5(b"".join(open(name, "rb").read() for name in names)).hexdigest()
            handle.write(f"{key}\t{len(names)}\t{digest}\n")


# ----------------------------------------------------------------------------------------------------------------------
# counts
# ----------------------------------------------------------------------------------------------------------------------
def count_tables(arguments, settings) -> CountTable:
    """Every method's DE genes and DS junctions per pair, for both data sets. Reads --splicevi_de_ds_dir,
    --full_depth_pairs, --thinned_pairs, --downsampled_mdata, --training_pseudobulk_dir, --count_test_dir and
    --easysci_mdata."""
    table = CountTable()
    de_ds_dir = arguments.splicevi_de_ds_dir

    # The downsampled AB data
    intron_of = junction_to_intron(arguments.downsampled_mdata)
    pairs = [pair for pair in sorted(os.listdir(arguments.full_depth_pairs)) if "__vs__" in pair]
    de_run = os.path.join(de_ds_dir, settings["downsampled_de_run"])

    assert pairs == sorted(pair for pair in os.listdir(de_run) if "__vs__" in pair), "DE run covers different pairs"

    for pair in pairs:
        # DESeq2 and LeafCutter at both depths
        for depth, folder in (("full depth", arguments.full_depth_pairs), ("downsampled", arguments.thinned_pairs)):
            table.pseudobulk("Allen", depth, pair, f"{folder}/{pair}")

        # SpliceVI on the downsampled data: DE, DS, and DS with read support
        run = f"{de_ds_dir}/{settings['downsampled_run']}/{pair}"
        table.add("Allen", "downsampled", "SpliceVI", "DE", pair, table.splicevi_de(f"{de_run}/{pair}/DE.csv.gz"))
        table.add("Allen", "downsampled", "SpliceVI", "DS", pair, table.splicevi_ds(f"{run}/DS.csv.gz", intron_of))
        table.add("Allen", "downsampled", SUPPORT, "DS", pair,
                  table.splicevi_ds(f"{run}/DS.csv.gz", intron_of, settings["min_support"]))

    # EasySci, the training nuclei
    intron_of = junction_to_intron(arguments.easysci_mdata)
    pairs = sorted(pair for pair in os.listdir(f"{de_ds_dir}/{settings['easysci_run']}") if "__vs__" in pair)
    de_run = f"{de_ds_dir}/{settings['easysci_de_run']}"

    de_pairs = sorted(pair for pair in os.listdir(de_run) if "__vs__" in pair)
    assert pairs == de_pairs, "DE and DS runs cover different pairs"

    for pair in pairs:
        # DESeq2 and LeafCutter on the training nuclei, and the introns LeafCutter tested
        leafcutter = table.pseudobulk("EasySci", "training nuclei", pair,
                                      f"{arguments.training_pseudobulk_dir}/{pair}")
        tested = set(leafcutter.index)

        # SpliceVI: DE, and read-supported DS junctions with whether LeafCutter could test each
        run = f"{de_ds_dir}/{settings['easysci_run']}/{pair}"
        table.add("EasySci", "training nuclei", "SpliceVI", "DE", pair, table.splicevi_de(f"{de_run}/{pair}/DE.csv.gz"))
        found = table.splicevi_ds(f"{run}/DS.csv.gz", intron_of, settings["min_support"])
        table.add("EasySci", "training nuclei", SUPPORT, "DS", pair, found, {i: i not in tested for i in found})

        # The count test's top junctions, when the pair has them
        count_test = f"{arguments.count_test_dir}/{settings['count_test_run']}/{pair}/DS.csv.gz"
        if os.path.exists(count_test):
            found = table.splicevi_ds(count_test, intron_of, settings["min_support"])
            table.add("EasySci", "training nuclei", "count test (k = SpliceVI's calls), read support >= 3", "DS",
                      pair, found, {i: i not in tested for i in found})
    return table


def summary(long: pd.DataFrame) -> pd.DataFrame:
    """Per data set, depth, method and kind: pairs, totals, the median per pair, unique genes and ATSEs, and for
    EasySci the ATSEs untestable by LeafCutter in every pair and in some pair."""
    rows = []
    for (dataset, depth, method, kind), group in long.groupby(["dataset", "depth", "method", "kind"], sort=False):
        # Totals and the median per pair (marker rows keep pairs with none)
        features = group.dropna(subset=["feature"])
        per_pair = group.groupby("pair").feature.count()
        row = dict(dataset=dataset,
                   depth=depth,
                   method=method,
                   kind=kind,
                   pairs=len(per_pair),
                   calls=len(features),
                   median_calls_per_pair=float(per_pair.median()))

        # Unique genes, or unique ATSEs and their genes, and for EasySci the ATSEs LeafCutter could not test
        if kind == "DE":
            row["unique_genes"] = features.feature.nunique()
        else:
            atses = features.assign(atse=features.feature.map(atse_of))
            row["unique_atses"] = atses.atse.nunique()
            row["unique_genes"] = atses.atse.map(gene_id_of).nunique()
            if atses.untestable.notna().any():
                untestable = atses.groupby("atse").untestable.agg(["all", "any"])
                row["atses_untestable_every_pair"] = int(untestable["all"].sum())
                row["atses_untestable_some_pair"] = int(untestable["any"].sum())
                row["calls_untestable"] = int(atses.untestable.astype(bool).sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# extensions
# ----------------------------------------------------------------------------------------------------------------------
def gene_names(gtf: str) -> dict:
    """Gene id (version stripped) -> gene name, from the genome annotation."""
    names = {}
    with open(gtf) as handle:
        for line in handle:
            if "\tgene\t" in line:
                names[re.search(r'gene_id "([^".]+)', line).group(1)] = re.search(r'gene_name "([^"]+)"', line).group(1)
    return names


def overlaps(long: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Gene and ATSE overlaps between the sets, unions over pairs (DS genes named with the annotation)."""
    def genes(dataset, depth, method, kind) -> set:
        """The DE genes, or the genes of the DS junctions, of one set."""
        features = long[(long.dataset == dataset)
                        & (long.depth == depth)
                        & (long.method == method)
                        & (long.kind == kind)].feature
        return set(features) if kind == "DE" else set(features.map(atse_of).map(lambda atse: gene_name_of(atse, names)))

    def atses(dataset, depth, method) -> set:
        """The ATSEs of one set of DS junctions."""
        return set(long[(long.dataset == dataset)
                        & (long.depth == depth)
                        & (long.method == method)
                        & (long.kind == "DS")].feature.map(atse_of))

    rows = []

    def overlap(item, first, second, first_label, second_label, kind="genes"):
        """One overlap row."""
        rows.append(dict(item=item,
                         unit=kind,
                         a=first_label,
                         b=second_label,
                         n_a=len(first),
                         n_b=len(second),
                         n_both=len(first & second),
                         share_of_a=len(first & second) / max(len(first), 1)))

    # Within each data set and depth: DE against DS, and the methods against each other
    for dataset, depth in (("Allen", "full depth"), ("Allen", "downsampled"), ("EasySci", "training nuclei")):
        overlap(f"{dataset} {depth}: DESeq2 DE x LeafCutter DS", genes(dataset, depth, "DESeq2", "DE"),
                genes(dataset, depth, "LeafCutter", "DS"), "DESeq2", "LeafCutter")
        if depth != "full depth":
            overlap(f"{dataset} {depth}: SpliceVI DE x SpliceVI DS (support >= 3)",
                    genes(dataset, depth, "SpliceVI", "DE"), genes(dataset, depth, SUPPORT, "DS"), "SpliceVI DE",
                    "SpliceVI DS")
            overlap(f"{dataset} {depth}: SpliceVI DS (support >= 3) x LeafCutter DS",
                    genes(dataset, depth, SUPPORT, "DS"), genes(dataset, depth, "LeafCutter", "DS"), "SpliceVI DS",
                    "LeafCutter")
            overlap(f"{dataset} {depth}: SpliceVI DE x DESeq2 DE", genes(dataset, depth, "SpliceVI", "DE"),
                    genes(dataset, depth, "DESeq2", "DE"), "SpliceVI DE", "DESeq2")

    # The downsampled methods against full-depth LeafCutter
    label = "Allen: downsampled SpliceVI DS (support >= 3) x full-depth LeafCutter"
    overlap(label, atses("Allen", "downsampled", SUPPORT), atses("Allen", "full depth", "LeafCutter"),
            "SpliceVI DS down", "LeafCutter full", "ATSEs")
    overlap(label, genes("Allen", "downsampled", SUPPORT, "DS"), genes("Allen", "full depth", "LeafCutter", "DS"),
            "SpliceVI DS down", "LeafCutter full")
    overlap("Allen: downsampled LeafCutter x full-depth LeafCutter", atses("Allen", "downsampled", "LeafCutter"),
            atses("Allen", "full depth", "LeafCutter"), "LeafCutter down", "LeafCutter full", "ATSEs")
    return pd.DataFrame(rows)


def summary_row(dataset, depth, method, kind, per_pair: dict, features, names: dict, de_run: str = "") -> dict:
    """One row of call_counts_ext.tsv from the per-pair counts and the union of the features."""
    return dict(dataset=dataset,
                depth=depth,
                method=method,
                kind=kind,
                de_run=de_run,
                pairs=len(per_pair),
                calls=int(sum(per_pair.values())),
                median_calls_per_pair=float(np.median(list(per_pair.values()))),
                unique_genes=len({gene_name_of(atse_of(f), names) if kind == "DS" else f for f in features}),
                unique_atses=len({atse_of(f) for f in features}) if kind == "DS" else np.nan)


def full_depth_splicevi(arguments, pairs, names: dict, used: set, settings) -> list:
    """SpliceVI trained and run on the full-depth AB data: DE (all, and |LFC| >= the minimum) and DS (all, and read
    supported). Reads --splicevi_de_ds_dir and --full_depth_mdata."""
    minimum = settings["min_abs_log2_fold_change"]
    intron_of = junction_to_intron(arguments.full_depth_mdata)
    sets = {key: ({}, set()) for key in ("de", "ds", "ds_support", "de_large")}   # (per-pair counts, union)
    for pair in pairs:
        run = f"{arguments.splicevi_de_ds_dir}/{settings['full_depth_run']}/{pair}"
        de_path = f"{arguments.splicevi_de_ds_dir}/{settings['full_depth_de_run']}/{pair}/DE.csv.gz"
        used.update([de_path, f"{run}/DS.csv.gz"])

        # DE genes, all and with a large fold change
        de = pd.read_csv(de_path).drop_duplicates("gene_name").reset_index(drop=True)
        significant = np.asarray(significant_at_fdr(de.proba_de, FDR))
        for key, chosen in (("de", significant), ("de_large", significant & (de.lfc_mean.abs() >= minimum).values)):
            sets[key][0][pair] = int(chosen.sum())
            sets[key][1].update(de.gene_name[chosen])

        # DS junctions (as introns), all and read supported
        ds = pd.read_csv(f"{run}/DS.csv.gz")
        ds["intron"] = ds.junction_id.astype(str).map(intron_of)
        ds = ds.dropna(subset=["intron"]).drop_duplicates("intron").reset_index(drop=True)
        significant = np.asarray(significant_at_fdr(ds.proba_ds, FDR)).copy()
        supported = significant & (np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= settings["min_support"]).values
        for key, chosen in (("ds", significant), ("ds_support", supported)):
            sets[key][0][pair] = int(chosen.sum())
            sets[key][1].update(ds.intron[chosen])

    de_run = settings["full_depth_de_run"]
    return [summary_row("Allen", "full depth", "SpliceVI", "DE", *sets["de"], names, de_run),
            summary_row("Allen", "full depth", "SpliceVI, |LFC| >= 1", "DE", *sets["de_large"], names, de_run),
            summary_row("Allen", "full depth", "SpliceVI", "DS", *sets["ds"], names),
            summary_row("Allen", "full depth", SUPPORT, "DS", *sets["ds_support"], names)]


def large_fold_changes(arguments, pairs, names: dict, used: set, settings) -> list:
    """DE genes with |log2 fold change| >= the minimum: DESeq2's log2FoldChange and SpliceVI's lfc_mean, per data set
    and depth. Reads --splicevi_de_ds_dir, --full_depth_pairs, --thinned_pairs and --training_pseudobulk_dir."""
    minimum = settings["min_abs_log2_fold_change"]
    de_ds_dir = arguments.splicevi_de_ds_dir
    rows = []
    for dataset, depth, pairs_dir, de_run in (
            ("Allen", "full depth", arguments.full_depth_pairs, None),
            ("Allen", "downsampled", arguments.thinned_pairs, settings["downsampled_de_run"]),
            ("EasySci", "training nuclei", arguments.training_pseudobulk_dir, settings["easysci_de_run"])):
        run_dir = f"{de_ds_dir}/{de_run}" if de_run else None
        easysci_dir = f"{de_ds_dir}/{settings['easysci_run']}"
        easysci_pairs = sorted(pair for pair in os.listdir(easysci_dir) if "__vs__" in pair)
        pair_list = pairs if dataset == "Allen" else easysci_pairs
        deseq2_sets, splicevi_sets = ({}, set()), ({}, set())   # (per-pair counts, union)
        for pair in pair_list:
            # DESeq2: significant with a large fold change
            deseq2 = read_deseq2(f"{pairs_dir}/{pair}")
            chosen = (deseq2.padj < FDR) & (deseq2.log2FoldChange.abs() >= minimum)
            deseq2_sets[0][pair] = int(chosen.sum())
            deseq2_sets[1].update(deseq2.index[chosen])

            # SpliceVI (no run at full depth here): significant with a large fold change
            if run_dir:
                used.add(f"{run_dir}/{pair}/DE.csv.gz")
                de = pd.read_csv(f"{run_dir}/{pair}/DE.csv.gz").drop_duplicates("gene_name").reset_index(drop=True)
                chosen = np.asarray(significant_at_fdr(de.proba_de, FDR)) & (de.lfc_mean.abs() >= minimum).values
                splicevi_sets[0][pair] = int(chosen.sum())
                splicevi_sets[1].update(de.gene_name[chosen])

        rows.append(summary_row(dataset, depth, "DESeq2, |log2FC| >= 1", "DE", *deseq2_sets, names))
        if run_dir:
            rows.append(summary_row(dataset, depth, "SpliceVI, |LFC| >= 1", "DE", *splicevi_sets, names, de_run))
    return rows


def extended_counts(arguments, names: dict, settings) -> tuple:
    """call_counts_ext.tsv (SpliceVI on the full-depth AB data, then the large fold changes), and the files read.
    Reads the options of full_depth_splicevi and large_fold_changes."""
    pairs = [pair for pair in sorted(os.listdir(arguments.full_depth_pairs)) if "__vs__" in pair]
    used = set()
    rows = (full_depth_splicevi(arguments, pairs, names, used, settings)
            + large_fold_changes(arguments, pairs, names, used, settings))
    return pd.DataFrame(rows), used


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["counts", "extensions"])
    parser.add_argument("--splicevi_de_ds_dir", required=True,
                        help="the SpliceVI DE / DS runs (evaluate/splicevi_de_ds), holding the runs of the settings")
    parser.add_argument("--full_depth_pairs", required=True, help="the downsampled AB pair folders at full depth")
    parser.add_argument("--thinned_pairs", required=True, help="the downsampled AB pair folders at downsampled depth")
    parser.add_argument("--training_pseudobulk_dir", required=True,
                        help="the pair folders of the EasySci training nuclei")
    parser.add_argument("--downsampled_mdata", help="counts: the downsampled AB data (junction table)")
    parser.add_argument("--count_test_dir", help="counts: the count test's folder, holding count_test_run")
    parser.add_argument("--easysci_mdata", help="counts: the EasySci training metacells (junction table)")
    parser.add_argument("--full_depth_mdata", help="extensions: the full-depth AB metacells (junction table)")
    parser.add_argument("--gtf", default=os.path.join(load_config()["paths"]["data"]["genome_annotation"], "genes",
                                                      "genes.gtf"), help="extensions: the genome annotation")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"counts": ["downsampled_mdata", "count_test_dir", "easysci_mdata"], "extensions": ["full_depth_mdata"]}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)
    write_run_record(out, vars(arguments), file_name=f"run_info_significant_counts_{arguments.step}.json",
                     settings=SETTINGS)

    # counts: the long table, the summary and the sources
    if arguments.step == "counts":
        table = count_tables(arguments, SETTINGS)
        long = pd.DataFrame(table.rows)
        long.to_csv(f"{out}/call_counts_long.tsv.gz", sep="\t", index=False)
        summary(long).to_csv(f"{out}/call_counts.tsv", sep="\t", index=False)
        write_sources(f"{out}/sources.tsv", table.used)
        log(TAG, f"{long.feature.notna().sum():,} DE genes and DS junctions over the pairs")
        return

    # extensions: overlaps and the extra counts, from the long table counts wrote
    long = pd.read_csv(f"{out}/call_counts_long.tsv.gz", sep="\t").dropna(subset=["feature"])
    names = gene_names(arguments.gtf)
    overlaps(long, names).to_csv(f"{out}/call_overlaps.tsv", sep="\t", index=False)
    counts, used = extended_counts(arguments, names, SETTINGS)
    counts.to_csv(f"{out}/call_counts_ext.tsv", sep="\t", index=False)
    write_sources(f"{out}/sources_ext.tsv", used)
    log(TAG, "extensions written")


if __name__ == "__main__":
    main()

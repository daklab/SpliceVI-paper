"""LeafCutter intron names, count files and results, for comparing SpliceVI's DS junctions with LeafCutter's.

A LeafCutter intron is named "chrom:start:end:clu_<ATSE>_<strand>", so its cluster is SpliceVI's ATSE. A count file is
space separated and gzipped, with the sample names on the first line and one intron per further line.
"""
import gzip
import os
import re

import pandas as pd

from common.arrays import read_h5mu_element

UNSAFE_CHARACTERS = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_name(name: str) -> str:
    """name with every run of characters other than letters, digits, "_", "." and "-" replaced by "_" (for LeafCutter
    cluster names and for folder names)."""
    return UNSAFE_CHARACTERS.sub("_", name)


def leafcutter_intron_name(junction_id: str, atse_id: str) -> str:
    """LeafCutter's intron name of a junction "chrom_start_end_strand" in the ATSE atse_id."""
    chrom, start, end, strand = junction_id.rsplit("_", 3)
    return f"{chrom}:{start}:{end}:clu_{safe_name(atse_id)}_{strand}"


def leafcutter_intron_names(splicing_var) -> list:
    """LeafCutter's intron name of every junction of a splicing var table (columns junction_id and event_id)."""
    return [leafcutter_intron_name(junction, atse) for junction, atse in
            zip(splicing_var["junction_id"].astype(str), splicing_var["event_id"].astype(str))]


def junction_to_intron(mdata_path: str) -> dict:
    """{junction_id: LeafCutter intron name} from the splicing var of a MuData file (read without loading the data)."""
    splicing_var = read_h5mu_element(mdata_path, "mod/splicing/var")[["junction_id", "event_id"]].astype(str)
    return dict(zip(splicing_var.junction_id, leafcutter_intron_names(splicing_var)))


def read_leafcutter_counts(path: str) -> pd.DataFrame:
    """A LeafCutter count file as introns x samples."""
    with gzip.open(path, "rt") as handle:
        header = handle.readline().split()
    table = pd.read_csv(path, sep=" ", skiprows=1, header=None, index_col=0)
    table.columns = header
    return table


def write_leafcutter_counts(path: str, sample_names, intron_names, counts) -> None:
    """Write a LeafCutter count file: the sample names on the first line (one field fewer than the other lines, so R's
    read.table takes the first column as row names), then each intron's name and its counts."""
    with gzip.open(path, "wt") as handle:
        handle.write(" ".join(sample_names) + "\n")
        for name, row in zip(intron_names, counts):
            handle.write(name + " " + " ".join(map(str, row)) + "\n")


def read_leafcutter_results(pair_dir: str) -> pd.DataFrame:
    """The introns of the clusters LeafCutter tested successfully in a pair folder, indexed by intron, with deltapsi
    and the cluster's p.adjust. Empty when LeafCutter tested none (it then writes no effect sizes)."""
    effects_path = os.path.join(pair_dir, "leafcutter_effect_sizes.txt")
    significance_path = os.path.join(pair_dir, "leafcutter_cluster_significance.txt")
    if not (os.path.exists(effects_path) and os.path.exists(significance_path)):
        return pd.DataFrame(columns=["deltapsi", "p.adjust"], dtype=float)

    clusters = pd.read_csv(significance_path, sep="\t")
    effects = pd.read_csv(effects_path, sep="\t")
    effects["cluster"] = effects.intron.str.split(":").str[0] + ":" + effects.intron.str.split(":").str[3]
    effects = effects.merge(clusters[["cluster", "status", "p.adjust"]], on="cluster")
    return effects[effects.status == "Success"].set_index("intron")


def leafcutter_significant(results: pd.DataFrame, fdr: float, delta_psi: float) -> set:
    """The introns LeafCutter finds: cluster p.adjust < fdr and |intron dPSI| >= delta_psi."""
    return set(results.index[(results["p.adjust"] < fdr) & (results.deltapsi.abs() >= delta_psi)])

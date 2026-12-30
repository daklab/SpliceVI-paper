#!/usr/bin/env python3
"""Writes the tables behind Figure 4 and its supplementary panels from the EasySci pseudobulk and checks (no model is
run here).

Outputs in --out_dir:
    cell_type_groups.tsv          per cell type: training metacells, size (small = fewer than --small_metacells),
                                  whether the AB atlas has the type (cell-type mapping table), neuron or not
    pair_groups.tsv               per pair: group by size and presence in the AB atlas, and whether both are neurons
    cell_type_counts.tsv          per cell type: metacells, nuclei and animals in the training and the unseen nuclei
    sparsity.tsv                  per cell type and animal (training pseudobulk): counts per gene and reads per ATSE
    leafcutter_by_pair.tsv        per pair: ATSEs LeafCutter could test (status Success) and found (p.adjust < 0.05)
    example_candidates.tsv        example candidates from the per-junction table of the validation
                                  (validate_ds_junctions.py --junction_table): neuron-neuron pairs, junctions LeafCutter
                                  could not test, read support >= --min_support metacells in both cell types, entering
                                  validation with the same sign, |dPSI| >= --min_dpsi in both, ranked by agreement
                                  across animals, then by the unseen nuclei's |raw dPSI|
    example_trace.tsv             for each example: per animal and cell type, junction and ATSE reads and PSI in
                                  the training and the unseen nuclei, and SpliceVI's PSI of the two cell types
    leafcutter_vs_splicevi[_<label>].tsv   every intron LeafCutter tested in each pair: SpliceVI's dPSI and whether it
                                  is a DS junction at FDR 0.05, LeafCutter's dPSI and whether LeafCutter finds it, and
                                  the pooled raw dPSI and ATSE reads of the training and the unseen nuclei

Usage:
    python evaluate/easysci/figure4_tables.py --training_pairs <dir> --training_pseudobulk <dir> --unseen_pairs <dir> \
        --training_mdata <training nuclei .h5mu> --unseen_mdata <unseen nuclei .h5mu> \
        --junction_table <ds_calls_fdr0.05.tsv.gz> \
        --example_ds_dir <run> --leafcutter_comparison =<run> dmsample=<run> --out_dir <dir>
    (the cell types are in config/settings.yaml, evaluation.splicevi_de_ds.cell_types.easysci, the size cutoff, the
    candidate rules and the examples in evaluation.easysci_figure4, and the cell-type mapping table in
    config/paths.yaml)
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.celltypes import easysci_cell_types, size_and_allen_pair_group
from common.config import load_config, setting
from common.leafcutter import junction_to_intron, read_leafcutter_counts, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.pseudobulk.raw_effects import pooled_psi_differences

TAG = "FIGURE 4 TABLES"
DEFAULTS = setting("evaluation.easysci_figure4")
CELL_TYPES = setting("evaluation.splicevi_de_ds.cell_types.easysci")
FDR = setting("differential_testing.fdr")
DELTA_PSI = setting("differential_testing.delta_psi")
METACELLS_COLUMN = "units"   # training metacells per cell type in cell_type_groups.tsv (the original column name)


# ----------------------------------------------------------------------------------------------------------------------
# Cell types and pairs
# ----------------------------------------------------------------------------------------------------------------------

def read_obs(mdata_path: str) -> pd.DataFrame:
    """The cell table of a MuData file, with each metacell's EasySci cell type (column cell_type)."""
    obs = read_h5mu_element(mdata_path, "obs")
    if (obs["Main_cluster_name"].astype(str).str.strip() == "").any():
        raise ValueError(f"{mdata_path}: metacells without a Main_cluster_name annotation")
    return obs.assign(cell_type=easysci_cell_types(obs["Main_cluster_name"]))


def cell_type_groups(training_obs, mapping_path: str, small_metacells: int) -> pd.DataFrame:
    """Per cell type: training metacells, size, whether the AB atlas has the type, and whether it is a neuron."""
    # The EasySci cell types that have an AB counterpart (the mapping's numbered subtypes merged)
    mapping = pd.read_csv(mapping_path)
    in_allen = set(mapping[mapping.status.str.startswith("matched")].easysci_type.str.replace(r"_\d+$", "", regex=True))

    # One row per cell type: training metacells, small or large, in AB or not, neuron or not
    metacells = training_obs.cell_type.value_counts()
    table = pd.DataFrame({"cell_type": CELL_TYPES})
    table[METACELLS_COLUMN] = table.cell_type.map(metacells).fillna(0).astype(int)
    table["size"] = np.where(table[METACELLS_COLUMN] < small_metacells, "small", "large")
    table["in_allen"] = table.cell_type.isin(in_allen)
    table["neuron"] = table.cell_type.str.contains("neurons")
    return table


def cell_type_counts(observations: dict) -> pd.DataFrame:
    """Per cell type: metacells, nuclei and animals of each named cell table ({"training": obs, "validation": obs})."""
    columns = []
    for label, obs in observations.items():
        by_type = obs.groupby("cell_type")
        columns.append(pd.DataFrame({f"{METACELLS_COLUMN}_{label}": by_type.size(),
                                     f"nuclei_{label}": by_type["n_cells"].sum(),
                                     f"mice_{label}": by_type["animal"].nunique()}))
    return pd.concat(columns, axis=1).reindex(CELL_TYPES).rename_axis("cell_type").reset_index()


def pair_groups(pairs, groups: pd.DataFrame) -> pd.DataFrame:
    """Per pair: the two cell types, the group by size and presence in the AB atlas, and neuron-neuron or not."""
    small = set(groups.cell_type[groups["size"] == "small"])
    in_allen = set(groups.cell_type[groups.in_allen])
    neurons = set(groups.cell_type[groups.neuron])

    table = pd.DataFrame([dict(pair=pair, A=pair.split("__vs__")[0], B=pair.split("__vs__")[1]) for pair in pairs])
    table["group"] = [size_and_allen_pair_group(a, b, small, in_allen) for a, b in zip(table.A, table.B)]
    table["neuron_neuron"] = table.A.isin(neurons) & table.B.isin(neurons)
    return table


# ----------------------------------------------------------------------------------------------------------------------
# Sparsity and LeafCutter coverage
# ----------------------------------------------------------------------------------------------------------------------

def sparsity(training_pseudobulk: str) -> pd.DataFrame:
    """Per cell type and animal of the training pseudobulk: counts per gene and reads per ATSE."""
    rows = []
    for cell_type in CELL_TYPES:
        # The cell type's gene counts and junction reads per sample
        folder = os.path.join(training_pseudobulk, cell_type)
        genes = pd.read_csv(os.path.join(folder, "gene_counts.tsv.gz"), sep="\t", index_col=0)
        genes = genes.drop(columns="gene_name", errors="ignore")
        junctions = read_leafcutter_counts(os.path.join(folder, "leafcutter_counts.txt.gz"))
        n_atses = junctions.index.str.split(":").str[3].nunique()

        # Counts per gene and reads per ATSE of each sample (cell type and animal)
        for sample in genes.columns:
            reads_per_atse = junctions[sample].sum() / n_atses if sample in junctions.columns else np.nan
            rows.append(dict(cell_type=cell_type,
                             sample=sample,
                             mouse=sample.split("|")[-1],
                             reads_per_gene=genes[sample].sum() / len(genes),
                             reads_per_event=reads_per_atse))
    return pd.DataFrame(rows)


def leafcutter_by_pair(pairs, training_pairs: str, groups: pd.DataFrame) -> pd.DataFrame:
    """Per pair: ATSEs (LeafCutter clusters) LeafCutter could test and found at FDR 0.05 on the training nuclei."""
    rows = []
    for pair in pairs:
        path = os.path.join(training_pairs, pair, "leafcutter_cluster_significance.txt")
        clusters = pd.read_csv(path, sep="\t") if os.path.exists(path) else pd.DataFrame(columns=["status", "p.adjust"])
        tested = clusters.status == "Success"
        rows.append(dict(pair=pair,
                         events_tested=int(tested.sum()),
                         events_called=int((tested & (clusters["p.adjust"] < FDR)).sum())))
    return pd.DataFrame(rows).merge(groups[["pair", "group"]], on="pair")


# ----------------------------------------------------------------------------------------------------------------------
# Examples
# ----------------------------------------------------------------------------------------------------------------------

def example_candidates(junction_table: str, groups: pd.DataFrame, arguments) -> pd.DataFrame:
    """The example candidates of the module docstring, best first."""
    junctions = pd.read_csv(junction_table, sep="\t").merge(groups[["pair", "neuron_neuron"]], on="pair")
    support = np.minimum(junctions.n_obs_group1, junctions.n_obs_group2)

    # Neuron-neuron pairs, untestable by LeafCutter, entering validation with SpliceVI's sign, large effects
    keep = (junctions.neuron_neuron
            & ~junctions.lc_tested.astype(bool)
            & junctions.checkable.astype(bool)
            & (support >= arguments.min_support)
            & (np.sign(junctions.dpsi) == np.sign(junctions.raw_dpsi))
            & (junctions.dpsi.abs() >= arguments.min_dpsi)
            & (junctions.raw_dpsi.abs() >= arguments.min_dpsi))
    candidates = junctions[keep].assign(support=support[keep])

    # Best first: agreement across animals, then the unseen nuclei's |dPSI|
    ranked = candidates.sort_values(["mouse_agree", "raw_dpsi"], ascending=False,
                                    key=lambda column: column.abs() if column.name == "raw_dpsi" else column)
    n_pass = int(keep.sum())
    log(TAG, f"example candidates: {n_pass} junctions pass, the top {min(arguments.n_candidates, n_pass)} are written")
    return ranked.head(arguments.n_candidates)


def example_trace(examples, intron_of: dict, pair_folders: dict, example_ds_dir: str) -> pd.DataFrame:
    """For each example (<pair>=<junction>[,<junction>]): per animal and cell type, the junction and ATSE reads
    and PSI in each set of nuclei ({"training nuclei": pairs dir, "unseen nuclei": pairs dir}), and SpliceVI's PSI."""
    rows = []
    for example in examples:
        pair, junctions = example.split("=")
        type_a = pair.split("__vs__")[0]
        ds = pd.read_csv(os.path.join(example_ds_dir, pair, "DS.csv.gz")).set_index("junction_id")

        for source, pairs_dir in pair_folders.items():
            # The pair's counts and each intron's ATSE (LeafCutter cluster) total per sample
            counts = read_leafcutter_counts(os.path.join(pairs_dir, pair, "leafcutter_counts.txt.gz"))
            atse_reads = counts.groupby(counts.index.str.split(":").str[3].values).transform("sum")

            # One row per example junction and sample (cell type and animal)
            for junction in junctions.split(","):
                intron = intron_of[junction]
                for column in counts.columns:
                    cell_type, mouse = column.split("|", 1)
                    reads, total = counts.loc[intron, column], atse_reads.loc[intron, column]
                    rows.append(dict(pair=pair,
                                     junction_id=junction,
                                     gene_name=ds.loc[junction, "gene_name"],
                                     source=source,
                                     cell_type=cell_type,
                                     mouse=mouse,
                                     reads=reads,
                                     event_reads=total,
                                     psi=reads / total if total > 0 else np.nan,
                                     splicevi_psi=ds.loc[junction, "est_prob1" if cell_type == type_a
                                                         else "est_prob2"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# SpliceVI against LeafCutter
# ----------------------------------------------------------------------------------------------------------------------

def leafcutter_vs_splicevi(pairs, compare_dir: str, intron_of: dict, pair_folders: dict) -> pd.DataFrame:
    """Every intron LeafCutter tested on the training nuclei, with SpliceVI's and LeafCutter's results and the pooled
    raw effects of each set of nuclei ({"training": pairs dir, "unseen": pairs dir})."""
    tables = []
    for pair in pairs:
        training_dir = pair_folders["training"]
        needed = [os.path.join(training_dir, pair, f) for f in ("leafcutter_cluster_significance.txt",
                                                                 "leafcutter_effect_sizes.txt")]
        ds_path = os.path.join(compare_dir, pair, "DS.csv.gz")
        if not all(os.path.exists(path) for path in needed + [ds_path]):
            continue

        # SpliceVI's table with its DS junctions, and LeafCutter's tested introns
        ds = pd.read_csv(ds_path)
        ds["intron"] = [intron_of[junction] for junction in ds.junction_id.astype(str)]
        ds["splicevi_call"] = significant_at_fdr(ds.proba_ds, FDR)
        leafcutter = read_leafcutter_results(os.path.join(training_dir, pair)).reset_index()
        merged = ds.merge(leafcutter[["intron", "deltapsi", "p.adjust"]], on="intron")

        # Pooled raw effects of the training and the unseen nuclei
        type_a, type_b = pair.split("__vs__")
        raw = {}
        for label, pairs_dir in pair_folders.items():
            counts = read_leafcutter_counts(os.path.join(pairs_dir, pair, "leafcutter_counts.txt.gz"))
            raw[label] = pooled_psi_differences(counts, type_a, type_b)[0].reindex(merged.intron.values)

        # LeafCutter's DS introns, and one row per tested intron
        leafcutter_call = (merged["p.adjust"] < FDR) & (merged.deltapsi.abs() >= DELTA_PSI)
        tables.append(pd.DataFrame(dict(
            pair=pair,
            junction_id=merged.junction_id.values,
            gene_name=merged.gene_name.values,
            splicevi_dpsi=(merged.est_prob1 - merged.est_prob2).values,
            splicevi_call=merged.splicevi_call.values,
            leafcutter_dpsi=merged.deltapsi.values,
            leafcutter_call=leafcutter_call.values,
            raw_dpsi_training=raw["training"].raw_dpsi.values,
            reads_A_training=raw["training"].nA.values,
            reads_B_training=raw["training"].nB.values,
            raw_dpsi_unseen=raw["unseen"].raw_dpsi.values,
            reads_A_unseen=raw["unseen"].nA.values,
            reads_B_unseen=raw["unseen"].nB.values)))
    return pd.concat(tables)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments. Defaults are in config/settings.yaml (evaluation.easysci_figure4)."""
    candidates = DEFAULTS["candidates"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Inputs and output
    parser.add_argument("--training_pairs", required=True, help="pair folders of the training nuclei's pseudobulk")
    parser.add_argument("--training_pseudobulk", required=True, help="per-cell-type pseudobulk of the training nuclei")
    parser.add_argument("--unseen_pairs", required=True, help="pair folders of the unseen nuclei's pseudobulk")
    parser.add_argument("--training_mdata", required=True, help="the EasySci training-nuclei MuData (.h5mu)")
    parser.add_argument("--unseen_mdata", required=True, help="the EasySci unseen-nuclei MuData (.h5mu)")
    parser.add_argument("--junction_table", required=True, help="per-junction table of the validation (.tsv.gz)")
    parser.add_argument("--example_ds_dir", required=True, help="SpliceVI DS run whose PSI the examples show")
    parser.add_argument("--leafcutter_comparison", nargs="+", required=True,
                        help="LABEL=DIR: SpliceVI DS runs compared with LeafCutter (empty LABEL = no file suffix)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cell_type_mapping",
                        default=load_config()["paths"]["data"]["easysci_allen_cell_type_mapping"])

    # Thresholds and examples (settings)
    parser.add_argument("--small_metacells", type=int, default=DEFAULTS["small_metacells"])
    parser.add_argument("--min_support", type=int, default=candidates["min_support"])
    parser.add_argument("--min_dpsi", type=float, default=candidates["min_dpsi"])
    parser.add_argument("--n_candidates", type=int, default=candidates["n"])
    parser.add_argument("--examples", nargs="*", default=DEFAULTS["examples"], help="<pair>=<junction>[,<junction>]")
    return parser.parse_args()


def main():
    """Write every table."""
    arguments = parse_arguments()
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)
    write_run_record(out, vars(arguments))

    # Cell types, their counts and the pair groups
    training_obs, unseen_obs = read_obs(arguments.training_mdata), read_obs(arguments.unseen_mdata)
    groups = cell_type_groups(training_obs, arguments.cell_type_mapping, arguments.small_metacells)
    groups.to_csv(os.path.join(out, "cell_type_groups.tsv"), sep="\t", index=False)
    log(TAG, "cell types:\n" + groups.to_string(index=False))

    cell_type_counts({"training": training_obs, "validation": unseen_obs}).to_csv(
        os.path.join(out, "cell_type_counts.tsv"), sep="\t", index=False)

    pairs = [pair for pair in sorted(os.listdir(arguments.training_pairs)) if "__vs__" in pair]
    pairs_table = pair_groups(pairs, groups)
    pairs_table.to_csv(os.path.join(out, "pair_groups.tsv"), sep="\t", index=False)
    log(TAG, f"pairs per group: {pairs_table.group.value_counts().to_dict()}")

    # Sparsity and LeafCutter coverage
    sparsity_table = sparsity(arguments.training_pseudobulk)
    sparsity_table.to_csv(os.path.join(out, "sparsity.tsv"), sep="\t", index=False)
    log(TAG, f"sparsity (median per cell type and animal): counts per gene "
             f"{sparsity_table.reads_per_gene.median():.1f}, reads per ATSE "
             f"{sparsity_table.reads_per_event.median():.2f}")

    coverage = leafcutter_by_pair(pairs, arguments.training_pairs, pairs_table)
    coverage.to_csv(os.path.join(out, "leafcutter_by_pair.tsv"), sep="\t", index=False)
    medians = coverage.groupby("group").events_tested.median().to_dict()
    log(TAG, f"ATSEs LeafCutter could test per pair, median by group: {medians}")

    # Examples
    example_candidates(arguments.junction_table, pairs_table, arguments).to_csv(
        os.path.join(out, "example_candidates.tsv"), sep="\t", index=False)

    intron_of = junction_to_intron(arguments.training_mdata)
    trace = example_trace(arguments.examples, intron_of,
                          {"training nuclei": arguments.training_pairs, "unseen nuclei": arguments.unseen_pairs},
                          arguments.example_ds_dir)
    trace.to_csv(os.path.join(out, "example_trace.tsv"), sep="\t", index=False)

    # SpliceVI against LeafCutter, for each compared run
    pair_folders = {"training": arguments.training_pairs, "unseen": arguments.unseen_pairs}
    for spec in arguments.leafcutter_comparison:
        label, compare_dir = spec.split("=", 1)
        table = leafcutter_vs_splicevi(pairs, compare_dir, intron_of, pair_folders)
        name = "leafcutter_vs_splicevi" + (f"_{label}" if label else "")
        table.to_csv(os.path.join(out, f"{name}.tsv"), sep="\t", index=False)
        log(TAG, f"{name}: {table.pair.nunique()} pairs, {len(table)} tested introns, LeafCutter finds "
                 f"{int(table.leafcutter_call.sum())}, SpliceVI {int(table.splicevi_call.sum())}, both "
                 f"{int((table.splicevi_call & table.leafcutter_call).sum())}")


if __name__ == "__main__":
    main()

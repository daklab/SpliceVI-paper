#!/usr/bin/env python3
"""SpliceVI's DS junctions between EasySci cell types per pair, by cell class (neuron, glia, other), and the table of
every read-supported DS junction deposited with the paper.

The DS junctions are those of Figure 4: the transfer model with fine-tuned decoders, the DM posterior sample, expected
FDR 0.05 over all junctions of a pair, then read support (at least 3 metacells with reads on the ATSE in each cell
type). High confidence means at least 10 such metacells.

Outputs in --out_dir:
    per_pair.tsv                per pair: DS junctions and ATSEs with a DS junction, the read-supported junctions and
                                ATSEs (the junctions that could be found DS), DS per 1,000 of them, the training
                                metacells of each cell type and the pair's class, at read support 3 and 10 ("_hc")
    easysci_ds_junctions.tsv.gz one row per read-supported DS junction and pair, in the paper's terms: SpliceVI's PSI,
                                dPSI and probability of DS, read support, LeafCutter on the training nuclei, and the
                                unseen nuclei's reads and dPSI (validated: dPSI at least 0.1 in SpliceVI's direction,
                                among the junctions that entered validation)
    neuron_neuron_ds.tsv        the rows of easysci_ds_junctions.tsv.gz in pairs of two neuron types

Checks: the DS junctions recomputed from each DS table equal the junctions of the validation run's table
(validate_ds_junctions.py --junction_table), and the introns LeafCutter tested, recomputed from the training nuclei's
LeafCutter results, equal its lc_tested column.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/easysci/related_cell_types.py --splicevi_dir <DS run> --junction_table <ds_calls_fdr0.05.tsv.gz> \\
        --training_pseudobulk_dir <training nuclei pairs> --unseen_pseudobulk_dir <unseen nuclei pairs> \\
        --figure4_dir <figure4_tables.py outputs> --mdata <EasySci training nuclei .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.config import setting
from common.leafcutter import leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.easysci.figure4_tables import METACELLS_COLUMN

TAG = "RELATED CELL TYPES"
SETTINGS = setting("evaluation.easysci_related_types")
FDR = setting("differential_testing.fdr")
READ_SUPPORT_LEVELS = (("", SETTINGS["read_support"]), ("_hc", SETTINGS["high_confidence"]))   # column suffix, minimum
DELTA_PSI = setting("differential_testing.delta_psi")
CONFIRM_DELTA = setting("evaluation.easysci_validation.confirm_delta")
NEURON_COLUMNS = ["cell_type_pair", "gene_name", "junction_mm10_catalog", "splicevi_delta_psi", "probability_ds",
                  "metacells_with_reads_cell_type_1", "metacells_with_reads_cell_type_2", "entered_validation",
                  "unseen_nuclei_delta_psi", "validated", "leafcutter_ds_training_nuclei"]


def list_pairs(splicevi_dir: str, unseen_pseudobulk_dir: str) -> list:
    """The pairs of the DS run that have a pseudobulk of the unseen nuclei."""
    pairs = sorted(pair for pair in os.listdir(splicevi_dir) if "__vs__" in pair and os.path.exists(
        os.path.join(unseen_pseudobulk_dir, pair, "leafcutter_counts.txt.gz")))

    assert len(pairs) == SETTINGS["n_pairs"], (len(pairs), SETTINGS["n_pairs"])
    return pairs


def leafcutter_on_training_nuclei(pair_dir: str) -> tuple:
    """The introns LeafCutter tested successfully on the training nuclei of a pair, and those it finds DS."""
    results = read_leafcutter_results(pair_dir)
    return set(results.index), leafcutter_significant(results, FDR, DELTA_PSI)


def pair_counts(significant, read_support, atse_ids) -> dict:
    """DS junctions and ATSEs, and read-supported junctions and ATSEs, at each read support level of the settings."""
    counts = {}
    for suffix, minimum in READ_SUPPORT_LEVELS:
        # Junctions whose ATSE has reads in enough metacells of each cell type
        supported = read_support >= minimum
        counts[f"ds_junctions{suffix}"] = int((significant & supported).sum())
        counts[f"ds_atses{suffix}"] = int(pd.unique(atse_ids[significant & supported]).size)
        counts[f"junctions_read_supported{suffix}"] = int(supported.sum())
        counts[f"atses_read_supported{suffix}"] = int(pd.unique(atse_ids[supported]).size)
    return counts


def pair_tables(arguments) -> tuple:
    """Per pair, the counts of per_pair.tsv and the read-supported DS junctions with their annotation."""
    # The junction annotation, each cell type's training metacells and the validation run's DS junctions
    splicing_var = read_h5mu_element(arguments.mdata, "mod/splicing/var")[
        ["junction_id", "event_id", "gene_id", "original_mm39_junction_id"]].astype(str).set_index("junction_id")
    metacells = pd.read_csv(os.path.join(arguments.figure4_dir, "cell_type_groups.tsv"),
                            sep="\t").set_index("cell_type")[METACELLS_COLUMN]
    junction_table = pd.read_csv(arguments.junction_table, sep="\t")
    classes = SETTINGS["cell_classes"]

    rows, junctions = [], []
    for pair in list_pairs(arguments.splicevi_dir, arguments.unseen_pseudobulk_dir):
        type_a, type_b = pair.split("__vs__")

        # SpliceVI's DS table: read support, significance at the expected FDR and each junction's ATSE
        ds = pd.read_csv(os.path.join(arguments.splicevi_dir, pair, "DS.csv.gz"))
        read_support = np.minimum(ds.n_obs_group1, ds.n_obs_group2).values
        significant = np.asarray(significant_at_fdr(ds.proba_ds, FDR))
        atse_ids = splicing_var.event_id.reindex(ds.junction_id.astype(str)).values

        assert not pd.isna(atse_ids).any(), f"{pair}: DS junctions missing from the MuData"

        # Check: the DS table gives the validation run's read-supported DS junctions
        pair_junctions = junction_table[junction_table.pair == pair]
        recomputed = set(ds.junction_id[significant & (read_support >= SETTINGS["read_support"])].astype(str))
        assert recomputed == set(pair_junctions.junction_id.astype(str)), f"{pair}: differs from the junction table"

        # Check: LeafCutter's tested introns on the training nuclei give the table's lc_tested
        tested, leafcutter_ds = leafcutter_on_training_nuclei(os.path.join(arguments.training_pseudobulk_dir, pair))
        assert np.array_equal(pair_junctions.intron.isin(tested).values, pair_junctions.lc_tested.values), \
            f"{pair}: LeafCutter's tested introns differ from the junction table"

        # The pair's counts
        rows.append(dict(pair=pair,
                         cell_type_1=type_a,
                         cell_type_2=type_b,
                         class_1=classes[type_a],
                         class_2=classes[type_b],
                         metacells_1=int(metacells[type_a]),
                         metacells_2=int(metacells[type_b]),
                         **pair_counts(significant, read_support, atse_ids)))

        # The pair's read-supported DS junctions with their annotation
        ids = pair_junctions.junction_id.astype(str)
        junctions.append(pair_junctions.assign(
            atse_id=splicing_var.event_id.reindex(ids).values,
            gene_id=splicing_var.gene_id.reindex(ids).values,
            junction_mm39=splicing_var.original_mm39_junction_id.reindex(ids).values,
            leafcutter_ds_training_nuclei=pair_junctions.intron.isin(leafcutter_ds).values,
            cell_type_1=type_a,
            cell_type_2=type_b))
        log(TAG, f"{pair}: {rows[-1]['ds_junctions']} read-supported DS junctions")
    return pd.DataFrame(rows), pd.concat(junctions, ignore_index=True)


def per_pair_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """per_pair.tsv: the counts with the smaller metacell count, the pair class and the DS junctions and ATSEs per
    1,000 read-supported ones."""
    pairs["metacells_min"] = pairs[["metacells_1", "metacells_2"]].min(1)
    pairs["pair_class"] = ["–".join(sorted([class_a, class_b]))
                           for class_a, class_b in zip(pairs.class_1, pairs.class_2)]

    # DS junctions and ATSEs per 1,000 read-supported ones, at each read support level
    for suffix, _ in READ_SUPPORT_LEVELS:
        pairs[f"ds_per_1000_junctions{suffix}"] = (1000 * pairs[f"ds_junctions{suffix}"]
                                                   / pairs[f"junctions_read_supported{suffix}"])
        pairs[f"ds_per_1000_atses{suffix}"] = (1000 * pairs[f"ds_atses{suffix}"]
                                               / pairs[f"atses_read_supported{suffix}"])
    return pairs


def deposited_table(junctions: pd.DataFrame) -> pd.DataFrame:
    """easysci_ds_junctions.tsv.gz: one row per read-supported DS junction and pair, in the paper's terms."""
    # Validated: the unseen nuclei's dPSI is at least 0.1 in SpliceVI's direction (only for junctions that entered
    # validation, empty otherwise)
    validated = np.where(junctions.checkable, np.sign(junctions.dpsi) * junctions.raw_dpsi >= CONFIRM_DELTA, np.nan)
    high_confidence = SETTINGS["high_confidence"]

    return pd.DataFrame({
        # the junction
        "cell_type_pair": junctions.pair,
        "cell_type_1": junctions.cell_type_1,
        "cell_type_2": junctions.cell_type_2,
        "gene_name": junctions.gene_name,
        "gene_id": junctions.gene_id,
        "atse_id": junctions.atse_id,
        "junction_mm10_catalog": junctions.junction_id,
        "junction_mm39": junctions.junction_mm39,
        # SpliceVI on the training nuclei
        "splicevi_psi_cell_type_1": junctions.est_prob1,
        "splicevi_psi_cell_type_2": junctions.est_prob2,
        "splicevi_delta_psi": junctions.dpsi,
        "probability_ds": junctions.proba_ds,
        "metacells_with_reads_cell_type_1": junctions.n_obs_group1,
        "metacells_with_reads_cell_type_2": junctions.n_obs_group2,
        f"high_confidence_{high_confidence}_metacells":
            np.minimum(junctions.n_obs_group1, junctions.n_obs_group2) >= high_confidence,
        # LeafCutter on the training nuclei
        "leafcutter_tested_training_nuclei": junctions.lc_tested,
        "leafcutter_ds_training_nuclei": junctions.leafcutter_ds_training_nuclei,
        # the unseen nuclei
        "entered_validation": junctions.checkable,
        "unseen_atse_reads_cell_type_1": junctions.nA,
        "unseen_atse_reads_cell_type_2": junctions.nB,
        "unseen_nuclei_delta_psi": junctions.raw_dpsi,
        "validated": pd.array([None if np.isnan(value) else bool(value) for value in validated], dtype="boolean")})


def neuron_neuron_table(deposited_path: str) -> pd.DataFrame:
    """The deposited rows in pairs of two neuron types. The deposited file is read back, so the values are those of
    the file."""
    table = pd.read_csv(deposited_path, sep="\t")
    classes = SETTINGS["cell_classes"]
    table = table[table.cell_type_1.map(classes).eq("neuron") & table.cell_type_2.map(classes).eq("neuron")]
    return table[NEURON_COLUMNS].sort_values(["cell_type_pair", "gene_name"])


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splicevi_dir", required=True, help="the SpliceVI DS run (<pair>/DS.csv.gz)")
    parser.add_argument("--junction_table", required=True,
                        help="ds_calls_fdr0.05.tsv.gz of the validation run of the same DS run (read support 3)")
    parser.add_argument("--training_pseudobulk_dir", required=True,
                        help="pseudobulk pair folders of the training nuclei, with LeafCutter's results")
    parser.add_argument("--unseen_pseudobulk_dir", required=True, help="pseudobulk pair folders of the unseen nuclei")
    parser.add_argument("--figure4_dir", required=True, help="outputs of figure4_tables.py (cell_type_groups.tsv)")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (junction annotation)")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Writes the three tables."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_related_cell_types.json",
                     settings=SETTINGS)
    # The per-pair counts
    pairs, junctions = pair_tables(arguments)
    per_pair_table(pairs).to_csv(os.path.join(arguments.out_dir, "per_pair.tsv"), sep="\t", index=False)

    # The deposited table of read-supported DS junctions
    deposited = deposited_table(junctions)
    deposited_path = os.path.join(arguments.out_dir, "easysci_ds_junctions.tsv.gz")
    deposited.to_csv(deposited_path, sep="\t", index=False)
    log(TAG, f"easysci_ds_junctions.tsv.gz: {len(deposited)} rows, {int(deposited.entered_validation.sum())} entered "
             f"validation, {int(deposited.validated.sum())} validated")

    # Its rows in pairs of two neuron types
    neurons = neuron_neuron_table(deposited_path)
    neurons.to_csv(os.path.join(arguments.out_dir, "neuron_neuron_ds.tsv"), sep="\t", index=False)
    log(TAG, f"neuron_neuron_ds.tsv: {len(neurons)} junctions in {neurons.cell_type_pair.nunique()} pairs, "
             f"{neurons.gene_name.nunique()} genes")


if __name__ == "__main__":
    main()

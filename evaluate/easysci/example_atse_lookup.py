#!/usr/bin/env python3
"""Where the values quoted for the Prkg1 example of Figure 4f (and for the Slain1 ATSE) come from.

1. The junctions of the Prkg1 and Slain1 ATSEs (mm10 ids as in the model, with the mm39 originals), each checked
   against the GENCODE vM19 exon boundaries.
2. Prkg1's two alternative first exons in every EasySci cell type: training metacells, the read-pooled PSI and ATSE
   reads of the training and the unseen nuclei, and SpliceVI's PSI (mean and range over the pairs of the cell type).
3. The pairs in which SpliceVI finds either Prkg1 junction DS (at the paper's FDR, and with read support).

Inputs: the SpliceVI DS run of Figure 4f, the pseudobulk of the training and the unseen nuclei, the cell-type groups of
figure4_tables.py and the EasySci training-nuclei MuData. Outputs in --out_dir: atse_junctions.tsv,
prkg1_by_cell_type.tsv, prkg1_calls_by_pair.tsv.

Usage:
    python evaluate/easysci/example_atse_lookup.py --ds_dir <SpliceVI DS run> --training_pseudobulk_dir <dir> \\
        --unseen_pseudobulk_dir <dir> --figure4_dir <dir> --mdata <EasySci training nuclei .h5mu> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.config import load_config, setting
from common.leafcutter import leafcutter_intron_name, read_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr
from evaluate.easysci.figure4_tables import METACELLS_COLUMN

TAG = "EXAMPLE ATSE LOOKUP"
SETTINGS = setting("evaluation.easysci_figure4.lookup")
OUTPUT_BY_PAIR = "prkg1_calls_by_pair.tsv"   # the paper's file name


def annotated_ends(gtf_path: str, genes) -> tuple:
    """For the exons of the given genes: {(chromosome, last base): transcripts} and {(chromosome, first base):
    transcripts}."""
    ends, starts = {}, {}
    with open(gtf_path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if fields[2] != "exon":
                continue
            gene = fields[8].split('gene_name "')[1].split('"')[0]
            if gene not in genes:
                continue

            # The exon's last base and first base, with the transcript that has it
            transcript = fields[8].split('transcript_name "')[1].split('"')[0]
            ends.setdefault((fields[0], int(fields[4])), set()).add(transcript)
            starts.setdefault((fields[0], int(fields[3])), set()).add(transcript)
    return ends, starts


def atse_junctions(var: pd.DataFrame, atses, gtf_path: str) -> pd.DataFrame:
    """The junctions of the ATSEs with the transcripts whose exons end at the junction's start and start after its end
    (a junction starts at the last base of the upstream exon and ends at the last intron base)."""
    junctions = var[var.event_id.isin(atses)][["event_id", "gene_name", "gene_id", "junction_id",
                                                 "original_mm39_junction_id", "n_junctions_in_atse"]].copy()
    ends, starts = annotated_ends(gtf_path, set(junctions.gene_name))

    # Per junction: the transcripts with an exon ending at its start and an exon starting after its end
    rows = []
    for junction in junctions.junction_id:
        chromosome, start, end, _ = junction.rsplit("_", 3)
        upstream, downstream = (ends.get((chromosome, int(start)), set()),
                                starts.get((chromosome, int(end) + 1), set()))
        rows.append(dict(exon_end_at_start_in=";".join(sorted(upstream)),
                         exon_start_at_end_in=";".join(sorted(downstream)),
                         both_ends_annotated=bool(upstream and downstream),
                         same_transcript=";".join(sorted(upstream & downstream))))
    return pd.concat([junctions.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def by_cell_type(arguments, junctions: dict, atse: str) -> pd.DataFrame:
    """Per cell type: training metacells, SpliceVI's PSI over its pairs, and the pooled PSI and ATSE reads of the
    training and unseen nuclei, for each first exon."""
    groups = pd.read_csv(os.path.join(arguments.figure4_dir, "cell_type_groups.tsv"), sep="\t").set_index("cell_type")
    intron_of = {junction: leafcutter_intron_name(junction, atse) for junction in junctions.values()}

    estimates, reads = {}, {}
    for pair in sorted(pair for pair in os.listdir(arguments.ds_dir) if "__vs__" in pair):   # pair folders only
        type_a, type_b = pair.split("__vs__")

        # SpliceVI's PSI of each cell type in this pair
        ds = pd.read_csv(os.path.join(arguments.ds_dir, pair, "DS.csv.gz"))
        ds = ds[ds.junction_id.isin(list(junctions.values()))].set_index("junction_id")
        for junction in junctions.values():
            estimates.setdefault((type_a, junction), []).append(float(ds.loc[junction, "est_prob1"]))
            estimates.setdefault((type_b, junction), []).append(float(ds.loc[junction, "est_prob2"]))

        # Pooled reads of each cell type (the first pair that has the cell type gives its value)
        for source, folder in (("training", arguments.training_pseudobulk_dir),
                               ("unseen", arguments.unseen_pseudobulk_dir)):
            path = os.path.join(folder, pair, "leafcutter_counts.txt.gz")
            if not os.path.exists(path):
                continue
            # Each sample's reads of the junction and of its ATSE (LeafCutter cluster)
            counts = read_leafcutter_counts(path)
            atse_reads = counts.groupby(counts.index.str.split(":").str[3].values).transform("sum")
            for cell_type in (type_a, type_b):
                columns = [column for column in counts.columns if column.startswith(cell_type + "|")]
                for junction in junctions.values():
                    key = (source, cell_type, junction)
                    if key not in reads and intron_of[junction] in counts.index:
                        reads[key] = (int(counts.loc[intron_of[junction], columns].sum()),
                                      int(atse_reads.loc[intron_of[junction], columns].sum()))

    # One row per cell type: SpliceVI's PSI (mean and range over pairs) and the pooled PSI of both read sets
    rows = []
    for cell_type in groups.index:
        row = dict(cell_type=cell_type,
                   training_metacells=int(groups.loc[cell_type, METACELLS_COLUMN]),
                   size=groups.loc[cell_type, "size"])
        for label, junction in junctions.items():
            values = np.array(estimates[(cell_type, junction)])
            row[f"splicevi_psi_{label}"] = float(values.mean())
            row[f"splicevi_psi_{label}_range_over_pairs"] = float(values.max() - values.min())
            for source in ("training", "unseen"):
                junction_reads, total = reads.get((source, cell_type, junction), (0, 0))
                row[f"{source}_psi_{label}"] = junction_reads / total if total else np.nan
                row[f"{source}_atse_reads"] = total
        rows.append(row)
    return pd.DataFrame(rows)


def ds_by_pair(ds_dir: str, junctions: dict) -> pd.DataFrame:
    """Per pair and first exon: SpliceVI's dPSI and DS probability, and whether it is DS (at the paper's FDR, and with
    read support)."""
    rows = []
    for pair in sorted(pair for pair in os.listdir(ds_dir) if "__vs__" in pair):   # pair folders only
        # The pair's DS junctions at the paper's FDR, and read support
        ds = pd.read_csv(os.path.join(ds_dir, pair, "DS.csv.gz"))
        found = significant_at_fdr(ds.proba_ds, setting("differential_testing.fdr"))
        supported = (np.minimum(ds.n_obs_group1, ds.n_obs_group2)
                     >= setting("differential_testing.min_cells_with_reads")).values

        # The two first-exon junctions' rows
        for label, junction in junctions.items():
            i = np.flatnonzero(ds.junction_id.values == junction)[0]
            rows.append(dict(pair=pair,
                             junction=label,
                             dpsi=float(ds.est_prob1.iloc[i] - ds.est_prob2.iloc[i]),
                             proba_ds=float(ds.proba_ds.iloc[i]),
                             call_fdr05=bool(found[i]),
                             read_supported=bool(supported[i]),
                             call_fdr05_supported=bool(found[i] and supported[i]),
                             n_obs_group1=int(ds.n_obs_group1.iloc[i]),
                             n_obs_group2=int(ds.n_obs_group2.iloc[i])))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ds_dir", required=True, help="SpliceVI DS run of Figure 4f (<A>__vs__<B>/DS.csv.gz)")
    parser.add_argument("--training_pseudobulk_dir", required=True)
    parser.add_argument("--unseen_pseudobulk_dir", required=True)
    parser.add_argument("--figure4_dir", required=True, help="outputs of figure4_tables.py (cell_type_groups.tsv)")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (the junction table)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gtf", default=os.path.join(load_config()["paths"]["data"]["genome_annotation"], "genes",
                                                      "genes.gtf"))
    return parser.parse_args()


def main():
    """Writes the three lookup tables."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_example_atse_lookup.json",
                     settings=SETTINGS)

    # The ATSE of Prkg1's two first-exon junctions (both must be in the same ATSE)
    var = read_h5mu_element(arguments.mdata, "mod/splicing/var").astype(str)
    junctions = SETTINGS["prkg1_first_exons"]
    atse = var.loc[var.junction_id == junctions["beta"], "event_id"].iloc[0]

    assert var.loc[var.junction_id == junctions["alpha"], "event_id"].iloc[0] == atse, "the two junctions' ATSEs differ"

    # 1. The ATSEs' junctions against the annotation
    table = atse_junctions(var, [atse] + SETTINGS["other_atses"], arguments.gtf)
    table.to_csv(os.path.join(arguments.out_dir, "atse_junctions.tsv"), sep="\t", index=False)

    # 2. The first exons in every cell type
    cell_types = by_cell_type(arguments, junctions, atse)
    cell_types.to_csv(os.path.join(arguments.out_dir, "prkg1_by_cell_type.tsv"), sep="\t", index=False)

    # 3. The pairs where SpliceVI finds either junction DS
    per_pair = ds_by_pair(arguments.ds_dir, junctions)
    per_pair.to_csv(os.path.join(arguments.out_dir, OUTPUT_BY_PAIR), sep="\t", index=False)
    found = per_pair.groupby("pair").agg(any_fdr=("call_fdr05", "any"), any_supported=("call_fdr05_supported", "any"))
    log(TAG, f"pairs: {len(found)}, Prkg1 DS (either junction): {int(found.any_fdr.sum())}, "
             f"with read support: {int(found.any_supported.sum())}")


if __name__ == "__main__":
    main()

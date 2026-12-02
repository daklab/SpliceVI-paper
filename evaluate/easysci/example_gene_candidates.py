#!/usr/bin/env python3
"""The candidate genes for the Slain1 supplementary figure: SpliceVI's DS junctions between EasySci cell types that
LeafCutter could not test, and the three checks made on them.

    select     SpliceVI's read-supported DS junctions (FDR 0.05, read support 3) that entered validation in the unseen
               nuclei with the same sign, with |dPSI| >= 0.2, in an intron LeafCutter did not test, outside the
               excluded genes. They are ranked by proba_ds, then |dPSI|, and the best junction of each gene is kept,
               for the first 15 genes -> passing_rows.tsv.gz (every junction that passes), top15.tsv
    structure  each candidate's ATSE: its junctions, the type of alternative splicing, the GENCODE vM19 exons inside
               the skipping intron and whether the flanking exons are annotated (event_structure.tsv), and the
               cassette exon the inclusion junctions define: its length, frame, annotation and the cell type that
               includes it (cassette_exons.tsv)
    atlas      the same junction in AB (other animals), for the candidates whose two cell types have AB counterparts:
               raw PSI (junction reads / ATSE reads pooled over the counterpart's clusters) and LeafletFA's PSI (ATSE
               read-weighted mean over the clusters), and whether each difference has SpliceVI's sign
               -> allen_cluster_to_broad.tsv (each AB cluster's majority broad cell type), allen_check.tsv, and
               allen_counterparts.tsv (every candidate junction's pooled reads and PSI in every counterpart, whichever
               pair ranked first)

The rule reads the per-junction table of the validation run of Figure 4's DS run (validate_ds_junctions.py
--junction_table, evaluation.easysci_example_candidates.validation_run).

The paper's candidates were chosen with an earlier version of this selection. It read the DS run of an earlier fit of
the transfer model with fine-tuned decoders, validated by the validation script of that date, which took LeafCutter
testability from the LeafCutter run of the unseen nuclei (since 14 Nov 2026 it is taken from the training nuclei).
Run as it is now, the selection keeps Slain1's skipping junction at rank 11, passing in the same four cell-type pairs
(its best-ranked pair is now oligodendrocytes against dentate gyrus neurons, and the figure's pair, cortical
projection neurons against oligodendrocytes, still passes). 14 of the 15 genes are the same (Pacsin2 instead of
Neo1), 5 of them with a different best-ranked pair, and 3,872 junctions pass instead of 4,029. The candidate list
therefore differs slightly from the one the figure was chosen from.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/easysci/example_gene_candidates.py select --junction_table <ds_calls_fdr0.05.tsv.gz> --out_dir <dir>
    python evaluate/easysci/example_gene_candidates.py structure --mdata <EasySci training nuclei .h5mu> --out_dir <dir>
    python evaluate/easysci/example_gene_candidates.py atlas --allen_mdata <AB .h5mu, all cells> \\
        --leafletfa_table <LeafletFA AB export .tsv.gz> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.config import load_config, setting
from common.messages import log
from common.run_records import write_run_record

TAG = "EXAMPLE GENE CANDIDATES"
SETTINGS = setting("evaluation.easysci_example_candidates")
CASSETTE = "cassette exon (candidate = skipping junction)"


# ----------------------------------------------------------------------------------------------------------------------
# select
# ----------------------------------------------------------------------------------------------------------------------

def select(junction_table: str) -> tuple:
    """Every junction that passes the rule, ranked, and the best-ranked junction of each of the first genes."""
    rule = SETTINGS["selection"]
    min_support, min_reads = rule["min_support"], rule["min_unseen_reads"]
    junctions = pd.read_csv(junction_table, sep="\t")

    # Read support in both cell types
    passing = junctions[(junctions.n_obs_group1 >= min_support) & (junctions.n_obs_group2 >= min_support)]
    log(TAG, f"read-supported DS junctions: {len(passing)}")

    # Entered validation in the unseen nuclei, with SpliceVI's sign
    passing = passing[(passing.nA >= min_reads)
                      & (passing.nB >= min_reads)
                      & (np.sign(passing.raw_dpsi) == np.sign(passing.dpsi))]
    log(TAG, f"entered validation with SpliceVI's sign: {len(passing)}")

    # A large dPSI, in an intron LeafCutter did not test
    passing = passing[passing.dpsi.abs() >= rule["min_abs_dpsi"]]
    passing = passing[~passing.lc_tested]
    log(TAG, f"|dPSI| >= {rule['min_abs_dpsi']} and not tested by LeafCutter: {len(passing)}")

    # Outside the excluded genes, ranked by probability of DS, then |dPSI|
    passing = passing[~passing.gene_name.isin(rule["excluded_genes"])]
    passing = passing.assign(absd=passing.dpsi.abs()).sort_values(["proba_ds", "absd"], ascending=False,
                                                                   kind="stable")   # ties keep table order
    log(TAG, f"outside the excluded genes: {len(passing)} junctions, {passing.gene_name.nunique()} genes")
    return passing, passing.drop_duplicates("gene_name").head(rule["n_genes"])


# ----------------------------------------------------------------------------------------------------------------------
# structure
# ----------------------------------------------------------------------------------------------------------------------

def coordinates(junction_id: str) -> tuple:
    """(start, end) of a junction "chrom_start_end_strand": the upstream exon ends at start (in genome order) and the
    downstream exon starts at end + 1."""
    _, start, end, _ = junction_id.rsplit("_", 3)
    return int(start), int(end)


def gene_annotation(gtf_path: str, genes) -> pd.DataFrame:
    """The annotated exons of the given genes: gene, transcript, start, end."""
    rows = []
    with open(gtf_path) as handle:
        for line in handle:
            fields = line.split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            gene = fields[8].split('gene_name "')[1].split('"')[0]
            if gene in genes:
                rows.append(dict(gene=gene, transcript=fields[8].split('transcript_name "')[1].split('"')[0],
                                 start=int(fields[3]), end=int(fields[4]), strand=fields[6]))
    return pd.DataFrame(rows)


def splicing_type(candidate: str, siblings: list, strand: str) -> tuple:
    """The type of alternative splicing of the candidate junction among its ATSE's junctions, and the inclusion
    junctions. A sibling sharing the candidate's start and one sharing its end, enclosing an exon, make it the
    skipping junction of a cassette exon (the first such pair in catalog order is used). A sibling that encloses the
    candidate and shares one of its ends makes it an inclusion junction of a cassette exon. Otherwise a shared start
    (end) is an alternative acceptor (donor) on the + strand and the reverse on the - strand."""
    start, end = coordinates(candidate)

    # The siblings sharing the candidate's start and those sharing its end
    same_start = [sibling for sibling in siblings if coordinates(sibling)[0] == start]
    same_end = [sibling for sibling in siblings if coordinates(sibling)[1] == end]

    # Skipping junction: two such siblings enclose an exon
    for upstream in same_start:
        for downstream in same_end:
            if coordinates(upstream)[1] < coordinates(downstream)[0]:
                return CASSETTE, (upstream, downstream)

    # Inclusion junction: a sibling sharing one end encloses the candidate
    if any(coordinates(sibling)[0] <= start and coordinates(sibling)[1] >= end for sibling in same_start + same_end):
        return "cassette exon (candidate = inclusion junction)", None

    # Otherwise an alternative splice site, by strand
    if same_start:
        return ("alternative 3' splice site" if strand == "+" else "alternative 5' splice site"), None
    if same_end:
        return ("alternative 5' splice site" if strand == "+" else "alternative 3' splice site"), None
    return "other (unsure)", None


def structure(top: pd.DataFrame, splicing_var: pd.DataFrame, exons: pd.DataFrame) -> tuple:
    """event_structure.tsv and cassette_exons.tsv, one row per candidate."""
    annotation = splicing_var["annotation"] if "annotation" in splicing_var else None
    structure_rows, cassette_rows = [], []
    for _, candidate in top.iterrows():
        junction, gene = candidate.junction_id, candidate.gene_name

        # The candidate's ATSE in the catalog
        in_catalog = splicing_var.event_id[splicing_var.junction_id == junction]
        assert len(in_catalog), f"{junction} is not in the junction catalog"

        atse = in_catalog.iloc[0]
        atse_junctions = splicing_var.junction_id[splicing_var.event_id == atse].tolist()
        siblings = [other for other in atse_junctions if other != junction]

        # The type of alternative splicing, from the ATSE's other junctions
        strand = junction.rsplit("_", 1)[1]
        kind, inclusion = splicing_type(junction, siblings, strand)

        # Annotated exons inside the skipping intron, and whether the flanking exons are annotated
        start, end = coordinates(junction)
        gene_exons = exons[exons.gene == gene]
        inside = (gene_exons[(gene_exons.start > start) & (gene_exons.end <= end)][["start", "end"]]
                  .drop_duplicates()
                  .sort_values("start"))
        ends_before, starts_after = ((gene_exons.end == start).any(),
                                     (gene_exons.start == end + 1).any())

        structure_rows.append(dict(
            gene=gene,
            junction_id=junction,
            event_id=atse,
            junctions_in_event=len(atse_junctions),
            event_type=kind,
            annotation="" if annotation is None else str(annotation[splicing_var.junction_id == junction].iloc[0]),
            exons_fully_inside_intron=len(inside),
            inside_exon_coords=";".join(f"{first}-{last}" for first, last in inside.values),
            donor_exon_annotated=bool(ends_before if strand == "+" else starts_after),
            acceptor_exon_annotated=bool(starts_after if strand == "+" else ends_before),
            gencode_transcripts=gene_exons.transcript.nunique(),
            siblings=";".join(siblings)))
        if inclusion is None:
            continue

        # The cassette exon runs from the end of the inclusion junction sharing the start to the start of the one
        # sharing the end. The skipping junction's PSI is higher where the exon is skipped.
        first, last = coordinates(inclusion[0])[1] + 1, coordinates(inclusion[1])[0]
        length = last - first + 1
        annotated = ((gene_exons.start == first) & (gene_exons.end == last)).any()

        type_a, type_b = candidate.pair.split("__vs__")
        cassette_rows.append(dict(
            gene=gene,
            skipping_higher_in=type_a if candidate.dpsi > 0 else type_b,
            inclusion_higher_in=type_b if candidate.dpsi > 0 else type_a,
            exon=f"{first}-{last}",
            exon_nt=length,
            gencode=f"annotated {first}-{last} ({length} nt)" if annotated else "NOT annotated in GENCODE vM19",
            frame="multiple of 3" if length % 3 == 0 else "not a multiple of 3"))
    return pd.DataFrame(structure_rows), pd.DataFrame(cassette_rows)


# ----------------------------------------------------------------------------------------------------------------------
# atlas
# ----------------------------------------------------------------------------------------------------------------------

def cluster_broad_types(allen_mdata: str) -> pd.Series:
    """Each AB cluster's (cell_ontology_class without its number) most common broad cell type (a tie goes to the first
    in value_counts order)."""
    obs = read_h5mu_element(allen_mdata, "obs")
    clusters = obs.cell_ontology_class.astype(str).str.replace(r"^\d+\s*[-_ ]?\s*", "", regex=True)
    return obs.assign(cluster=clusters).groupby("cluster").broad_cell_type.agg(
        lambda types: types.astype(str).value_counts().index[0])


def counterpart_clusters(broad_of: pd.Series) -> dict:
    """{EasySci cell type: its AB clusters} for the cell types with a counterpart (settings atlas.counterparts)."""
    clusters = {}
    for cell_type, rule in SETTINGS["atlas"]["counterparts"].items():
        if "clusters" in rule:
            clusters[cell_type] = list(rule["clusters"])
        else:
            clusters[cell_type] = [cluster for cluster, broad in broad_of.items()
                                   if broad in rule["broad"] and cluster not in rule.get("exclude", [])]
    return clusters


def leafletfa_rows(leafletfa_table: str, junctions: set) -> pd.DataFrame:
    """The LeafletFA export's rows of the given junctions in AB (one row per cluster and junction)."""
    export = pd.read_csv(leafletfa_table, sep="\t", usecols=["dataset", "junction_id", "cell_type", "psi",
                                                            "junction_reads", "atse_reads", "cells"])
    return export[(export.dataset == SETTINGS["atlas"]["dataset"]) & export.junction_id.isin(junctions)]


def pooled_counterpart(junction_rows: pd.DataFrame, clusters: list) -> dict:
    """One junction's reads pooled over a counterpart's clusters: clusters, ATSE and junction reads, cells, raw PSI
    (junction reads / ATSE reads) and LeafletFA's PSI (ATSE read-weighted mean over the clusters)."""
    pooled = junction_rows[junction_rows.cell_type.isin(clusters)]
    reads = pooled.atse_reads.sum()
    return dict(clusters=len(pooled), event_reads=reads, junction_reads=pooled.junction_reads.sum(),
                cells=pooled.cells.sum(),
                raw_psi=pooled.junction_reads.sum() / reads if reads else np.nan,
                lfa_psi=(pooled.psi * pooled.atse_reads).sum() / reads if reads else np.nan)


def atlas_check(top: pd.DataFrame, export: pd.DataFrame, clusters: dict) -> pd.DataFrame:
    """allen_check.tsv: per candidate, each counterpart's pooled AB reads, raw and LeafletFA PSI, and the verdict."""
    rule = SETTINGS["atlas"]
    rows = []
    for _, candidate in top.iterrows():
        type_a, type_b = candidate.pair.split("__vs__")
        row = dict(gene=candidate.gene_name, pair=candidate.pair, junction_id=candidate.junction_id,
                   v9_dpsi=candidate.dpsi)   # the paper's column name: SpliceVI's dPSI of the run read

        # Cell types without an AB counterpart are not checked
        if type_a not in clusters or type_b not in clusters:
            rows.append(dict(row, allen="no counterpart"))
            continue

        # Each cell type's reads pooled over its counterpart's clusters
        junction_rows = export[export.junction_id == candidate.junction_id]
        for side, cell_type in (("A", type_a), ("B", type_b)):
            row.update({f"{side}_{name}": value
                        for name, value in pooled_counterpart(junction_rows, clusters[cell_type]).items()})

        # Too few AB reads in either counterpart: no verdict
        if min(row["A_event_reads"], row["B_event_reads"]) < rule["min_atse_reads"]:
            rows.append(dict(row, allen="insufficient AB reads"))
            continue

        # Whether each AB difference has SpliceVI's sign
        verdicts = []
        for method, column in (("raw", "raw_psi"), ("LeafletFA", "lfa_psi")):
            sign = np.sign(row[f"A_{column}"] - row[f"B_{column}"])
            verdict = "no difference" if sign == 0 else ("matches" if sign == np.sign(candidate.dpsi) else "opposite")
            verdicts.append(f"{method} {verdict}")
        rows.append(dict(row, allen="; ".join(verdicts)))

    # The paper's column order
    columns = ["gene", "pair", "junction_id", "v9_dpsi"] + [f"{side}_{name}" for side in "AB" for name in (
        "clusters", "event_reads", "junction_reads", "cells", "raw_psi", "lfa_psi")] + ["allen"]
    return pd.DataFrame(rows).reindex(columns=columns)


def counterpart_reads(top: pd.DataFrame, export: pd.DataFrame, clusters: dict) -> pd.DataFrame:
    """allen_counterparts.tsv: every candidate junction's pooled reads and PSI in every AB counterpart, so a number
    about one counterpart does not depend on which pair of the gene ranked first."""
    rows = []
    for _, candidate in top.iterrows():
        junction_rows = export[export.junction_id == candidate.junction_id]
        for cell_type, cell_type_clusters in clusters.items():
            rows.append(dict(gene=candidate.gene_name, junction_id=candidate.junction_id, cell_type=cell_type,
                             **pooled_counterpart(junction_rows, cell_type_clusters)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["select", "structure", "atlas"])
    parser.add_argument("--junction_table", help="select: the validation run's ds_calls_fdr0.05.tsv.gz")
    parser.add_argument("--mdata", help="structure: EasySci training nuclei (the junction catalog)")
    parser.add_argument("--gtf", default=os.path.join(load_config()["paths"]["data"]["genome_annotation"], "genes",
                                                      "genes.gtf"))
    parser.add_argument("--allen_mdata", help="atlas: the AB MuData with every cell (cluster labels)")
    parser.add_argument("--leafletfa_table", default=load_config()["paths"]["data"]["leafletfa_ab_catalog"],
                        help="atlas: LeafletFA's AB export, per cluster and junction")
    parser.add_argument("--out_dir", required=True, help="also where structure and atlas read top15.tsv")
    arguments = parser.parse_args()
    needed = {"select": ["junction_table"], "structure": ["mdata"], "atlas": ["allen_mdata"]}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)
    write_run_record(out, vars(arguments), file_name=f"run_info_example_gene_candidates_{arguments.step}.json",
                     settings=SETTINGS)

    # select: the junctions that pass the rule and the candidates
    if arguments.step == "select":
        passing, top = select(arguments.junction_table)
        passing.to_csv(os.path.join(out, "passing_rows.tsv.gz"), sep="\t", index=False)
        top.to_csv(os.path.join(out, "top15.tsv"), sep="\t", index=False)
        log(TAG, f"candidates: {', '.join(top.gene_name)}")
        return

    # structure and atlas read the candidates select wrote
    top = pd.read_csv(os.path.join(out, "top15.tsv"), sep="\t")
    if arguments.step == "structure":
        splicing_var = read_h5mu_element(arguments.mdata, "mod/splicing/var")
        splicing_var = splicing_var.assign(junction_id=splicing_var.junction_id.astype(str),
                                           event_id=splicing_var.event_id.astype(str))
        atse_structure, cassettes = structure(top, splicing_var,
                                              gene_annotation(arguments.gtf, set(top.gene_name)))
        atse_structure.to_csv(os.path.join(out, "event_structure.tsv"), sep="\t", index=False)
        cassettes.to_csv(os.path.join(out, "cassette_exons.tsv"), sep="\t", index=False)
    else:
        broad_of = cluster_broad_types(arguments.allen_mdata)
        pd.DataFrame({"row_0": broad_of.index, "broad": broad_of.values}).to_csv(   # the paper's column names
            os.path.join(out, "allen_cluster_to_broad.tsv"), sep="\t", index=False)
        clusters = counterpart_clusters(broad_of)
        export = leafletfa_rows(arguments.leafletfa_table, set(top.junction_id))
        atlas_check(top, export, clusters).to_csv(os.path.join(out, "allen_check.tsv"), sep="\t", index=False)
        counterpart_reads(top, export, clusters).to_csv(os.path.join(out, "allen_counterparts.tsv"), sep="\t",
                                                        index=False)
    log(TAG, f"{arguments.step} done")


if __name__ == "__main__":
    main()

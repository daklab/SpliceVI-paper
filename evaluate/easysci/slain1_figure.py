#!/usr/bin/env python3
"""The tables of the Slain1 supplementary figure and its numbers, from the reads and the annotation (the imputed
expression is slain1_imputed.py). Slain1's ATSE has three junctions: the skipping junction, which SpliceVI finds DS
between neurons and oligodendrocytes, and the two inclusion junctions of its 150-nt exon.

    annotation   every junction of the candidates' ATSEs (example_gene_candidates.py outputs): intron length, splice
                 site motif from the genome, whether its ends and the junction itself are annotated in GENCODE vM19
                 -> s198_junction_annotation.tsv
    gene_model   every transcript, exon, CDS and UTR record of the gene's protein-coding transcripts, with exon
                 numbers along the transcript (panel a) -> slain1_gene_model.tsv
    trace        per animal, cell type and read set (training or unseen nuclei), the reads and PSI of each junction
                 of the ATSE and SpliceVI's PSI, for every candidate's pair (trace.tsv) and for Slain1 in every pair
                 that passes the candidate rule (panel c, slain1_trace4.tsv)
    allen_groups the skipping junction's raw PSI in five AB groups, over all cells (panel b)
                 -> slain1_allen_groups_v2.tsv
    expression   Slain1 counts per 10,000 per EasySci training metacell and AB cell, by group, and SpliceVI's DE of
                 Slain1 and DS of the skipping junction in every pair of a neuron type with oligodendrocytes or
                 astrocytes -> slain1_expr_easysci.tsv, slain1_expr_allen.tsv, slain1_expr_summary.tsv, slain1_de.tsv
    specificity  pooled PSI of the three junctions by group, the skipping PSI against Slain1 expression within each
                 group, and the EasySci pseudobulk reads of the three junctions per cell type
                 -> slain1_junction_psi.tsv, slain1_psi_vs_expr.tsv, slain1_psi_by_expr_tertile.tsv,
                    slain1_easysci_pseudobulk_junction_psi.tsv

A junction "chrom_A_B_strand" has its intron from A + 1 to B (1-based): the exon before it ends at A and the exon after
it starts at B + 1. The output file names are the original ones.

Panel c of the figure in the paper was made from the DS run of an earlier fit of the transfer model with
fine-tuned decoders (example_gene_candidates.py). With the deposited fit, the reads and raw PSI are the same,
SpliceVI's PSI differs by up to 0.003, and the four pairs, ranked by the probability of DS (all between 0.998 and 1)
and then by |dPSI|, come out in another order.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/easysci/slain1_figure.py <step> --candidates_dir <example_gene_candidates.py outputs> \\
        --training_pseudobulk_dir <training nuclei pairs> --unseen_pseudobulk_dir <unseen nuclei pairs> \\
        --ds_dir <SpliceVI DS run> --de_dir <SpliceVI DE run> --mdata <EasySci training nuclei .h5mu> \\
        --allen_mdata <AB .h5mu, all cells> --out_dir <dir>
    (each step needs only some of these options, listed in --help)
"""
import argparse
import os
import re

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.arrays import read_h5mu_element
from common.celltypes import easysci_cell_types
from common.config import load_config, setting
from common.leafcutter import leafcutter_intron_name, read_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr

TAG = "SLAIN1 FIGURE"
SETTINGS = setting("evaluation.easysci_slain1")
CELL_TYPES = setting("evaluation.splicevi_de_ds.cell_types.easysci")
FDR = setting("differential_testing.fdr")
MIN_SUPPORT = setting("differential_testing.min_cells_with_reads")
CHUNK = 2000   # rows of a sparse matrix read at once
CANONICAL_MOTIFS = ("GT-AG", "GC-AG", "AT-AC")
# Each read set: its label in the trace tables, its label in the pseudobulk reads table (the original values) and the
# command-line option of its pair folders
READ_SETS = (("training nuclei", "pseudobulk_train", "training_pseudobulk_dir"),
             ("unseen nuclei", "pseudobulk_valid", "unseen_pseudobulk_dir"))


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def h5_column(group, key) -> np.ndarray:
    """One column of an obs or var table in an h5 file, as strings (categorical or plain)."""
    values = group[key]
    if isinstance(values, h5py.Dataset):
        return values[()].astype(str)
    return values["categories"][()][values["codes"][()]].astype(str)


def csr_columns(matrix, columns) -> tuple:
    """The given columns of a CSR matrix stored in an h5 group, dense (rows x columns), and every row's sum, read in
    blocks of CHUNK rows."""
    indptr = matrix["indptr"][()]
    n_rows = len(indptr) - 1
    out, row_sums = np.zeros((n_rows, len(columns))), np.zeros(n_rows)
    position = {column: k for k, column in enumerate(columns)}

    for first in range(0, n_rows, CHUNK):
        # The stored entries of this block of rows, and the row of each
        last = min(first + CHUNK, n_rows)
        indices = matrix["indices"][indptr[first]:indptr[last]]
        data = matrix["data"][indptr[first]:indptr[last]]
        rows = np.repeat(np.arange(first, last), np.diff(indptr[first:last + 1]))

        # Row sums over all columns, then the requested columns
        row_sums[first:last] = np.bincount(rows - first, weights=data, minlength=last - first)
        for column, k in position.items():
            hit = indices == column
            out[rows[hit], k] = data[hit]
    return out, row_sums


def allen_groups(clusters, broad_types) -> np.ndarray:
    """Each AB cell's group of the settings (allen_groups), or "" for cells in none. A group is a cluster number range
    of one cluster name ending, or a broad cell type."""
    clusters, broad_types = pd.Series(clusters), pd.Series(broad_types)
    numbers = pd.to_numeric(clusters.str.split("_").str[0], errors="coerce")   # the cluster number in its name
    group = np.full(len(clusters), "", dtype=object)

    for name, rule in SETTINGS["allen_groups"].items():
        # The group's cells: a broad cell type, or a range of cluster numbers
        if "broad" in rule:
            member = broad_types == rule["broad"]
        else:
            first, last = rule["cluster_numbers"]
            member = clusters.str.endswith(rule["cluster_suffix"]) & numbers.between(first, last)

        assert not (group[member.values] != "").any(), f"{name} overlaps another group"

        group[member.values] = name
    return group


def read_atse_and_gene(mdata_path: str, rna_key: str) -> pd.DataFrame:
    """Per cell or metacell: the reads of the ATSE's three junctions and of the ATSE, the gene's counts, the library
    (counts summed over the modeled genes) and the gene's counts per 10,000, with the expression modality's cluster,
    broad cell type and animal where the file has them."""
    junctions = SETTINGS["junctions"]
    with h5py.File(mdata_path, "r") as handle:
        splicing, rna = handle["mod/splicing"], handle["mod/rna"]

        # The ATSE's junctions in the splicing catalog (the gene must have only this ATSE)
        junction_ids, atse_ids = (h5_column(splicing["var"], "junction_id"),
                                  h5_column(splicing["var"], "event_id"))

        assert set(junction_ids[atse_ids == SETTINGS["atse"]]) == set(junctions.values())
        assert (h5_column(splicing["var"], "gene_name") == SETTINGS["gene"]).sum() == 3, "the gene has another ATSE"

        columns = [int(np.flatnonzero(junction_ids == junctions[name])[0]) for name in junctions]

        # Junction reads and ATSE reads of the three junctions
        junction_reads, _ = csr_columns(splicing["layers"]["cell_by_junction_matrix"], columns)
        atse_reads, _ = csr_columns(splicing["layers"]["cell_by_cluster_matrix"], columns)

        # The ATSE total is the same on every junction, and equals the junctions' sum
        assert np.allclose(atse_reads[:, 0], atse_reads[:, 1])
        assert np.allclose(atse_reads[:, 0], atse_reads[:, 2])
        assert np.allclose(junction_reads.sum(1), atse_reads[:, 0]), "the junctions do not add up to the ATSE"

        # The gene's counts and each row's library (counts summed over the modeled genes)
        gene = int(np.flatnonzero(h5_column(rna["var"], "gene_name") == SETTINGS["gene"])[0])
        counts, library = csr_columns(rna["X"] if rna_key == "X" else rna["layers"][rna_key], [gene])

        # The two modalities must hold the same rows
        splicing_index = h5_column(splicing["obs"], splicing["obs"].attrs["_index"])
        rna_index = h5_column(rna["obs"], rna["obs"].attrs["_index"])

        assert np.array_equal(splicing_index, rna_index), "splicing and expression rows differ"

        # Cell annotations, where the file has them
        extra = {key: h5_column(rna["obs"], key) for key in ("cell_ontology_class", "broad_cell_type", "mouse.id")
                 if key in rna["obs"]}

    # One row per cell or metacell
    table = pd.DataFrame({**{name: junction_reads[:, k] for k, name in enumerate(junctions)},
                          "event": atse_reads[:, 0],
                          "slain1": counts[:, 0],
                          "library": library,
                          **extra},
                         index=splicing_index)
    table["cp10k"] = 1e4 * table.slain1 / table.library
    return table


def easysci_cell_type_of(mdata_path: str) -> tuple:
    """The metacell names and EasySci cell types of the MuData's cell table."""
    obs = read_h5mu_element(mdata_path, "obs")
    return obs.index.astype(str), easysci_cell_types(obs["Main_cluster_name"])


# ----------------------------------------------------------------------------------------------------------------------
# annotation
# ----------------------------------------------------------------------------------------------------------------------

class Genome:
    """Bases of an indexed FASTA file (genome.fa with its .fai index)."""

    def __init__(self, fasta_path: str):
        """Opens the FASTA file and reads its index."""
        self.index = pd.read_csv(fasta_path + ".fai", sep="\t", header=None, index_col=0,
                                 names=["chrom", "length", "offset", "line_bases", "line_bytes"])
        self.handle = open(fasta_path, "rb")

    def sequence(self, chrom: str, first: int, last: int) -> str:
        """Bases first..last (1-based, inclusive), upper case."""
        entry = self.index.loc[chrom]
        bases = []
        for position in range(first - 1, last):
            self.handle.seek(int(entry.offset + (position // entry.line_bases) * entry.line_bytes
                                 + position % entry.line_bases))
            bases.append(self.handle.read(1).decode())
        return "".join(bases).upper()


def reverse_complement(sequence: str) -> str:
    """The reverse complement of a DNA sequence."""
    return sequence[::-1].translate(str.maketrans("ACGTN", "TGCAN"))


def read_candidate_table(candidates_dir: str, name: str) -> pd.DataFrame:
    """One table written by example_gene_candidates.py."""
    return pd.read_csv(os.path.join(candidates_dir, name), sep="\t")


def annotation(candidates_dir: str, gtf_path: str, fasta_path: str) -> pd.DataFrame:
    """s198_junction_annotation.tsv: every junction of every candidate's ATSE (the candidate first)."""
    # The candidate tables of example_gene_candidates.py
    top = read_candidate_table(candidates_dir, "top15.tsv")
    structure = read_candidate_table(candidates_dir, "event_structure.tsv").set_index("junction_id")
    allen = read_candidate_table(candidates_dir, "allen_check.tsv").set_index("gene")
    cassettes = read_candidate_table(candidates_dir, "cassette_exons.tsv").set_index("gene")
    genome = Genome(fasta_path)

    # Annotated exon ends, exon starts and introns (consecutive exons of one transcript) on the candidates' chromosomes
    chromosomes = {junction.split("_")[0] for junction in top.junction_id}
    exons = []
    with open(gtf_path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 9)
            if fields[2] != "exon" or fields[0] not in chromosomes:
                continue
            transcript = fields[8].split('transcript_id "')[1].split('"')[0]
            exons.append((fields[0], int(fields[3]), int(fields[4]), fields[6], transcript))
    exons = pd.DataFrame(exons, columns=["chr", "s", "e", "strand", "tid"]).sort_values(["tid", "s"])
    ends, starts = (set(zip(exons.chr, exons.strand, exons.e)),
                    set(zip(exons.chr, exons.strand, exons.s)))

    # An annotated intron runs from an exon's end to the next exon's start in the same transcript
    next_start = exons.groupby("tid").s.shift(-1)
    has_next = next_start.notna()
    introns = set(zip(exons.chr[has_next], exons.strand[has_next], exons.e[has_next],
                      next_start[has_next].astype(int)))

    # One row per junction of each candidate's ATSE: the candidate (skipping junction) first, then its siblings
    rows = []
    for rank, candidate in enumerate(top.itertuples(), 1):
        siblings = [junction for junction in str(structure.siblings[candidate.junction_id]).split(";") if junction]
        for role, junction in [("called (skipping)", candidate.junction_id)] + [("inclusion", s) for s in siblings]:
            chrom, start, end, strand = junction.rsplit("_", 3)
            start, end = int(start), int(end)

            # The intron's first and last two bases, read in the transcript's direction
            left, right = (genome.sequence(chrom, start + 1, start + 2),
                           genome.sequence(chrom, end - 1, end))
            motif = f"{left}-{right}" if strand == "+" else f"{reverse_complement(right)}-{reverse_complement(left)}"

            # Whether each end of the junction is an annotated exon boundary (donor = transcript 5' side)
            left_end, right_start = ((chrom, strand, start) in ends,
                                     (chrom, strand, end + 1) in starts)
            donor, acceptor = (left_end, right_start) if strand == "+" else (right_start, left_end)

            rows.append(dict(
                rank=rank,
                gene=candidate.gene_name,
                role=role,
                junction_id=junction,
                intron_nt=end - start,
                motif=motif,
                canonical=motif in CANONICAL_MOTIFS,
                donor_annotated=donor,
                acceptor_annotated=acceptor,
                ends_annotated={2: "both", 1: "one", 0: "none"}[int(donor) + int(acceptor)],
                transcript_uses_junction=(chrom, strand, start, end + 1) in introns,
                exon=cassettes.exon[candidate.gene_name],
                exon_gencode=cassettes.gencode[candidate.gene_name],
                allen_protocol_check=allen.allen[candidate.gene_name]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# gene_model
# ----------------------------------------------------------------------------------------------------------------------

def gtf_attribute(attributes: str, key: str):
    """The value of one attribute in a GTF attribute field, or None."""
    return (re.search(key + r' "?([^";]+)"?;', attributes) or [None, None])[1]


def gene_model(gtf_path: str) -> pd.DataFrame:
    """slain1_gene_model.tsv: the gene's protein-coding transcript records, exons numbered along the transcript."""
    gene = SETTINGS["gene"]
    features = ("transcript", "exon", "CDS", "UTR", "start_codon", "stop_codon")
    # The gene's records of protein-coding transcripts
    rows = []
    with open(gtf_path) as handle:
        for line in handle:
            if f'gene_name "{gene}";' not in line:
                continue
            fields = line.split("\t")
            attributes = fields[8]
            if fields[2] in features and gtf_attribute(attributes, "transcript_type") == "protein_coding":
                rows.append(dict(feature=fields[2],
                                 chrom=fields[0],
                                 start=int(fields[3]),
                                 end=int(fields[4]),
                                 strand=fields[6],
                                 transcript=gtf_attribute(attributes, "transcript_name"),
                                 transcript_id=gtf_attribute(attributes, "transcript_id"),
                                 exon_number=gtf_attribute(attributes, "exon_number"),
                                 tags=";".join(re.findall(r'tag "([^"]+)"', attributes))))
    table = pd.DataFrame(rows)

    # GENCODE vM19 has no exon_number attribute for this gene, so exons are numbered by start (the gene is on the +
    # strand, checked)
    assert (table.strand == "+").all()

    exon = table.feature == "exon"
    table.loc[exon, "exon_number"] = (table[exon].groupby("transcript").start.rank(method="first")
                                      .astype(int).astype(str))
    return table


# ----------------------------------------------------------------------------------------------------------------------
# trace
# ----------------------------------------------------------------------------------------------------------------------

def trace_rows(pseudobulk_dirs: dict, ds_dir: str, pair: str, junction: str, gene: str, siblings: list,
               atse: str) -> list:
    """Per read set, junction of the ATSE (the candidate first), sample (cell type and animal): reads, ATSE reads, PSI
    and SpliceVI's PSI of the cell type in the pair's DS table. pseudobulk_dirs: read set label -> its pair folders."""
    type_a, _ = pair.split("__vs__")
    ds = pd.read_csv(os.path.join(ds_dir, pair, "DS.csv.gz")).set_index("junction_id")   # SpliceVI's PSI per type

    rows = []
    for source, folder in pseudobulk_dirs.items():
        # The pair's pseudobulk counts, and each intron's ATSE (LeafCutter cluster) total per sample
        counts = read_leafcutter_counts(os.path.join(folder, pair, "leafcutter_counts.txt.gz"))
        atse_totals = counts.groupby(counts.index.str.split(":").str[3].values).transform("sum")

        for atse_junction in [junction] + siblings:
            intron = leafcutter_intron_name(atse_junction, atse)
            if intron not in counts.index:
                continue

            # One row per sample (cell type and animal)
            for sample in counts.columns:
                cell_type, mouse = sample.split("|", 1)
                reads, total = counts.loc[intron, sample], atse_totals.loc[intron, sample]
                rows.append(dict(
                    pair=pair,
                    junction_id=atse_junction,
                    candidate=atse_junction == junction,
                    gene_name=gene,
                    source=source,
                    cell_type=cell_type,
                    mouse=mouse,
                    reads=reads,
                    event_reads=total,
                    psi=reads / total if total > 0 else np.nan,
                    splicevi_psi=(ds.loc[atse_junction, "est_prob1" if cell_type == type_a else "est_prob2"]
                                  if atse_junction in ds.index else np.nan)))
    return rows


def atse_siblings(structure: pd.DataFrame, junction: str) -> list:
    """The other junctions of a candidate's ATSE (event_structure.tsv, column siblings)."""
    return [other for other in str(structure.siblings[junction]).split(";") if other]


def traces(candidates_dir: str, pseudobulk_dirs: dict, ds_dir: str) -> tuple:
    """trace.tsv (every candidate in its pair, with its rank) and slain1_trace4.tsv (the skipping junction of Slain1
    in every pair where it passes the candidate rule)."""
    top = pd.read_csv(os.path.join(candidates_dir, "top15.tsv"), sep="\t")
    structure = pd.read_csv(os.path.join(candidates_dir, "event_structure.tsv"), sep="\t").set_index("junction_id")

    # Every candidate in the pair it was chosen in
    rows = []
    for index, candidate in top.iterrows():
        for row in trace_rows(pseudobulk_dirs, ds_dir, candidate.pair, candidate.junction_id, candidate.gene_name,
                              atse_siblings(structure, candidate.junction_id),
                              structure.event_id[candidate.junction_id]):
            rows.append(dict(rank=int(index) + 1, **row))
    all_candidates = pd.DataFrame(rows)

    # Slain1's skipping junction in every pair where it passes the rule
    passing = pd.read_csv(os.path.join(candidates_dir, "passing_rows.tsv.gz"), sep="\t")
    junction = SETTINGS["junctions"]["skipping"]
    pairs = list(passing[passing.junction_id == junction].pair)
    rows = []
    for pair in pairs:
        rows += trace_rows(pseudobulk_dirs, ds_dir, pair, junction, SETTINGS["gene"],
                           atse_siblings(structure, junction), structure.event_id[junction])
    slain1 = pd.DataFrame(rows)
    log(TAG, f"Slain1 trace: {len(pairs)} pairs")

    # Check: in the pair the candidate table has, the two traces agree
    own = all_candidates[all_candidates.gene_name == SETTINGS["gene"]].drop(columns=["rank"]).reset_index(drop=True)
    same_pair = slain1[slain1.pair == own.pair.iloc[0]].reset_index(drop=True)
    pd.testing.assert_frame_equal(own[same_pair.columns], same_pair, check_dtype=False)
    return all_candidates, slain1


# ----------------------------------------------------------------------------------------------------------------------
# allen_groups, expression, specificity
# ----------------------------------------------------------------------------------------------------------------------

def allen_group_psi(allen_mdata: str) -> pd.DataFrame:
    """slain1_allen_groups_v2.tsv: per AB group, the skipping junction's raw PSI over all cells."""
    junction = SETTINGS["junctions"]["skipping"]

    # Every AB cell's skipping-junction reads and ATSE reads, with its cluster, animal and broad cell type
    with h5py.File(allen_mdata, "r") as handle:
        splicing = handle["mod/splicing"]
        column = int(np.flatnonzero(h5_column(splicing["var"], "junction_id") == junction)[0])
        clusters = h5_column(splicing["obs"], "cell_ontology_class")
        mouse, broad = (h5_column(splicing["obs"], "mouse.id"),
                        h5_column(splicing["obs"], "broad_cell_type"))
        skip = csr_columns(splicing["layers"]["cell_by_junction_matrix"], [column])[0][:, 0]
        event = csr_columns(splicing["layers"]["cell_by_cluster_matrix"], [column])[0][:, 0]
    cells = pd.DataFrame(dict(cluster=clusters, mouse=mouse, skip=skip, event=event,
                              group=allen_groups(clusters, broad)))

    # Reads pooled per group, in the order of the settings
    rows = []
    for name in SETTINGS["allen_groups"]:
        group = cells[cells.group == name]
        rows.append(dict(
            group=name,
            clusters=";".join(sorted(group.cluster[group.event > 0].unique())),
            cells=len(group),
            cells_with_reads=int((group.event > 0).sum()),
            skip_reads=int(group.skip.sum()),
            event_reads=int(group.event.sum()),
            mice_with_reads=group.mouse[group.event > 0].nunique(),
            raw_skip_psi=group.skip.sum() / group.event.sum() if group.event.sum() else np.nan))
    return pd.DataFrame(rows)


def easysci_expression(mdata_path: str) -> pd.DataFrame:
    """slain1_expr_easysci.tsv: the gene's counts per 10,000 per EasySci training metacell of the cell types studied
    (counts from the raw layer)."""
    gene = SETTINGS["gene"]
    with h5py.File(mdata_path, "r") as handle:
        rna = handle["mod/rna"]
        column = int(np.flatnonzero(h5_column(rna["var"], "gene_name") == gene)[0])
        counts, library = csr_columns(rna["layers"]["raw"], [column])

    names, cell_types = easysci_cell_type_of(mdata_path)
    easysci = pd.DataFrame(dict(unit=names, cell_type=cell_types, counts=counts[:, 0], library=library))
    easysci["cp10k"] = 1e4 * easysci.counts / easysci.library
    return easysci[easysci.cell_type.isin(CELL_TYPES)]


def allen_expression(allen_mdata: str) -> pd.DataFrame:
    """slain1_expr_allen.tsv: the gene's counts per 10,000 per AB cell of the five groups (counts from X)."""
    gene = SETTINGS["gene"]
    with h5py.File(allen_mdata, "r") as handle:
        rna = handle["mod/rna"]
        column = int(np.flatnonzero(h5_column(rna["var"], "gene_name") == gene)[0])
        counts, library = csr_columns(rna["X"], [column])
        clusters, broad = (h5_column(rna["obs"], "cell_ontology_class"),
                           h5_column(rna["obs"], "broad_cell_type"))
        mouse = h5_column(rna["obs"], "mouse.id")

    allen = pd.DataFrame(dict(cluster=clusters,
                              broad=broad,
                              mouse=mouse,
                              counts=counts[:, 0],
                              library=library,
                              group=allen_groups(clusters, broad)))
    allen = allen[allen.group != ""].copy()
    allen["cp10k"] = 1e4 * allen.counts / allen.library
    return allen


def expression_summary(easysci: pd.DataFrame, allen: pd.DataFrame) -> pd.DataFrame:
    """slain1_expr_summary.tsv: counts per 10,000 summarized by group in both atlases (the original dataset labels)."""
    both = pd.concat([easysci.assign(dataset="EasySci training metacells", group=easysci.cell_type),
                      allen.assign(dataset="Allen, all cells")])
    return both.groupby(["dataset", "group"]).cp10k.agg(
        units="size",
        median="median",
        mean="mean",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
        share_nonzero=lambda x: (x > 0).mean()).reset_index()


def de_ds_rows(de_dir: str, ds_dir: str) -> pd.DataFrame:
    """slain1_de.tsv: per pair of a neuron type with oligodendrocytes or astrocytes, SpliceVI's DE of the gene and DS
    of its skipping junction."""
    gene, junction = SETTINGS["gene"], SETTINGS["junctions"]["skipping"]
    neurons = [cell_type for cell_type in CELL_TYPES if cell_type.endswith("_neurons") or cell_type == "Interneurons"]
    glia_types = set(SETTINGS["glia_for_de"])

    rows = []
    for pair in sorted(pair for pair in os.listdir(de_dir) if "__vs__" in pair):   # pair folders, not run_info.json
        # Only pairs of one neuron type with one of the glial types
        type_a, type_b = pair.split("__vs__")
        glia = glia_types & {type_a, type_b}
        if len(glia) != 1 or not ({type_a, type_b} - glia) <= set(neurons):
            continue

        # SpliceVI's DE of the gene (expected FDR 0.05 over all genes of the pair)
        de = pd.read_csv(os.path.join(de_dir, pair, "DE.csv.gz"))
        de["called"] = significant_at_fdr(de.proba_de, FDR)
        gene_row = de[de.gene_name == gene].iloc[0]

        # SpliceVI's DS of the skipping junction (expected FDR 0.05, with read support)
        ds = pd.read_csv(os.path.join(ds_dir, pair, "DS.csv.gz"))
        ds["called"] = (np.asarray(significant_at_fdr(ds.proba_ds, FDR))
                        & (np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= MIN_SUPPORT))
        junction_row = ds[ds.junction_id.astype(str) == junction]
        found = len(junction_row) > 0

        rows.append(dict(
            pair=pair,
            glia=list(glia)[0],
            de_proba=gene_row.proba_de,
            de_lfc_mean=gene_row.lfc_mean,
            de_called=bool(gene_row.called),
            de_mean1=gene_row.raw_normalized_mean1,
            de_mean2=gene_row.raw_normalized_mean2,
            de_nonzero1=gene_row.non_zeros_proportion1,
            de_nonzero2=gene_row.non_zeros_proportion2,
            ds_called=bool(junction_row.called.iloc[0]) if found else False,
            ds_dpsi=float((junction_row.est_prob1 - junction_row.est_prob2).iloc[0]) if found else np.nan))
    return pd.DataFrame(rows)


def expression(arguments) -> dict:
    """Slain1 counts per 10,000 by group, and SpliceVI's DE of Slain1 and DS of its skipping junction per pair."""
    easysci = easysci_expression(arguments.mdata)
    allen = allen_expression(arguments.allen_mdata)
    return {"slain1_expr_easysci.tsv": easysci,
            "slain1_expr_allen.tsv": allen,
            "slain1_expr_summary.tsv": expression_summary(easysci, allen),
            "slain1_de.tsv": de_ds_rows(arguments.de_dir, arguments.ds_dir)}


def specificity_samples(arguments, out_dir: str) -> pd.DataFrame:
    """The EasySci training metacells of the cell types studied and the AB cells of the five groups, with the ATSE's
    reads and the gene's expression, checked against slain1_allen_groups_v2.tsv."""
    # EasySci training metacells of the cell types studied
    easysci = read_atse_and_gene(arguments.mdata, "raw")
    names, cell_types = easysci_cell_type_of(arguments.mdata)

    assert np.array_equal(names, easysci.index)

    easysci["group"] = cell_types
    easysci = easysci[easysci.group.isin(CELL_TYPES)].assign(dataset="EasySci training metacells")

    # AB cells of the five groups
    allen = read_atse_and_gene(arguments.allen_mdata, "X")
    allen["group"] = allen_groups(allen.cell_ontology_class.values, allen.broad_cell_type.values)
    allen = allen[allen.group != ""].assign(dataset="Allen, all cells")

    # Check: the skipping and ATSE reads per AB group are those of slain1_allen_groups_v2.tsv
    groups = pd.read_csv(os.path.join(out_dir, "slain1_allen_groups_v2.tsv"), sep="\t").set_index("group")
    for name, cells in allen.groupby("group"):
        assert int(cells.skipping.sum()) == groups.skip_reads[name]
        assert int(cells.event.sum()) == groups.event_reads[name]

    return pd.concat([easysci, allen])


def pooled_psi_table(both: pd.DataFrame) -> pd.DataFrame:
    """slain1_junction_psi.tsv: reads of the three junctions pooled per group, their PSI and the group's expression."""
    junctions = SETTINGS["junctions"]
    grouped = both.groupby(["dataset", "group"])
    pooled = grouped.agg(units=("event", "size"),
                         units_with_reads=("event", lambda x: int((x > 0).sum())),
                         event_reads=("event", "sum"),
                         **{f"{name}_reads": (name, "sum") for name in junctions}).reset_index()

    # PSI of each junction, and the upstream inclusion junction's share of the inclusion reads
    for name in junctions:
        pooled[f"psi_{name}"] = pooled[f"{name}_reads"] / pooled.event_reads
    pooled["upstream_share_of_inclusion"] = pooled.inclusion_upstream_reads / (pooled.inclusion_upstream_reads
                                                                               + pooled.inclusion_downstream_reads)

    # The group's expression
    pooled["median_cp10k"] = grouped.cp10k.median().values
    pooled["mean_cp10k"] = grouped.cp10k.mean().values
    return pooled


def psi_vs_expression_rows(both: pd.DataFrame) -> tuple:
    """slain1_psi_vs_expr.tsv and slain1_psi_by_expr_tertile.tsv: within each group, over samples with enough ATSE
    reads, the skipping PSI against expression, and the pooled skipping PSI by expression tertile."""
    min_reads = SETTINGS["min_atse_reads_per_sample"]
    rows, tertile_rows = [], []
    for (dataset, group), samples in both.groupby(["dataset", "group"]):
        samples = samples[samples.event >= min_reads]
        psi = samples.skipping / samples.event
        row = dict(dataset=dataset,
                   group=group,
                   units_min_reads=len(samples),
                   min_event_reads=min_reads,
                   pooled_psi=samples.skipping.sum() / samples.event.sum() if len(samples) else np.nan,
                   psi_sd=psi.std() if len(samples) > 1 else np.nan)

        # Rank correlations of the skipping PSI with expression and with the ATSE reads (enough samples only)
        if len(samples) >= 10 and psi.nunique() > 1 and samples.cp10k.nunique() > 1:
            rho = spearmanr(psi, samples.cp10k)
            row.update(spearman_psi_cp10k=rho[0], p=rho[1])
            rho = spearmanr(psi, samples.event)
            row.update(spearman_psi_event_reads=rho[0], p_event=rho[1])
        rows.append(row)

        # Pooled skipping PSI within expression tertiles
        if len(samples) >= 30:
            tertile = pd.qcut(samples.cp10k.rank(method="first"), 3, labels=["low", "middle", "high"])
            for label, part in samples.groupby(tertile, observed=True):
                tertile_rows.append(dict(dataset=dataset,
                                         group=group,
                                         tertile=label,
                                         units=len(part),
                                         median_cp10k=part.cp10k.median(),
                                         pooled_psi=part.skipping.sum() / part.event.sum()))
    return pd.DataFrame(rows), pd.DataFrame(tertile_rows)


def pair_junction_reads(path: str, intron_of: dict) -> dict:
    """{cell type: (reads of each of the three junctions, summed over its animals)} in one pair's pseudobulk."""
    junctions = SETTINGS["junctions"]

    # The ATSE's rows of the pair's counts, named chrom:start:end
    counts = pd.read_csv(path, sep=" ", index_col=0)
    counts = counts[counts.index.str.contains(SETTINGS["atse"])]
    counts.index = [":".join(intron.split(":")[:3]) for intron in counts.index]

    # Each cell type's reads of the three junctions, summed over its animals
    by_type = {}
    for cell_type in {sample.split("|")[0] for sample in counts.columns}:
        of_type = counts[[sample for sample in counts.columns if sample.split("|")[0] == cell_type]]
        by_type[cell_type] = tuple(int(of_type.loc[intron_of[name]].sum()) if intron_of[name] in of_type.index else 0
                                   for name in junctions)
    return by_type


def easysci_pseudobulk_reads(arguments) -> pd.DataFrame:
    """slain1_easysci_pseudobulk_junction_psi.tsv: the EasySci pseudobulk of every pair, reads of the three junctions
    per cell type. A cell type's reads can differ by a read between pairs (unseen nuclei), so the pair with the most
    reads is kept and the range is reported."""
    intron_of = {name: junction.replace("_", ":")[:-2] for name, junction in SETTINGS["junctions"].items()}
    pairs = sorted(x for x in os.listdir(arguments.training_pseudobulk_dir) if "__vs__" in x)

    # Every pair's reads per read set and cell type
    reads = {}
    for _, label, option in READ_SETS:
        for pair in pairs:
            path = os.path.join(getattr(arguments, option), pair, "leafcutter_counts.txt.gz")
            if not os.path.exists(path):
                continue
            for cell_type, values in pair_junction_reads(path, intron_of).items():
                reads.setdefault((label, cell_type), []).append(values)

    # Per read set and cell type: the pair with the most reads, and the range of the skipping share over pairs
    pseudobulk = []
    for (folder, cell_type), values in sorted(reads.items()):
        values = np.array(values)
        best = values[np.argmax(values.sum(1))]
        skip_share = values[:, 0] / np.maximum(values.sum(1), 1)
        pseudobulk.append(dict(source=folder,
                               cell_type=cell_type,
                               pairs=len(values),
                               skip=best[0],
                               inc_up=best[1],
                               inc_down=best[2],
                               total=best.sum(),
                               psi_skip=best[0] / best.sum() if best.sum() else np.nan,
                               total_min_over_pairs=values.sum(1).min(),
                               psi_skip_range=f"{skip_share.min():.3f}-{skip_share.max():.3f}"))
    return pd.DataFrame(pseudobulk)


def specificity(arguments, out_dir: str) -> dict:
    """Pooled PSI of the three junctions by group, skipping PSI against expression, and the EasySci pseudobulk reads."""
    both = specificity_samples(arguments, out_dir)
    psi_vs_expression, by_tertile = psi_vs_expression_rows(both)
    return {"slain1_junction_psi.tsv": pooled_psi_table(both),
            "slain1_psi_vs_expr.tsv": psi_vs_expression,
            "slain1_psi_by_expr_tertile.tsv": by_tertile,
            "slain1_easysci_pseudobulk_junction_psi.tsv": easysci_pseudobulk_reads(arguments)}


# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line options."""
    paths = load_config()["paths"]["data"]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["annotation", "gene_model", "trace", "allen_groups", "expression",
                                         "specificity"])
    parser.add_argument("--candidates_dir", help="annotation, trace: the outputs of example_gene_candidates.py")
    parser.add_argument("--training_pseudobulk_dir", help="trace, specificity: the pair folders of the training nuclei")
    parser.add_argument("--unseen_pseudobulk_dir", help="trace, specificity: the pair folders of the unseen nuclei")
    parser.add_argument("--ds_dir", help="trace, expression: the SpliceVI DS run (DM posterior sample)")
    parser.add_argument("--de_dir", help="expression: the SpliceVI DE run (ZINB expected)")
    parser.add_argument("--mdata", help="expression, specificity: EasySci training nuclei")
    parser.add_argument("--allen_mdata", help="allen_groups, expression, specificity: the AB MuData with every cell")
    parser.add_argument("--gtf", default=paths["genome_gtf"])
    parser.add_argument("--fasta", default=paths["genome_fasta"])
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"annotation": ["candidates_dir"],
              "gene_model": [],
              "trace": ["candidates_dir", "training_pseudobulk_dir", "unseen_pseudobulk_dir", "ds_dir"],
              "allen_groups": ["allen_mdata"],
              "expression": ["mdata", "allen_mdata", "ds_dir", "de_dir"],
              "specificity": ["mdata", "allen_mdata", "training_pseudobulk_dir", "unseen_pseudobulk_dir"]}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)
    write_run_record(out, vars(arguments), file_name=f"run_info_slain1_{arguments.step}.json", settings=SETTINGS)

    def write(table: pd.DataFrame, name: str) -> None:
        """Writes one table to the output folder."""
        table.to_csv(os.path.join(out, name), sep="\t", index=False)

    # One step, each writing its tables under the original file names
    if arguments.step == "annotation":
        write(annotation(arguments.candidates_dir, arguments.gtf, arguments.fasta), "s198_junction_annotation.tsv")
    elif arguments.step == "gene_model":
        write(gene_model(arguments.gtf), "slain1_gene_model.tsv")
    elif arguments.step == "trace":
        pseudobulk_dirs = {source: getattr(arguments, option) for source, _, option in READ_SETS}
        all_candidates, slain1 = traces(arguments.candidates_dir, pseudobulk_dirs, arguments.ds_dir)
        write(all_candidates, "trace.tsv")
        write(slain1, "slain1_trace4.tsv")
    elif arguments.step == "allen_groups":
        write(allen_group_psi(arguments.allen_mdata), "slain1_allen_groups_v2.tsv")
    else:
        tables = expression(arguments) if arguments.step == "expression" else specificity(arguments, out)
        for name, table in tables.items():
            write(table, name)
    log(TAG, f"{arguments.step} done")


if __name__ == "__main__":
    main()

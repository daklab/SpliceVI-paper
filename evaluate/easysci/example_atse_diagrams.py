#!/usr/bin/env python3
"""The drawings of the examples' ATSEs (Figure 4f and the examples of the EasySci validation supplementary figure, from
figure4_tables.py, and the Slain1 supplementary figure, from slain1_figure.py): for every example junction, the
junctions of its ATSE in the EasySci junction catalog and the exons they join, from the GENCODE vM19 annotation.

A junction "chrom_A_B_strand" joins the exon whose last base is A to the exon whose first base is B + 1. An exon is
named by its number in the transcript with the most exons that has it (protein-coding transcripts first, the name
marked with * when none is protein-coding). A junction end that no annotated exon matches is drawn as a block reaching
60 nt beyond it, named by its coordinate. The exons are listed in transcript order, and the alternative exons are
those fewer junctions reach.

Output (--out): a JSON {junction_id: {gene, strand, atse, exons: [[index, start, end, length, name]], arcs: [[from
exon, to exon, junction_id]], alternative: [exon indices]}}, read by the figures.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/easysci/example_atse_diagrams.py --example_trace <figure4_tables.py example_trace.tsv> \\
        --mdata <EasySci training nuclei .h5mu> --out <example_atse_diagrams.json>
    (for the Slain1 figure: --example_trace <slain1_figure.py slain1_trace4.tsv> --out <slain1_atse_diagram.json>)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.config import load_config
from common.messages import log

TAG = "EXAMPLE ATSE DIAGRAMS"
UNANNOTATED_LENGTH = 60   # nt drawn for a junction end no annotated exon matches


def annotated_exons(gtf_path: str, genes) -> pd.DataFrame:
    """The exons of the given genes: gene, transcript, transcript type, start, end and strand, with the exon's number
    in its transcript (in transcript direction) and the transcript's number of exons."""
    # The exon records of the given genes
    rows = []
    with open(gtf_path) as handle:
        for line in handle:
            fields = line.split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            attributes = fields[8]
            gene = attributes.split('gene_name "')[1].split('"')[0]
            if gene not in genes:
                continue
            rows.append(dict(gene=gene,
                             transcript=attributes.split('transcript_name "')[1].split('"')[0],
                             transcript_type=attributes.split('transcript_type "')[1].split('"')[0],
                             start=int(fields[3]),
                             end=int(fields[4]),
                             strand=fields[6]))
    exons = pd.DataFrame(rows)

    # Each exon's number along its transcript (by start on the + strand, from the end on the - strand), and the
    # transcript's number of exons
    plus_strand = exons.groupby("transcript").strand.first().eq("+")
    exons["rank"] = exons.groupby("transcript").start.transform(
        lambda starts: starts.rank(ascending=plus_strand[starts.name])).astype(int)
    exons["n"] = exons.groupby("transcript").start.transform("size")
    return exons


def matching_exon(gene_exons: pd.DataFrame, position: int, side: str):
    """The exon ending (side "end") or starting (side "start") at position, as (first base, last base, name), or None.
    The block spans every annotated exon with that end, and the name is the exon's number in the transcript with
    the most exons that has it."""
    matches = gene_exons[gene_exons[side] == position]
    if not len(matches):
        return None

    # The name: the exon's number in the transcript with the most exons (protein-coding transcripts first)
    protein_coding = matches[matches.transcript_type == "protein_coding"]
    candidates = protein_coding if len(protein_coding) else matches
    longest = candidates.sort_values("n", ascending=False).iloc[0]   # the original (default) sort

    # The block spans every annotated exon with that end
    if side == "end":
        first, last = int(matches.start.min()), int(position)
    else:
        first, last = int(position), int(matches.end.max())
    return first, last, f"exon {int(longest['rank'])}" + ("" if len(protein_coding) else "*")


def atse_drawing(junction: str, gene: str, splicing_var: pd.DataFrame, exons: pd.DataFrame) -> dict:
    """The drawing of the ATSE of one example junction."""
    # The junction's ATSE, the gene's exons and its strand
    atse = splicing_var[splicing_var.junction_id == junction].event_id.iloc[0]
    gene_exons = exons[exons.gene == gene]
    strand = gene_exons.strand.iloc[0]

    # Each junction of the ATSE joins two exon blocks
    names, arcs = {}, []
    for atse_junction in splicing_var[splicing_var.event_id == atse].junction_id:
        _, start, end, _ = atse_junction.rsplit("_", 3)
        start, end = int(start), int(end)

        # The exon before and after the junction, or a block of fixed length where none is annotated
        upstream = (matching_exon(gene_exons, start, "end")
                    or (start - UNANNOTATED_LENGTH, start, f"{start:,}"))
        downstream = (matching_exon(gene_exons, end + 1, "start")
                      or (end + 1, end + 1 + UNANNOTATED_LENGTH, f"{end + 1:,}"))
        for block in (upstream, downstream):
            names.setdefault(block[:2], block[2])
        arcs.append([upstream[:2], downstream[:2], atse_junction])

    # Blocks in transcript direction, arcs as block indices from the 5' to the 3' block
    blocks = sorted(names, key=lambda block: block[0], reverse=(strand == "-"))
    index = {block: number for number, block in enumerate(blocks)}
    arcs = [[index[upstream], index[downstream], junction_id] if strand == "+"
            else [index[downstream], index[upstream], junction_id] for upstream, downstream, junction_id in arcs]

    # The alternative exons: those fewer junctions reach (all inner exons when every exon is reached equally)
    reached = np.bincount([block for arc in arcs for block in arc[:2]], minlength=len(blocks))
    alternative = ([number for number in range(len(blocks)) if reached[number] < reached.max()]
                   or list(range(1, len(blocks) - 1)))
    return dict(gene=gene,
                strand=strand,
                atse=atse,
                exons=[[number, block[0], block[1], block[1] - block[0] + 1, names[block]]
                       for number, block in enumerate(blocks)],
                arcs=arcs,
                alternative=alternative)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--example_trace", required=True,
                        help="example_trace.tsv of figure4_tables.py, or slain1_trace4.tsv of slain1_figure.py")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (the junction catalog)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gtf", default=load_config()["paths"]["data"]["genome_gtf"])
    return parser.parse_args()


def main():
    """Writes the drawings of every example junction."""
    arguments = parse_arguments()

    # The example junctions, the junction catalog and the genes' annotated exons
    trace = pd.read_csv(arguments.example_trace, sep="\t")
    splicing_var = read_h5mu_element(arguments.mdata, "mod/splicing/var")[["junction_id", "event_id"]].astype(str)
    exons = annotated_exons(arguments.gtf, set(trace.gene_name))

    # One drawing per example junction, in the order of the trace
    drawings = {}
    for junction in dict.fromkeys(trace.junction_id):
        gene = trace[trace.junction_id == junction].gene_name.iloc[0]
        drawings[junction] = atse_drawing(junction, gene, splicing_var, exons)
        log(TAG, f"{junction} ({gene}): {len(drawings[junction]['exons'])} exons, alternative "
                 f"{drawings[junction]['alternative']}")

    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    with open(arguments.out, "w") as handle:
        json.dump(drawings, handle, indent=1)


if __name__ == "__main__":
    main()

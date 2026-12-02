#!/usr/bin/env python3
"""Pseudobulk inputs for every pair of cell types (A vs B), from the per-cell-type pseudobulk of build_pseudobulk.py.

Only animals present in both cell types are used, so the design is paired: each animal gives one sample of A and one of
B. Samples are named "<cell type>|<animal>".

Outputs, per pair <out_dir>/<A>__vs__<B>/:
    gene_counts.tsv.gz          genes x samples (gene_id, gene_name, then the samples of A and of B)
    leafcutter_counts.txt.gz    junctions with reads in either cell type x samples, LeafCutter's format (missing = 0),
                                written when both cell types have LeafCutter counts
    samples.tsv                 sample, mouse, cell_type, condition, sex, replicate
Next: run_deseq2.R (design ~ mouse + cell_type) and run_leafcutter.sh (mouse as confounder).

Usage:
    python evaluate/pseudobulk/build_cell_type_pairs.py --pseudobulk_dir <dir> --out_dir <dir> --cell_types A B C ...
"""
import argparse
import itertools
import os

import pandas as pd

from common.leafcutter import read_leafcutter_counts, write_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record

TAG = "CELL TYPE PAIRS"


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pseudobulk_dir", required=True, help="output folder of build_pseudobulk.py")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cell_types", nargs="+", required=True, help="every pair of these, in this order")
    arguments = parser.parse_args()
    return arguments


def main():
    """Write the pair folders for every pair of the cell types."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_build_cell_type_pairs.json")

    for type_a, type_b in itertools.combinations(arguments.cell_types, 2):
        folder_a, folder_b = (os.path.join(arguments.pseudobulk_dir, t) for t in (type_a, type_b))

        # Animals with samples of both cell types
        samples_a = pd.read_csv(os.path.join(folder_a, "samples.tsv"), sep="\t")
        samples_b = pd.read_csv(os.path.join(folder_b, "samples.tsv"), sep="\t")
        animals = sorted(set(samples_a.mouse) & set(samples_b.mouse))

        # Gene counts: the A samples, then the B samples
        genes_a = pd.read_csv(os.path.join(folder_a, "gene_counts.tsv.gz"), sep="\t")
        genes_b = pd.read_csv(os.path.join(folder_b, "gene_counts.tsv.gz"), sep="\t")
        genes = genes_a[["gene_id", "gene_name"]].copy()
        for animal in animals:
            genes[f"{type_a}|{animal}"] = genes_a[animal].values
        for animal in animals:
            genes[f"{type_b}|{animal}"] = genes_b[animal].values

        # Junction counts, when both cell types have them (junctions missing from one cell type count 0 there)
        paths = [os.path.join(folder, "leafcutter_counts.txt.gz") for folder in (folder_a, folder_b)]
        has_junctions = all(os.path.exists(path) for path in paths)
        if has_junctions:
            junctions_a = read_leafcutter_counts(paths[0])[animals].add_prefix(f"{type_a}|")
            junctions_b = read_leafcutter_counts(paths[1])[animals].add_prefix(f"{type_b}|")
            junctions = junctions_a.join(junctions_b, how="outer").fillna(0).astype(int)

        # Sample table
        samples = pd.concat([samples_a.set_index("mouse").loc[animals].assign(cell_type=type_a),
                             samples_b.set_index("mouse").loc[animals].assign(cell_type=type_b)]).reset_index()
        samples.insert(0, "sample", samples.cell_type + "|" + samples.mouse)

        # Write the pair folder
        out = os.path.join(arguments.out_dir, f"{type_a}__vs__{type_b}")
        os.makedirs(out, exist_ok=True)
        genes.to_csv(os.path.join(out, "gene_counts.tsv.gz"), sep="\t", index=False)
        if has_junctions:
            write_leafcutter_counts(os.path.join(out, "leafcutter_counts.txt.gz"), junctions.columns, junctions.index,
                                    junctions.values)
        samples[["sample", "mouse", "cell_type", "condition", "sex", "replicate"]].to_csv(
            os.path.join(out, "samples.tsv"), sep="\t", index=False)

        junction_note = f", {len(junctions)} junctions" if has_junctions else ""
        log(TAG, f"{type_a} vs {type_b}: {len(animals)} paired animals{junction_note}")


if __name__ == "__main__":
    main()

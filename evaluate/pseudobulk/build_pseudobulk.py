#!/usr/bin/env python3
"""Pseudobulk counts per cell type and animal: for every cell type, each animal's raw counts summed over its metacells.
These are the inputs of the pseudobulk tests (DESeq2 for genes, LeafCutter for junctions), with animals as replicates.

The input is a MuData of metacells with one animal each: EasySci (obs "animal" = mouse) or the downsampled AB data
(obs "animal" = donor group). Genes are summed from the rna layer "raw", junctions from the splicing layer
"cell_by_junction_matrix". LeafCutter clusters are SpliceVI's ATSEs (splicing var "event_id"), so both methods test the
same junction groups. An animal is kept in a cell type with at least --min_metacells metacells and --min_nuclei nuclei
of it, and a cell type is written when at least --min_animals animals are kept.

Outputs, per cell type <out_dir>/<cell type>/:
    gene_counts.tsv.gz          genes x animals, raw counts, with gene_id and gene_name columns
    leafcutter_counts.txt.gz    junctions with reads x animals, in LeafCutter's format (common.leafcutter)
    samples.tsv                 animal ("mouse"), condition, sex, replicate, metacells ("n_units"), nuclei, library size
and <out_dir>/pseudobulk_summary.tsv.

Usage:
    python evaluate/pseudobulk/build_pseudobulk.py --mdata <metacells.h5mu> --out_dir <dir> --min_nuclei <n>
    (the original minimums: config/settings.yaml, evaluation.pseudobulk)
"""
import argparse
import os

import mudata as mu
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.celltypes import set_easysci_cell_types
from common.config import setting
from common.leafcutter import leafcutter_intron_names, safe_name, write_leafcutter_counts
from common.messages import log
from common.run_records import write_run_record

TAG = "PSEUDOBULK"


def animal_annotations(obs: pd.DataFrame) -> pd.DataFrame:
    """One row per animal: condition, sex and replicate ("rep<id>")."""
    annotations = (obs[["animal", "Type", "Sex", "Replicate_ID"]]
                   .astype(str)
                   .drop_duplicates()
                   .set_index("animal")
                   .rename(columns={"Type": "condition", "Sex": "sex", "Replicate_ID": "replicate"}))
    annotations["replicate"] = "rep" + annotations["replicate"]
    return annotations


def sum_per_animal(metacells, animal_of, nuclei_of, gene_counts, junction_counts, min_metacells: int, min_nuclei: int):
    """Each kept animal's gene and junction counts summed over its metacells of one cell type. Returns the animals,
    the genes x animals and junctions x animals matrices, and one row per animal (metacells and nuclei)."""
    animals, gene_columns, junction_columns, animal_rows = [], [], [], []
    for animal in sorted(set(animal_of[metacells])):
        # The animal's metacells of this cell type, kept if there are enough metacells and nuclei
        rows = metacells[animal_of[metacells] == animal]
        n_nuclei = int(nuclei_of[rows].sum())
        if len(rows) < min_metacells or n_nuclei < min_nuclei:
            continue

        # Its counts summed over those metacells
        animals.append(animal)
        gene_columns.append(np.asarray(gene_counts[rows].sum(axis=0)).ravel())
        junction_columns.append(np.asarray(junction_counts[rows].sum(axis=0)).ravel())
        animal_rows.append(dict(mouse=animal, n_units=len(rows), n_nuclei=n_nuclei))

    if not animals:
        return animals, None, None, animal_rows

    # Animals as columns
    genes = np.column_stack(gene_columns).astype(np.int64)
    junctions = np.column_stack(junction_columns).astype(np.int64)
    return animals, genes, junctions, animal_rows


def write_cell_type(out, animals, genes, junctions, animal_rows, gene_var, intron_names, annotations) -> pd.DataFrame:
    """Write one cell type's three files. Returns its sample table."""
    os.makedirs(out, exist_ok=True)

    # Genes x animals
    gene_table = pd.DataFrame(genes, columns=animals)
    gene_table.insert(0, "gene_name", gene_var["gene_name"].astype(str).values)
    gene_table.insert(0, "gene_id", gene_var["gene_id"].astype(str).values)
    gene_table.to_csv(os.path.join(out, "gene_counts.tsv.gz"), sep="\t", index=False)

    # Junctions with reads x animals
    with_reads = junctions.sum(1) > 0
    write_leafcutter_counts(os.path.join(out, "leafcutter_counts.txt.gz"), animals, intron_names[with_reads],
                            junctions[with_reads])

    # Sample table
    samples = pd.DataFrame(animal_rows).set_index("mouse").join(annotations)
    samples["library_size"] = genes.sum(0)
    samples["junction_reads"] = junctions.sum(0)
    samples.reset_index().to_csv(os.path.join(out, "samples.tsv"), sep="\t", index=False)
    return samples


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mdata", required=True, help="MuData of metacells (.h5mu)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_metacells", type=int, default=setting("evaluation.pseudobulk.min_metacells"),
                        help="metacells an animal needs in a cell type")
    parser.add_argument("--min_nuclei", type=int, required=True, help="nuclei an animal needs in a cell type")
    parser.add_argument("--min_animals", type=int, default=setting("evaluation.pseudobulk.min_animals"))
    arguments = parser.parse_args()
    return arguments


def main():
    """Sum the counts per cell type and animal and write the pseudobulk files."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_build_pseudobulk.json")

    mdata = mu.read_h5mu(arguments.mdata)
    set_easysci_cell_types(mdata)

    # Per-metacell labels and counts
    obs = mdata.obs
    cell_type_of = obs["broad_cell_type"].astype(str).values
    animal_of = obs["animal"].astype(str).values
    nuclei_of = obs["n_cells"].values
    gene_counts = sp.csr_matrix(mdata["rna"].layers["raw"])
    junction_counts = sp.csr_matrix(mdata["splicing"].layers["cell_by_junction_matrix"])
    intron_names = np.array(leafcutter_intron_names(mdata["splicing"].var))
    annotations = animal_annotations(obs)

    # Per cell type: sum per animal, keep cell types with enough animals, write the files
    summary = []
    for cell_type in sorted(set(cell_type_of)):
        metacells = np.flatnonzero(cell_type_of == cell_type)
        animals, genes, junctions, animal_rows = sum_per_animal(metacells, animal_of, nuclei_of, gene_counts,
                                                                junction_counts, arguments.min_metacells,
                                                                arguments.min_nuclei)
        if len(animals) < arguments.min_animals:
            continue

        out = os.path.join(arguments.out_dir, safe_name(cell_type))
        samples = write_cell_type(out, animals, genes, junctions, animal_rows, mdata["rna"].var, intron_names,
                                  annotations)

        # One summary row per cell type
        per_condition = samples.groupby("condition").size().to_dict()
        summary.append(dict(cell_type=cell_type,
                            dir=safe_name(cell_type),
                            n_mice=len(animals),
                            **{f"mice_{condition}": n for condition, n in per_condition.items()},
                            median_library=int(np.median(genes.sum(0))),
                            median_junction_reads=int(np.median(junctions.sum(0))),
                            junctions_with_reads=int((junctions.sum(1) > 0).sum())))
        log(TAG, f"{cell_type}: {len(animals)} animals {per_condition}, median gene counts "
                 f"{int(np.median(genes.sum(0))):,}, median junction reads {int(np.median(junctions.sum(0))):,}")

    pd.DataFrame(summary).to_csv(os.path.join(arguments.out_dir, "pseudobulk_summary.tsv"), sep="\t", index=False)
    log(TAG, f"wrote {len(summary)} cell types to {arguments.out_dir}")


if __name__ == "__main__":
    main()

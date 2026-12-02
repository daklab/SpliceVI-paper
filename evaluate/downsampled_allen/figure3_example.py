#!/usr/bin/env python3
"""The example of Figure 3 (a Cacna1d junction between excitatory and inhibitory neurons in the downsampled AB
data): how it was chosen, its reads and SpliceVI's PSI per metacell, its DS statistics, and its ATSE on the genome.

    candidates   junctions full-depth LeafCutter finds (cluster p.adjust < 0.05, |dPSI| >= 0.1), downsampled
                 LeafCutter does not, and SpliceVI on the downsampled data does (DM posterior sample, DS junctions at
                 the settings' candidates_fdr of 0.2, the level the paper's list was made from, read support 3)
                 -> fig3g_example_candidates.tsv
    decode       for every junction of the ATSEs of the candidate junctions of the settings, per metacell of the four
                 neuron types: the full-depth and downsampled reads (junction K, ATSE N) and the downsampled model's
                 decoded PSI at the latent mean, with the depth inputs fixed to their mean (as in the DS runs)
                 -> fig3g_example_units.tsv.gz
    statistics   the example junction's DS statistics in its pair: SpliceVI's PSI per cell type, dPSI, probability
                 of DS and its rank, the pair's DS junctions at two FDR levels, and full-depth LeafCutter's dPSI and
                 adjusted p -> cacna1d_call_stats.tsv
    locus        the example ATSE's junctions and the GENCODE vM19 exons they join, with the exon names of the
                 settings -> cacna1d_atse_structure.tsv

A junction id "chrom_A_B_strand" is BED-like: the intron runs from A + 1 to B (1-based, inclusive), so the exon
before it ends at A and the exon after it starts at B + 1. SpliceVI's dPSI is group 1 minus group 2 (est_prob1 -
est_prob2), here excitatory minus inhibitory neurons, as is LeafCutter's deltapsi in these pair folders (both checked).

Inputs: the downsampled and full-depth MuData (data/downsampled_allen/mdata/), the downsampled splicing AnnData
(data/downsampled_allen/sim/thinned_splice.h5ad), the pair folders of the pseudobulk and LeafCutter at
full and downsampled depth, and the SpliceVI DE / DS runs (--splicevi_de_ds_dir, holding the DS run of the settings,
ds_run as <run>/<setting>).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/downsampled_allen/figure3_example.py candidates --downsampled_mdata <thinned.h5mu> \\
        --full_depth_pairs <pairs_full> --thinned_pairs <pairs_thinned> --splicevi_de_ds_dir <splicevi_de_ds> \\
        --out_dir <dir>
    python evaluate/downsampled_allen/figure3_example.py decode --downsampled_mdata <thinned.h5mu> \\
        --full_depth_mdata <full.h5mu> --model_dir <model> --out_dir <dir>
    python evaluate/downsampled_allen/figure3_example.py statistics --full_depth_pairs <pairs_full> \\
        --splicevi_de_ds_dir <splicevi_de_ds> --out_dir <dir>
    python evaluate/downsampled_allen/figure3_example.py locus --downsampled_splicing <thinned_splice.h5ad> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element
from common.celltypes import neuron_glia_pair_group
from common.config import load_config, setting
from common.leafcutter import junction_to_intron, leafcutter_significant, read_leafcutter_results
from common.messages import log
from common.run_records import write_run_record
from common.significance import significant_at_fdr

TAG = "FIGURE 3 EXAMPLE"
SETTINGS = setting("evaluation.downsampled_allen.figure3_example")
FDR = setting("differential_testing.fdr")
DELTA_PSI = setting("differential_testing.delta_psi")
MIN_SUPPORT = setting("differential_testing.min_cells_with_reads")
CANDIDATES_FDR = SETTINGS["candidates_fdr"]   # the level of the paper's candidate list
BATCH_SIZE = 512   # metacells decoded at once


# ----------------------------------------------------------------------------------------------------------------------
# candidates
# ----------------------------------------------------------------------------------------------------------------------

def candidates(arguments) -> pd.DataFrame:
    """Per pair, the junctions full-depth LeafCutter finds, downsampled LeafCutter does not, and SpliceVI on the
    downsampled data does with read support, with both methods' dPSI. Reads --downsampled_mdata, --full_depth_pairs,
    --thinned_pairs and --splicevi_de_ds_dir."""
    intron_of = junction_to_intron(arguments.downsampled_mdata)
    run_dir = os.path.join(arguments.splicevi_de_ds_dir, SETTINGS["ds_run"])
    rows = []
    for pair in sorted(os.listdir(arguments.full_depth_pairs)):
        ds_path = os.path.join(run_dir, pair, "DS.csv.gz")
        if not os.path.exists(ds_path):
            continue

        # What LeafCutter finds at full depth and on the downsampled data
        full = read_leafcutter_results(os.path.join(arguments.full_depth_pairs, pair))
        thinned = read_leafcutter_results(os.path.join(arguments.thinned_pairs, pair))
        found_full = leafcutter_significant(full, FDR, DELTA_PSI)
        found_thinned = leafcutter_significant(thinned, FDR, DELTA_PSI)

        # SpliceVI's DS junctions on the downsampled data
        ds = pd.read_csv(ds_path)
        ds["intron"] = ds.junction_id.map(intron_of)
        ds["dpsi_svi"] = ds.est_prob1 - ds.est_prob2
        ds["is_ds_fdr"] = np.asarray(significant_at_fdr(ds.proba_ds, CANDIDATES_FDR))   # whatever FDR the table stores

        # Found by full-depth LeafCutter and SpliceVI (with read support), missed by downsampled LeafCutter
        chosen = ds[ds.is_ds_fdr
                    & (np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= MIN_SUPPORT)
                    & ds.intron.isin(found_full)
                    & ~ds.intron.isin(found_thinned)].copy()

        # LeafCutter's values for them
        chosen["dpsi_full"] = full.loc[chosen.intron, "deltapsi"].values
        chosen["padj_full"] = full.loc[chosen.intron, "p.adjust"].values
        chosen["thin_tested"] = chosen.intron.isin(thinned.index)
        chosen["padj_thin"] = thinned["p.adjust"].reindex(chosen.intron).values

        # True when full-depth LeafCutter's dPSI and SpliceVI's have opposite signs (the paper's column name, kept)
        chosen["same_sign"] = np.sign(chosen.dpsi_full) == np.sign(-chosen.dpsi_svi)
        chosen["pair"], chosen["group"] = pair, neuron_glia_pair_group(pair)
        rows.append(chosen)

    table = pd.concat(rows)
    log(TAG, f"{len(table)} candidates; sign agreement of SpliceVI's dPSI with full-depth LeafCutter's "
             f"{float((np.sign(table.dpsi_full) == np.sign(table.dpsi_svi)).mean()):.3f}")
    return table


# ----------------------------------------------------------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------------------------------------------------------

def example_columns(splicing_var) -> tuple:
    """The splicing columns of every junction of the candidate junctions' ATSEs, with (gene, candidate junction,
    junction) of each."""
    junction_ids = (splicing_var["junction_id"] if "junction_id" in splicing_var
                    else splicing_var.index.to_series()).astype(str).values
    atse_ids = splicing_var["event_id"].astype(str).values
    columns, labels = [], []
    for gene, candidate in SETTINGS["candidates"].items():
        atse = atse_ids[list(junction_ids).index(candidate)]
        for column in np.flatnonzero(atse_ids == atse):
            columns.append(column)
            labels.append((gene, candidate, junction_ids[column]))
    return np.array(columns), labels


def reads(mdata, rows, columns) -> tuple:
    """Junction reads (K) and ATSE reads (N) of the given metacells and junctions, dense."""
    import scipy.sparse as sp
    splicing = mdata["splicing"]
    junction_reads = sp.csr_matrix(splicing.layers["cell_by_junction_matrix"])[rows][:, columns].toarray()
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"])[rows][:, columns].toarray()
    return junction_reads, atse_reads


def decoded_psi(model, mdata, rows, columns) -> np.ndarray:
    """The model's PSI of the given metacells and junctions at the latent mean, with the full input."""
    import torch
    from common.splicevi_models import batch_tensors
    module = model.module
    psi = np.zeros((len(rows), len(columns)))

    # Decode the metacells in batches, keeping the requested junctions
    for start in range(0, len(rows), BATCH_SIZE):
        cells = rows[start:start + BATCH_SIZE]
        tensors = batch_tensors(model, mdata, cells)
        with torch.no_grad():
            inference = module.inference(**module._get_inference_input(tensors))
            generative = module.generative(**module._get_generative_input(tensors, inference), use_z_mean=True)
        psi[start:start + len(cells)] = generative["p"].cpu().numpy()[:, columns]
    return psi


def decode(downsampled_mdata: str, full_depth_mdata: str, model_dir: str) -> pd.DataFrame:
    """One row per metacell of the four neuron types and junction of the example ATSEs."""
    import mudata as mu
    from splicevi import SPLICEVI
    from common.splicevi_models import fix_depth_inputs_to_mean
    thinned = mu.read_h5mu(downsampled_mdata)
    full = mu.read_h5mu(full_depth_mdata)

    assert (full.obs_names == thinned.obs_names).all(), "the full-depth and downsampled metacells differ"

    # The example ATSEs' junctions and the metacells of the four neuron types
    columns, labels = example_columns(thinned["splicing"].var)
    cell_types = thinned.obs["broad_cell_type"].astype(str).values
    rows = np.flatnonzero(np.isin(cell_types, SETTINGS["cell_types"]))

    # Their reads at both depths
    reads_thinned, reads_full = reads(thinned, rows, columns), reads(full, rows, columns)

    # The model as in the DS runs: loaded on the downsampled data, depth inputs fixed to their mean
    load = setting("evaluation.splicevi_load")
    model = SPLICEVI.load(model_dir, adata=thinned, accelerator=load["accelerator"], device=load["device"])
    model.module.eval()
    undo, mean_depth = fix_depth_inputs_to_mean(model, thinned)
    log(TAG, f"depth inputs fixed to {mean_depth}")
    psi = decoded_psi(model, thinned, rows, columns)
    if undo:
        undo()

    # One row per junction and metacell (the paper's column names)
    tables = []
    for index, (gene, candidate, junction) in enumerate(labels):
        tables.append(pd.DataFrame(dict(
            gene=gene,
            candidate=candidate,
            junction_id=junction,
            unit=thinned.obs_names.values[rows],
            cell_type=cell_types[rows],
            animal=thinned.obs["animal"].astype(str).values[rows],
            n_cells=thinned.obs["n_cells"].values[rows],
            K_full=reads_full[0][:, index],
            N_full=reads_full[1][:, index],
            K_thin=reads_thinned[0][:, index],
            N_thin=reads_thinned[1][:, index],
            decoded=psi[:, index])))
    return pd.concat(tables)


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------

def statistics(full_depth_pairs: str, splicevi_de_ds_dir: str) -> pd.Series:
    """The example junction's DS statistics in its pair, and full-depth LeafCutter's on its intron."""
    pair, junction = SETTINGS["pair"], SETTINGS["junction"]
    ds = pd.read_csv(os.path.join(splicevi_de_ds_dir, SETTINGS["ds_run"], pair, "DS.csv.gz"), index_col=0)

    assert np.allclose(ds.effect_size, ds.est_prob2 - ds.est_prob1, atol=1e-6), "effect_size sign convention"

    # dPSI, read support and the DS junctions at both FDR levels
    ds["dpsi"] = ds.est_prob1 - ds.est_prob2
    ds["support"] = np.minimum(ds.n_obs_group1, ds.n_obs_group2) >= MIN_SUPPORT

    # The output's row names assume this pair (exc / inh = group 1 / group 2) and these two levels
    assert SETTINGS["fdr_levels"] == [0.05, 0.01], "the row names below are those of FDR 0.05 and 0.01"

    first_level, second_level = SETTINGS["fdr_levels"]
    for level in (first_level, second_level):
        ds[f"call_{level}"] = np.asarray(significant_at_fdr(ds.proba_ds, level)) & ds.support

    # The example junction's row, and the subsets its rank is taken in
    row = ds[ds.junction_id == junction].iloc[0]
    supported, significant = ds[ds.support], ds[ds[f"call_{first_level}"]]

    # Full-depth LeafCutter: the intron's dPSI (group 1 minus group 2, checked) and its cluster's adjusted p
    pair_dir = os.path.join(full_depth_pairs, pair)
    effects = pd.read_csv(os.path.join(pair_dir, "leafcutter_effect_sizes.txt"), sep="\t")
    type_a, type_b = pair.split("__vs__")

    assert np.allclose(effects.deltapsi, effects[type_a] - effects[type_b], atol=1e-9), "LeafCutter deltapsi sign"

    chromosome, start, end, _ = junction.rsplit("_", 3)
    intron = effects[effects.intron.str.startswith(f"{chromosome}:{start}:{end}:")].iloc[0]
    clusters = pd.read_csv(os.path.join(pair_dir, "leafcutter_cluster_significance.txt"), sep="\t")
    cluster = intron.intron.split(":")[0] + ":" + intron.intron.split(":")[3]
    cluster_row = clusters[clusters.cluster == cluster].iloc[0]

    return pd.Series(dict(
        # SpliceVI
        pair=pair,
        junction_id=junction,
        gene=row.gene_name,
        est_prob_exc=row.est_prob1,
        est_prob_inh=row.est_prob2,
        dpsi_exc_minus_inh=row.dpsi,
        proba_ds=row.proba_ds,
        n_obs_exc=int(row.n_obs_group1),
        n_obs_inh=int(row.n_obs_group2),
        call_fdr_0_05=bool(row[f"call_{first_level}"]),
        call_fdr_0_01=bool(row[f"call_{second_level}"]),
        # its rank by probability of DS
        rank_proba_all=int((ds.proba_ds > row.proba_ds).sum()) + 1,
        rows_all=len(ds),
        tied_at_proba=int((ds.proba_ds == row.proba_ds).sum()),
        rank_proba_read_supported=int((supported.proba_ds > row.proba_ds).sum()) + 1,
        rows_read_supported=int(ds.support.sum()),
        rank_proba_calls=int((significant.proba_ds > row.proba_ds).sum()) + 1,
        calls_0_05=int(ds[f"call_{first_level}"].sum()),
        calls_0_01=int(ds[f"call_{second_level}"].sum()),
        # full-depth LeafCutter
        lc_full_psi_exc=intron[type_a],
        lc_full_psi_inh=intron[type_b],
        lc_full_dpsi_exc_minus_inh=intron.deltapsi,
        lc_full_p=cluster_row.p,
        lc_full_padj=cluster_row["p.adjust"],
        lc_cluster=cluster,
        lc_cluster_introns=int(effects.intron.str.endswith(":" + intron.intron.split(":")[3]).sum())))


# ----------------------------------------------------------------------------------------------------------------------
# locus
# ----------------------------------------------------------------------------------------------------------------------

def gene_exons(gtf_path: str, chromosome: str, gene: str) -> dict:
    """{(start, end, strand): transcripts} of the gene's annotated exons."""
    exons = {}
    with open(gtf_path) as handle:
        for line in handle:
            if not line.startswith(chromosome + "\t"):
                continue
            fields = line.split("\t")
            if fields[2] == "exon" and f'gene_name "{gene}"' in fields[8]:
                transcript = fields[8].split('transcript_name "')[1].split('"')[0]
                exons.setdefault((int(fields[3]), int(fields[4]), fields[6]), set()).add(transcript)
    return exons


def locus(splicing_var_path: str, gtf_path: str) -> pd.DataFrame:
    """One row per exon and junction of the example ATSE, in genome coordinates."""
    rule = SETTINGS["locus"]
    junction = SETTINGS["junction"]
    var = read_h5mu_element(splicing_var_path, "var")
    var = pd.DataFrame({key: var[key].astype(str).values
                        for key in ("junction_id", "event_id", "strand", "gene_name", "chromosome")})

    # The example junction's ATSE and its junctions
    atse = var.event_id[var.junction_id == junction]
    assert len(atse) == 1

    atse = atse.iloc[0]
    junctions = var[var.event_id == atse].copy()
    gene = junctions.gene_name.iloc[0]

    assert (junctions.gene_name == gene).all()
    assert junctions.strand.nunique() == 1

    strand, chromosome = junctions.strand.iloc[0], junctions.chromosome.iloc[0]
    junctions[["s0", "e1"]] = junctions.junction_id.str.extract(r"_(\d+)_(\d+)_[+-]$").astype(int).values

    # The gene's annotated exons (the annotation must be the expected assembly)
    with open(gtf_path) as handle:
        header = handle.readline().strip()
    assert rule["assembly"] in header, header

    exons = gene_exons(gtf_path, chromosome, gene)
    names = {(int(start), int(end)): name for name, (start, end) in rule["exon_names"].items()}

    # One row per exon (once) and per junction
    rows = []
    for _, junction_row in junctions.iterrows():
        first, last = junction_row.s0 + 1, junction_row.e1   # the intron, 1-based inclusive
        before = [key for key in exons if key[1] == first - 1 and key[2] == strand]   # genomic left
        after = [key for key in exons if key[0] == last + 1 and key[2] == strand]     # genomic right

        assert len(before) == 1, (junction_row.junction_id, before, after)
        assert len(after) == 1, (junction_row.junction_id, before, after)

        # The two exons the junction joins, each listed once
        for key in before + after:
            if not any(row["start"] == key[0] and row["end"] == key[1] for row in rows):
                rows.append(dict(element="exon",
                                 name=names.get(key[:2], rule["shared_exon_name"]),
                                 start=key[0],
                                 end=key[1],
                                 length=key[1] - key[0] + 1,
                                 strand=strand,
                                 transcripts=",".join(sorted(exons[key])),
                                 junction_id="",
                                 plotted=False))

        # The junction itself. On the minus strand the transcript's 5' exon (the ATSE's shared exon) is the genomic
        # right one.
        target = names[before[0][:2]] if strand == "-" else names[after[0][:2]]
        rows.append(dict(element="junction",
                         name=f"{rule['shared_exon_name']} to {target}",
                         start=first,
                         end=last,
                         length=last - first + 1,
                         strand=strand,
                         transcripts="",
                         junction_id=junction_row.junction_id,
                         plotted=junction_row.junction_id == junction))

    table = pd.DataFrame(rows).sort_values(["element", "start"]).reset_index(drop=True)

    exon_rows = table[table.element == "exon"]
    assert exon_rows.name.tolist() == rule["exon_order"], exon_rows

    table.insert(0, "atse", atse)
    table.insert(1, "leafcutter_cluster", f"{chromosome}:clu_{atse}_{strand}")
    table.insert(2, "chrom", chromosome)
    table["build"] = rule["build_label"]
    return table


# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["candidates", "decode", "statistics", "locus"])
    parser.add_argument("--downsampled_mdata", help="candidates, decode: the downsampled data (thinned.h5mu)")
    parser.add_argument("--full_depth_mdata", help="decode: the same metacells at full depth (full.h5mu)")
    parser.add_argument("--downsampled_splicing",
                        help="locus: the downsampled splicing AnnData of the downsampling (thinned_splice.h5ad)")
    parser.add_argument("--full_depth_pairs", help="candidates, statistics: the pair folders at full depth")
    parser.add_argument("--thinned_pairs", help="candidates: the pair folders at downsampled depth")
    parser.add_argument("--splicevi_de_ds_dir",
                        help="candidates, statistics: the SpliceVI DE / DS runs (evaluate/splicevi_de_ds), holding the "
                             "run of the settings (evaluation.downsampled_allen.figure3_example.ds_run, "
                             "<run>/<setting>)")
    parser.add_argument("--model_dir", help="decode: the model trained on the downsampled AB data")
    parser.add_argument("--gtf", default=os.path.join(load_config()["paths"]["data"]["genome_annotation"], "genes",
                                                      "genes.gtf"))
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"candidates": ["downsampled_mdata", "full_depth_pairs", "thinned_pairs", "splicevi_de_ds_dir"],
              "decode": ["downsampled_mdata", "full_depth_mdata", "model_dir"],
              "statistics": ["full_depth_pairs", "splicevi_de_ds_dir"],
              "locus": ["downsampled_splicing"]}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_figure3_example_{arguments.step}.json",
                     settings=SETTINGS)
    out = arguments.out_dir

    def write(table, name: str, **options) -> None:
        """Writes one table (tab-separated) to the output folder."""
        table.to_csv(os.path.join(out, name), sep="\t", **options)

    # One step, each writing its table under the paper's file name
    if arguments.step == "candidates":
        write(candidates(arguments), "fig3g_example_candidates.tsv", index=False)
    elif arguments.step == "decode":
        write(decode(arguments.downsampled_mdata, arguments.full_depth_mdata, arguments.model_dir),
              "fig3g_example_units.tsv.gz", index=False)
    elif arguments.step == "statistics":
        write(statistics(arguments.full_depth_pairs, arguments.splicevi_de_ds_dir), "cacna1d_call_stats.tsv",
              header=False)
    else:
        write(locus(arguments.downsampled_splicing, arguments.gtf), "cacna1d_atse_structure.tsv", index=False)
    log(TAG, f"{arguments.step} done")


if __name__ == "__main__":
    main()

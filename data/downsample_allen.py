#!/usr/bin/env python3
"""AB data downsampled to the sparsity of the EasySci atlas, and the same metacells at full depth.

AB cells (Smart-seq, deep) are pooled into small metacells within donor group x cell type. Each gene's and
junction's reads are then thinned so the metacells look like EasySci metacells, both in depth and in which features get
reads at all. The same metacells without thinning are the full-depth truth the downsampled results are scored against.

Steps (as numbered in main()):
  1. Cell types: the AB labels mapped to the types both atlases share (common.celltypes), 10 types, others dropped.
  2. Donor groups: --n_groups groups of mice (half male, half female), assigned so that each cell type is spread over
     as many groups as its mice allow. A group plays the role of one EasySci animal.
  3. Metacells: within each group x cell type, k-means on 50 principal components of log-normalized expression (the
     2,000 most variable genes) into round(n / --cells_per_metacell) metacells. Reads are summed per metacell.
  4. Keep rates and depth scales. Per feature, r_f = min(1, T * m_E / (k * m_A)), with m_A the mean reads per AB
     cell and m_E the mean reads per EasySci nucleus, each averaged with equal weight over the shared cell types,
     T = --target_nuclei_per_metacell (EasySci's median nuclei per metacell) and k = --cells_per_metacell. Features
     EasySci never reads get r_f = 0, which keeps the technology's coverage pattern (3' bias, nuclear RNA). The rates
     are raised together until the most limited cell type can reach its EasySci depth. A per-cell-type depth scale
     s_t <= 1 (per modality) then matches each type's depth to the same type in EasySci:
     s_t = (T / k) * median EasySci reads per nucleus of t / median expected downsampled reads per AB cell of t.
     AB-only types borrow the scale of the nearest type (CA / SUB from excitatory, pericytes from endothelial).
  5. Thinning: each read is kept independently with probability r_f * s_t (binomial thinning).
  6. Outputs: the full-depth and downsampled AnnData, with ATSE read totals recomputed from the junction reads, and the
     depth summaries.

Outputs in --out_dir:
    {thinned,full}_{ge,splice}.h5ad   model-ready AnnData (data/build_mudata.py turns each pair into a MuData), with
                                      EasySci's obs names (animal = donor group, Type, Sex, Replicate_ID, n_cells,
                                      broad_cell_type)
    donor_groups.tsv                  donor group of each mouse
    feature_rates.tsv.gz              keep rate of each gene and junction, with the mean reads it was computed from
    type_scales.tsv                   depth scale of each cell type
    sim_qc.tsv, sim_qc_by_type.tsv    depth of EasySci, the full-depth metacells and the downsampled metacells
    (Inside these files the metacells keep the names of the original data: index "unit", names ending in "|u0001",
    and the columns units / median_cells_per_unit of sim_qc.tsv.)

Hardware: unlike most steps, this one can give different data on other hardware, not only different last digits.
Many mice tie in the value that places them in donor groups, numpy orders tied values differently on CPUs with and
without AVX-512 instructions, and the k-means and principal components of step 3 also differ between the two. On
other hardware some mice fall in other donor groups and some cells in other metacells, so the outputs differ from the
original data although they follow the same rule. The original data were made with numpy 1.26 on an Intel Xeon
E5-2690 v4 (no AVX-512, config/settings.yaml downsampling.cpu_constraint) and are reproduced exactly there. They are
also deposited in the Zenodo record.

Usage:
    python data/downsample_allen.py --out_dir <dir> --allen_files <train.h5mu> <test.h5mu> \
        --easysci_mdata <EasySci training-nuclei .h5mu> --cell_type_mapping <mapping.csv>
    (seed, donor groups and cells per metacell: config/settings.yaml, downsampling)
"""
import argparse
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from common.celltypes import SHARED_CELL_TYPES, allen_shared_labels, easysci_shared_labels
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "DOWNSAMPLE"

# Shared label -> cell-type name used in the outputs (no spaces or brackets), and back
OUTPUT_NAMES = {"excitatory": "Excitatory_neurons", "inhibitory": "Inhibitory_neurons", "DG": "DG_neurons",
                "hippocampal CA/SUB (AB only)": "CA_SUB_neurons", "astrocyte": "Astrocytes",
                "oligodendrocyte": "Oligodendrocytes", "microglia": "Microglia", "endothelial": "Endothelial_cells",
                "pericyte (AB only)": "Pericytes", "VLMC": "VLMC"}
SHARED_LABEL_OF = {name: label for label, name in OUTPUT_NAMES.items()}

# Cell types the per-feature rates are averaged over (VLMC is left out of EasySci-AB comparisons)
RATE_CELL_TYPES = [cell_type for cell_type in SHARED_CELL_TYPES if cell_type != "VLMC"]

# AB-only types take the depth scale of this EasySci type
SCALE_FROM = {"hippocampal CA/SUB (AB only)": "excitatory", "pericyte (AB only)": "endothelial"}


# ----------------------------------------------------------------------------------------------------------------------
# Reading the AB cells and the EasySci metacells
# ----------------------------------------------------------------------------------------------------------------------

def read_elements(path: str, keys: list[str]) -> list:
    """Elements of an .h5mu file by key: matrices as CSR, data frames as they are."""
    with h5py.File(path) as handle:
        elements = [ad.io.read_elem(handle[key]) for key in keys]
    return [element if isinstance(element, pd.DataFrame) else sp.csr_matrix(element) for element in elements]


def read_allen_cells(allen_files: list[str], max_cells: int | None, rng: np.random.Generator):
    """AB cells of the shared cell types: cell metadata, gene counts, junction reads, and the gene and junction
    tables. With max_cells, a random subset of that many cells (drawn from rng)."""
    keys = ["obs", "mod/rna/X", "mod/splicing/layers/cell_by_junction_matrix", "mod/rna/var", "mod/splicing/var"]
    parts = [read_elements(path, keys) for path in allen_files]

    # The train and test files hold different cells with the same genes and junctions: stack them
    obs = pd.concat([part[0] for part in parts])
    gene_counts = sp.vstack([part[1] for part in parts]).tocsr().astype(np.int64)
    junction_reads = sp.vstack([part[2] for part in parts]).tocsr().astype(np.int64)
    gene_var, junction_var = parts[0][3], parts[0][4]

    # Keep cells whose AB label maps to a shared cell type
    obs["cell_type"] = pd.Series(allen_shared_labels(obs), index=obs.index).map(OUTPUT_NAMES)
    keep = obs.cell_type.notna().values
    if max_cells and keep.sum() > max_cells:
        dropped = rng.choice(np.flatnonzero(keep), keep.sum() - max_cells, replace=False)
        keep[dropped] = False

    obs, gene_counts, junction_reads = obs[keep], gene_counts[keep], junction_reads[keep]
    type_counts = ", ".join(f"{name} {n}" for name, n in obs.cell_type.value_counts().items())
    log(TAG, f"AB: {len(obs):,} cells, {obs['mouse.id'].nunique()} mice; {type_counts}")
    return obs, gene_counts, junction_reads, gene_var, junction_var


# ----------------------------------------------------------------------------------------------------------------------
# Donor groups and metacells
# ----------------------------------------------------------------------------------------------------------------------

def donor_groups(obs: pd.DataFrame, n_groups: int) -> pd.Series:
    """Mouse -> donor group, within sex.

    Each mouse goes to the group whose cell-type load (each type's count as a share of that type's total, squared)
    grows least, mice holding the largest share of a rare type first. Using the increase rather than the total lets a
    group that already holds many cells of one rare type still take mice of the other types.

    Many mice hold the same largest share, and pandas' default (unstable) sort decides their order, which differs
    between CPU types (with and without AVX-512). The k-means and principal components of the metacells also differ
    slightly between CPU types. The original data were made on a CPU without AVX-512, so they are reproduced exactly
    only there (see data/README.md). On other CPUs some cells are grouped differently. The unstable sort is kept on
    purpose, to reproduce the original groups.
    """
    counts = pd.crosstab(obs["mouse.id"], obs["cell_type"])
    sex = obs.groupby("mouse.id", observed=True)["sex"].first().reindex(counts.index)
    type_totals = counts.sum(0).values.astype(float)

    # Mice with the largest share of any one cell type are placed first
    order = counts.div(type_totals).max(1).sort_values(ascending=False).index

    groups = {}
    for sex_name, n_sex_groups in (("male", n_groups - n_groups // 2), ("female", n_groups // 2)):
        load = np.zeros((n_sex_groups, counts.shape[1]))
        for mouse in [m for m in order if sex[m] == sex_name]:
            mouse_counts = counts.loc[mouse].values

            # Increase of each group's squared load if this mouse joined it
            load_increase = (mouse_counts * (2 * load + mouse_counts) / type_totals ** 2).sum(1)
            group = int(np.argmin(load_increase))

            load[group] += mouse_counts
            groups[mouse] = f"{sex_name}_g{group + 1:02d}"
    return pd.Series(groups, name="group")


def expression_embedding(counts, seed: int, n_variable_genes: int = 2000, n_components: int = 50) -> np.ndarray:
    """Principal components of log-normalized expression on the most variable genes."""
    # Normalize every cell to 10,000 counts, then log(1 + x)
    library_sizes = np.maximum(np.asarray(counts.sum(1)).ravel(), 1)
    normalized = sp.diags(1e4 / library_sizes) @ counts
    normalized.data = np.log1p(normalized.data)

    # Most variable genes by variance of the log-normalized values
    mean = np.asarray(normalized.mean(0)).ravel()
    variance = np.asarray(normalized.multiply(normalized).mean(0)).ravel() - mean ** 2
    most_variable = np.argsort(variance)[-n_variable_genes:]

    return TruncatedSVD(n_components, random_state=seed).fit_transform(normalized[:, most_variable])


def assign_metacells(embedding: np.ndarray, group_keys: np.ndarray, cells_per_metacell: float, seed: int) -> np.ndarray:
    """Metacell name of each cell: k-means within each group key into round(n / cells_per_metacell) metacells."""
    metacell = np.empty(len(group_keys), dtype=object)
    for key in pd.unique(group_keys):
        members = np.flatnonzero(group_keys == key)
        n_metacells = max(1, round(len(members) / cells_per_metacell))
        if n_metacells == 1:
            labels = np.zeros(len(members), int)
        else:
            labels = KMeans(n_metacells, n_init=1, random_state=seed).fit_predict(embedding[members])
        metacell[members] = [f"{key}|u{label:04d}" for label in labels]
    return metacell


def make_metacells(obs, gene_counts, junction_reads, cells_per_metacell: float, seed: int):
    """Pool the cells into metacells within donor group x cell type.

    Returns the metacell metadata (index = metacell name) and the metacell-level gene counts and junction reads.
    """
    embedding = expression_embedding(gene_counts, seed)
    group_keys = (obs.group + "|" + obs.cell_type).values
    metacell_of_cell = assign_metacells(embedding, group_keys, cells_per_metacell, seed)

    # Sum the reads of each metacell's cells with a metacells x cells indicator matrix
    metacell_codes, metacell_names = pd.factorize(metacell_of_cell)
    n_cells = len(metacell_codes)
    cell_to_metacell = sp.csr_matrix((np.ones(n_cells), (metacell_codes, np.arange(n_cells))),
                                     shape=(len(metacell_names), n_cells))
    metacell_genes = sp.csr_matrix(cell_to_metacell @ gene_counts).astype(np.int64)
    metacell_junctions = sp.csr_matrix(cell_to_metacell @ junction_reads).astype(np.int64)

    assert metacell_genes.sum() == round(gene_counts.sum()) and metacell_junctions.sum() == round(junction_reads.sum())

    # Metacell metadata with EasySci's column names: each donor group plays one EasySci animal
    name_parts = pd.DataFrame([name.split("|") for name in metacell_names], columns=["group", "broad_cell_type", "u"])
    # The index is named "unit", as in the original data files
    metacell_obs = pd.DataFrame({"unit": metacell_names}).join(name_parts)
    metacell_obs["n_cells"] = np.asarray(cell_to_metacell.sum(1)).ravel().astype(int)
    metacell_obs["n_mice"] = pd.Series(obs["mouse.id"].values).groupby(metacell_codes).nunique().values
    metacell_obs = metacell_obs.assign(animal=metacell_obs.group,
                               Sex=metacell_obs.group.str.split("_").str[0],
                               Type="2mo",
                               Replicate_ID=metacell_obs.group.str[-2:].astype(int).astype(str))
    metacell_obs = metacell_obs.drop(columns=["group", "u"]).set_index("unit")

    log(TAG, f"{len(metacell_obs):,} metacells; cells per metacell median {metacell_obs.n_cells.median():.0f} "
             f"(range {metacell_obs.n_cells.min()}-{metacell_obs.n_cells.max()})")
    return metacell_obs, metacell_genes, metacell_junctions


# ----------------------------------------------------------------------------------------------------------------------
# Keep rates per feature and depth scales per cell type
# ----------------------------------------------------------------------------------------------------------------------

def mean_reads_per_cell(matrix, cell_types: np.ndarray, cells_per_row: np.ndarray) -> np.ndarray:
    """Mean reads per cell of every feature, averaged with equal weight over RATE_CELL_TYPES."""
    per_type = []
    for cell_type in RATE_CELL_TYPES:
        rows = cell_types == cell_type
        per_type.append(np.asarray(matrix[rows].sum(0)).ravel() / max(cells_per_row[rows].sum(), 1))
    return np.mean(per_type, 0)


def rates_and_scales(kind, allen_matrix, metacell_matrix, easysci_matrix, allen_types, metacell_types, easysci_types,
                     metacell_n_cells, easysci_n_cells, target_nuclei, cells_per_metacell):
    """Keep rate of every feature and depth scale of every cell type, for one modality (genes or junctions).

    Returns the rate table (kind, m_allen, m_easysci, rate) and one row per cell type for the scale table.
    """
    # Per-feature profile: EasySci reads per metacell-equivalent over AB reads per metacell (0 where AB has none)
    mean_allen = mean_reads_per_cell(allen_matrix, allen_types, np.ones(allen_matrix.shape[0]))
    mean_easysci = mean_reads_per_cell(easysci_matrix, easysci_types, easysci_n_cells)
    safe_mean_allen = np.where(mean_allen > 0, mean_allen, 1)
    profile = np.where(mean_allen > 0, target_nuclei * mean_easysci / (cells_per_metacell * safe_mean_allen), 0.0)

    # Target depth of each cell type: EasySci's median reads per nucleus of that type, scaled to one metacell
    reads_per_nucleus = pd.Series(np.asarray(easysci_matrix.sum(1)).ravel() / easysci_n_cells)
    target_depth = target_nuclei / cells_per_metacell * reads_per_nucleus.groupby(easysci_types).median()
    target_depth = pd.Series({t: target_depth[SCALE_FROM.get(t, t)] for t in pd.unique(metacell_types)})

    def expected_depth(rate):
        """Median expected downsampled reads per cell, by cell type, at these keep rates."""
        return pd.Series(metacell_matrix @ rate / metacell_n_cells).groupby(metacell_types).median()

    # Raise the profile until the most limited cell type can reach its target, with rates capped at 1
    lift = float((target_depth / expected_depth(np.minimum(profile, 1))).max())
    rate = np.minimum(lift * profile, 1.0)

    # Then scale each cell type down to its own target
    type_scale = np.minimum(target_depth / expected_depth(rate), 1.0)

    rate_table = pd.DataFrame({"kind": kind, "m_allen": mean_allen, "m_easysci": mean_easysci, "rate": rate})
    scale_rows = [dict(kind=kind, cell_type=OUTPUT_NAMES[t], scale=type_scale[t],
                       from_easysci_type=SCALE_FROM.get(t, t)) for t in type_scale.index]
    log(TAG, f"{kind}: per-feature rate median {np.median(rate[rate > 0]):.2e} (lift {lift:.2f}), zero (no EasySci "
             f"reads) {np.mean(rate == 0):.1%}, capped at 1 {np.mean(lift * profile > 1):.2%}")
    return rate_table, scale_rows


# ----------------------------------------------------------------------------------------------------------------------
# Thinning and ATSE totals
# ----------------------------------------------------------------------------------------------------------------------

def thin(matrix, feature_rate: np.ndarray, row_scale: np.ndarray, rng: np.random.Generator):
    """Keep each read independently with probability feature_rate[feature] * row_scale[row]."""
    matrix = matrix.tocsr(copy=True)
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    keep_probability = feature_rate[matrix.indices] * row_scale[rows]
    matrix.data = rng.binomial(matrix.data.astype(np.int64), keep_probability)
    matrix.eliminate_zeros()
    return matrix


def atse_totals(junction_reads, junction_to_atse):
    """Reads of each junction's ATSE, repeated for every junction of the ATSE."""
    return sp.csr_matrix((junction_reads @ junction_to_atse) @ junction_to_atse.T)


# ----------------------------------------------------------------------------------------------------------------------
# Quality summaries
# ----------------------------------------------------------------------------------------------------------------------

def quality_row(name, gene_counts, junction_reads, junction_to_atse, n_cells):
    """Depth summary of one dataset, and the share of metacells with reads for each ATSE (per junction)."""
    totals = atse_totals(junction_reads, junction_to_atse)
    row = dict(data=name,
               units=gene_counts.shape[0],
               median_cells_per_unit=float(np.median(n_cells)),
               median_gene_counts=float(np.median(np.asarray(gene_counts.sum(1)).ravel())),
               median_junction_reads=float(np.median(np.asarray(junction_reads.sum(1)).ravel())),
               observed_junction_share=totals.nnz / np.prod(totals.shape))
    return row, np.asarray((totals > 0).mean(0)).ravel()


def quality_table(datasets, junction_to_atse) -> pd.DataFrame:
    """One row per dataset (name, gene counts, junction reads, nuclei or cells per metacell), plus how closely the
    per-junction share of metacells with reads follows EasySci's (Spearman)."""
    rows, observed_share = [], {}
    for name, genes, junctions, n_cells in datasets:
        row, observed_share[name] = quality_row(name, genes, junctions, junction_to_atse, n_cells)
        rows.append(row)
    table = pd.DataFrame(rows)
    easysci_share = pd.Series(observed_share["EasySci"])
    table["junction_observed_share_spearman_vs_easysci"] = [
        pd.Series(observed_share[name]).corr(easysci_share, method="spearman") for name in table.data]
    return table


def reads_per_type_table(datasets) -> pd.DataFrame:
    """Median reads per metacell-equivalent by shared cell type: EasySci per nucleus x T, AB per cell x k."""
    columns = {}
    for name, genes, junctions, n_cells, types, factor in datasets:
        for kind, matrix in (("gene counts", genes), ("junction reads", junctions)):
            reads = pd.Series(np.asarray(matrix.sum(1)).ravel() / n_cells * factor)
            columns[f"{name} {kind}"] = reads.groupby(types).median()
    table = pd.DataFrame(columns)
    return table.loc[table.index.isin(SHARED_CELL_TYPES)].round(0)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line arguments. The defaults of the downsampling are in config/settings.yaml (downsampling)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--allen_files", nargs="+", required=True, help="AB-only MuData files (train and test)")
    parser.add_argument("--easysci_mdata", required=True, help="EasySci MuData whose metacell depth is matched")
    parser.add_argument("--cell_type_mapping", required=True,
                        help="table mapping EasySci cell types to AB cell types (.csv)")
    parser.add_argument("--cells_per_metacell", type=float, default=setting("downsampling.cells_per_metacell"))
    parser.add_argument("--target_nuclei_per_metacell", type=float, default=None,
                        help="default: EasySci's median n_cells")
    parser.add_argument("--n_groups", type=int, default=setting("downsampling.n_groups"))
    parser.add_argument("--seed", type=int, default=setting("downsampling.seed"))
    parser.add_argument("--max_cells", type=int, default=None, help="random subset of AB cells, for a quick check")
    return parser.parse_args()


def match_easysci_depth(arguments, obs, metacell_obs, gene_counts, junction_reads, metacell_genes, metacell_junctions,
                        out: str):
    """Step 4: the keep rates of every feature and the depth scales of every cell type, matched to the EasySci
    metacells. Writes feature_rates.tsv.gz and type_scales.tsv. Returns the rates, the scales and what the depth
    summaries need from EasySci."""
    easysci_obs, easysci_genes, easysci_junctions = read_elements(
        arguments.easysci_mdata, ["obs", "mod/rna/layers/raw", "mod/splicing/layers/cell_by_junction_matrix"])
    easysci_n_cells = easysci_obs.n_cells.values.astype(float)
    target_nuclei = arguments.target_nuclei_per_metacell or float(easysci_obs.n_cells.median())

    # Shared cell-type labels of the EasySci metacells, the AB cells and the AB metacells
    easysci_types = easysci_shared_labels(easysci_obs, arguments.cell_type_mapping)
    allen_types = obs.cell_type.map(SHARED_LABEL_OF).values
    metacell_types = metacell_obs.broad_cell_type.map(SHARED_LABEL_OF).values

    # Rates and scales for genes, then junctions
    modalities = (("gene", gene_counts, metacell_genes, easysci_genes),
                  ("junction", junction_reads, metacell_junctions, easysci_junctions))
    rates, scale_rows = {}, []
    for kind, allen_matrix, metacell_matrix, easysci_matrix in modalities:
        rates[kind], rows = rates_and_scales(kind, allen_matrix, metacell_matrix, easysci_matrix,
                                             allen_types, metacell_types, easysci_types,
                                             metacell_obs.n_cells.values, easysci_n_cells, target_nuclei,
                                             arguments.cells_per_metacell)
        scale_rows += rows

    pd.concat(rates.values()).to_csv(os.path.join(out, "feature_rates.tsv.gz"), sep="\t", index=False)
    scales = pd.DataFrame(scale_rows)
    scales.to_csv(os.path.join(out, "type_scales.tsv"), sep="\t", index=False)
    scale_summary = scales.pivot(index="cell_type", columns="kind", values="scale").round(3)
    log(TAG, "depth scale per cell type:\n" + scale_summary.to_string())

    easysci = dict(obs=easysci_obs, genes=easysci_genes, junctions=easysci_junctions, types=easysci_types,
                   metacell_types=metacell_types, target_nuclei=target_nuclei)
    return rates, scales, easysci


def thin_to_easysci_depth(metacell_obs, metacell_genes, metacell_junctions, rates, scales, rng):
    """Step 5: keep each read with probability (feature keep rate x cell-type depth scale), genes first, then
    junctions (the order of the random draws)."""
    row_scale = {}
    for kind in ("gene", "junction"):
        scale_of_type = scales[scales.kind == kind].set_index("cell_type").scale
        row_scale[kind] = scale_of_type.reindex(metacell_obs.broad_cell_type).values

    thinned_genes = thin(metacell_genes, rates["gene"].rate.values, row_scale["gene"], rng)
    thinned_junctions = thin(metacell_junctions, rates["junction"].rate.values, row_scale["junction"], rng)

    for kind, full, thinned in (("gene", metacell_genes, thinned_genes),
                                ("junction", metacell_junctions, thinned_junctions)):
        expected = (full @ rates[kind].rate.values * row_scale[kind]).sum()
        log(TAG, f"{kind} reads kept: {thinned.sum():,} of {full.sum():,} (expected {expected:,.0f})")
    return thinned_genes, thinned_junctions


def write_anndata(out, metacell_obs, gene_var, junction_var, depths, junction_to_atse) -> None:
    """Step 6: model-ready AnnData for each depth ({name: (gene counts, junction reads)}), with the ATSE totals
    recomputed from the junction reads."""
    for name, (genes, junctions) in depths.items():
        expression = ad.AnnData(X=genes, obs=metacell_obs, var=gene_var, layers={"raw": genes})
        expression.write_h5ad(os.path.join(out, f"{name}_ge.h5ad"))

        splicing_layers = {"cell_by_junction_matrix": junctions,
                           "cell_by_cluster_matrix": atse_totals(junctions, junction_to_atse)}
        splicing = ad.AnnData(X=junctions, obs=metacell_obs, var=junction_var, layers=splicing_layers)
        splicing.write_h5ad(os.path.join(out, f"{name}_splice.h5ad"))
        log(TAG, f"wrote {name}_ge.h5ad and {name}_splice.h5ad")


def write_depth_summaries(out, easysci, metacell_obs, depths, junction_to_atse, cells_per_metacell) -> None:
    """Step 6: depth of EasySci, the full-depth and the downsampled metacells (sim_qc.tsv), and reads per
    metacell-equivalent by shared cell type (sim_qc_by_type.tsv)."""
    n_cells = metacell_obs.n_cells.values
    quality = quality_table([("EasySci", easysci["genes"], easysci["junctions"], easysci["obs"].n_cells.values),
                             ("Allen full", *depths["full"], n_cells),
                             ("Allen thinned", *depths["thinned"], n_cells)],
                            junction_to_atse)
    per_type = reads_per_type_table([
        ("EasySci", easysci["genes"], easysci["junctions"], easysci["obs"].n_cells.values, easysci["types"],
         easysci["target_nuclei"]),
        ("Allen thinned", *depths["thinned"], n_cells, easysci["metacell_types"], cells_per_metacell)])

    per_type.to_csv(os.path.join(out, "sim_qc_by_type.tsv"), sep="\t")
    log(TAG, "reads per metacell-equivalent by shared type:\n" + per_type.to_string())
    quality.to_csv(os.path.join(out, "sim_qc.tsv"), sep="\t", index=False)
    log(TAG, "QC:\n" + quality.round(4).to_string(index=False))


def main():
    """Run the six steps of the module docstring."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_downsample_allen.json")
    out = arguments.out_dir
    os.makedirs(out, exist_ok=True)

    # One random generator for the whole run: the optional cell subset, then thinning genes, then junctions
    rng = np.random.default_rng(arguments.seed)

    # 1. Read the AB cells (train and test files together) and keep those of the cell types both atlases share
    obs, gene_counts, junction_reads, gene_var, junction_var = read_allen_cells(arguments.allen_files,
                                                                                arguments.max_cells, rng)

    # 2. Put the mice into donor groups, half male and half female
    groups = donor_groups(obs, arguments.n_groups)
    obs["group"] = obs["mouse.id"].map(groups).values
    groups.rename_axis("mouse_id").reset_index().to_csv(os.path.join(out, "donor_groups.tsv"), sep="\t", index=False)

    # 3. Pool cells into metacells within each donor group and cell type, and sum their reads
    metacell_obs, metacell_genes, metacell_junctions = make_metacells(obs, gene_counts, junction_reads,
                                                                      arguments.cells_per_metacell, arguments.seed)

    # 4. Keep rates and depth scales, matched to the EasySci metacells
    rates, scales, easysci = match_easysci_depth(arguments, obs, metacell_obs, gene_counts, junction_reads,
                                                 metacell_genes, metacell_junctions, out)

    # 5. Thin the reads to EasySci depth
    thinned_genes, thinned_junctions = thin_to_easysci_depth(metacell_obs, metacell_genes, metacell_junctions,
                                                             rates, scales, rng)

    # 6. Write the full-depth and downsampled AnnData and the depth summaries
    atse_codes = pd.factorize(junction_var["event_id"].astype(str))[0]
    junction_to_atse = sp.csr_matrix((np.ones(len(junction_var)), (np.arange(len(junction_var)), atse_codes)))
    gene_var, junction_var = gene_var.reset_index(drop=True), junction_var.reset_index(drop=True)
    gene_var.index, junction_var.index = gene_var.index.astype(str), junction_var.index.astype(str)
    depths = {"full": (metacell_genes, metacell_junctions), "thinned": (thinned_genes, thinned_junctions)}
    write_anndata(out, metacell_obs, gene_var, junction_var, depths, junction_to_atse)
    write_depth_summaries(out, easysci, metacell_obs, depths, junction_to_atse, arguments.cells_per_metacell)


if __name__ == "__main__":
    main()

"""Shared helper functions for the PSI prior evaluations (the PSI prior supplementary figure): the three test settings,
AB TEST cells thinned in memory to EasySci depth, the five best-sampled cell types, and the random halves of a cell
type balanced by animal.

A setting is the TEST file of an atlas at full depth (TMS, AB) or the AB TEST file thinned in memory (ABthin). In the
thinned setting each read is kept with probability `fraction`: the expression counts and the junction reads are
thinned binomially, the ATSE totals, observed mask and PSI are rebuilt from the thinned junction reads, and the models
decode with their depth covariates at the training mean (zero), as SpliceVI is applied to sparse data.

Every script takes its settings from config/settings.yaml (evaluation.psi_prior).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.celltypes import tissue_cell_types
from common.config import setting
from common.messages import log
from common.splicevi_models import load_splicevi, read_model_mudata

SETTINGS = setting("evaluation.psi_prior")
SETTING_ATLAS = {name: spec["atlas"] for name, spec in SETTINGS["settings"].items()}   # setting -> its atlas


# ----------------------------------------------------------------------------------------------------------------------
# The TEST cells of a setting
# ----------------------------------------------------------------------------------------------------------------------
def thin_expression(rna, fraction: float, rng) -> None:
    """Thins the expression modality in place: counts and length-normalized counts together (each count kept
    binomially with probability fraction), and the library size recomputed."""
    counts = sp.csr_matrix(rna.X).astype(np.float64)
    length_norm = sp.csr_matrix(rna.layers["length_norm"]).astype(np.float64)

    assert np.array_equal(counts.indptr, length_norm.indptr) and np.array_equal(counts.indices, length_norm.indices), \
        "X and length_norm have different sparsity patterns"

    # Keep each count binomially, and scale the length-normalized counts by the same kept share
    kept = rng.binomial(counts.data.astype(np.int64), fraction).astype(np.float64)
    thinned_norm = length_norm.copy()
    thinned_norm.data = length_norm.data * np.divide(kept, counts.data, out=np.zeros_like(kept), where=counts.data > 0)
    thinned_counts = counts.copy()
    thinned_counts.data = kept
    thinned_counts.eliminate_zeros()
    thinned_norm.eliminate_zeros()

    # Write back, with the library size recomputed from the thinned length-normalized counts
    library_size = np.asarray(thinned_norm.sum(1)).ravel()
    rna.X = thinned_counts.astype(np.float32)
    rna.layers["length_norm"] = thinned_norm
    two_dimensional = np.ndim(rna.obsm["X_library_size"]) == 2
    rna.obsm["X_library_size"] = library_size.reshape(-1, 1) if two_dimensional else library_size
    rna.obs["X_library_size"] = library_size

    log("THINNING", f"expression f = {fraction}: gene reads per cell median "
                    f"{np.median(np.asarray(counts.sum(1)).ravel()):.0f} -> "
                    f"{np.median(np.asarray(thinned_counts.sum(1)).ravel()):.0f}")


def thin_splicing(splicing, fraction: float, rng, check_sample: int) -> None:
    """Thins the splicing modality in place. The generator first draws check_sample ATSE totals to check that they are
    the sums of their junctions' reads, then thins the junction reads. The ATSE totals, observed mask and PSI are
    rebuilt from the thinned reads."""
    junction_reads = sp.csr_matrix(splicing.layers["cell_by_junction_matrix"]).astype(np.float64)
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"]).astype(np.float64)

    # Junction -> ATSE membership, which sums junction reads into each junction's ATSE total
    atse_of_junction = splicing.var["event_id"].astype("category").cat.codes.values.astype(np.int64)
    n_junctions = junction_reads.shape[1]
    membership = sp.csr_matrix((np.ones(n_junctions), (np.arange(n_junctions), atse_of_junction)),
                               shape=(n_junctions, atse_of_junction.max() + 1))

    # Check, on a random sample of entries, that the stored ATSE totals are those sums
    rebuilt = ((junction_reads @ membership) @ membership.T).tocsr()
    sample = rng.choice(atse_reads.nnz, min(check_sample, atse_reads.nnz), replace=False)
    rows, columns = atse_reads.nonzero()
    difference = np.abs(np.asarray(rebuilt[rows[sample], columns[sample]]).ravel()
                        - np.asarray(atse_reads[rows[sample], columns[sample]]).ravel())

    assert difference.max() < 1e-6, "the ATSE totals are not the sums of their junctions' reads"

    # Keep each junction read binomially, then rebuild the ATSE totals from the kept reads
    thinned_junctions = junction_reads.copy()
    thinned_junctions.data = rng.binomial(junction_reads.data.astype(np.int64), fraction).astype(np.float64)
    thinned_junctions.eliminate_zeros()
    thinned_atses = ((thinned_junctions @ membership) @ membership.T).tocsr()
    thinned_atses.eliminate_zeros()

    # The observed mask and PSI where the thinned ATSE has reads
    observed = (thinned_atses > 0).astype(np.float32).tocsr()
    rows, columns = observed.nonzero()
    psi_values = np.asarray(thinned_junctions[rows, columns]).ravel() / np.asarray(thinned_atses[rows, columns]).ravel()
    psi = sp.csr_matrix((psi_values, (rows, columns)), shape=junction_reads.shape)

    log("THINNING", f"splicing f = {fraction}: junction reads per cell median "
                    f"{np.median(np.asarray(junction_reads.sum(1)).ravel()):.0f} -> "
                    f"{np.median(np.asarray(thinned_junctions.sum(1)).ravel()):.0f}")

    # Write back, keeping PSI dense if it was stored dense
    dense_psi = not sp.issparse(splicing.layers["junc_ratio"])
    splicing.layers["cell_by_junction_matrix"] = thinned_junctions.astype(np.float32)
    splicing.layers["cell_by_cluster_matrix"] = thinned_atses.astype(np.float32)
    splicing.layers["psi_mask"] = observed
    splicing.layers["junc_ratio"] = psi.toarray() if dense_psi else psi
    if splicing.X is not None and splicing.X.shape == junction_reads.shape:
        splicing.X = thinned_junctions.astype(np.float32)


def thin_in_memory(mdata, fraction: float, replicate: int, settings) -> None:
    """Thins the TEST cells of mdata in place, keeping each read with probability fraction: the expression first
    (its own generator), then the splicing (the splicing generator, seeded before the expression is thinned)."""
    seeds = settings["thinning"]
    splicing_rng = np.random.default_rng(seeds["splicing_seed"] + replicate)
    thin_expression(mdata["rna"], fraction, np.random.default_rng(seeds["expression_seed"] + replicate))
    thin_splicing(mdata["splicing"], fraction, splicing_rng, seeds["check_sample"])


def apply_setting(mdata, setting_name: str, settings) -> None:
    """Thins mdata in place if the setting is a thinned one."""
    thinned = settings["settings"][setting_name].get("thinned")
    if thinned:
        thin_in_memory(mdata, thinned["fraction"], thinned["replicate"], settings)


def setting_mudata(test_mdata: str, setting_name: str, settings):
    """The TEST MuData of a setting: as read, or thinned in memory for ABthin."""
    mdata = read_model_mudata(test_mdata)
    apply_setting(mdata, setting_name, settings)
    return mdata


def setting_model(model_dir: str, mdata, setting_name: str, settings):
    """The SpliceVI model on the setting's cells. In the thinned setting it decodes with its depth covariates at
    zero (the training mean)."""
    import torch
    model = load_splicevi(model_dir, mdata, setting("evaluation.splicevi_setup"), setting("evaluation.splicevi_load"))
    if settings["settings"][setting_name].get("thinned"):
        generative_input = model.module._get_generative_input

        def generative_input_at_mean_depth(tensors, inference_outputs, **kwargs):
            """The model's generative input with the depth covariates set to zero."""
            inputs = generative_input(tensors, inference_outputs, **kwargs)
            if inputs.get("depth_cov") is not None:
                inputs["depth_cov"] = torch.zeros_like(inputs["depth_cov"])
            return inputs

        model.module._get_generative_input = generative_input_at_mean_depth
    return model


# ----------------------------------------------------------------------------------------------------------------------
# Cell types and random halves
# ----------------------------------------------------------------------------------------------------------------------
def best_sampled_types(cell_types, animals, settings) -> pd.DataFrame:
    """The cell types with at least min_animals animals of at least min_cells_per_animal TEST cells each, the
    n_types with the most TEST cells: rank, type, cells, and animals with enough cells (mice_ge10)."""
    rule = settings["null_splits"]

    # TEST cells per cell type and animal, and the types with enough animals of enough cells
    table = pd.crosstab(cell_types, animals)
    eligible = (table >= rule["min_cells_per_animal"]).sum(1) >= rule["min_animals"]

    # The n_types of them with the most TEST cells
    types = table.sum(1)[eligible].sort_values(ascending=False).index[:rule["n_types"]].tolist()
    return pd.DataFrame(dict(rank=range(len(types)),
                             type=types,
                             cells=[int(table.loc[t].sum()) for t in types],
                             mice_ge10=[int((table.loc[t] >= rule["min_cells_per_animal"]).sum()) for t in types]))


def animal_balanced_halves(cells, animals, seed: int):
    """Two random halves of cells, each animal's cells split in half (an odd cell to a random half)."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for animal in np.unique(animals[cells]):
        shuffled = rng.permutation(cells[animals[cells] == animal])
        half = len(shuffled) // 2 + (rng.random() < 0.5 if len(shuffled) % 2 else 0)
        first += list(shuffled[:half])
        second += list(shuffled[half:])
    return np.array(first), np.array(second)


def setting_cells(mdata):
    """Each TEST cell's population label (tissue | broad cell type) and animal."""
    return tissue_cell_types(mdata.obs), mdata.obs["mouse.id"].astype(str).values

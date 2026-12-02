"""Shared helper functions for the held-out population evaluations: the TRAIN pseudobulks of the other populations,
the held-out population's TEST reads, the correlation of departures from the population PSI, the two bootstraps,
decoding from given latents, and the predictor names the tables share.

The score of a predictor is r of (predicted - p_bar) with (observed - p_bar) across the scored junctions, where p_bar is
the read-pooled PSI of the TRAIN cells without the held-out population and the observed PSI is the read-pooled PSI of
the population's TEST cells.

Settings: evaluation.held_out_populations of config/settings.yaml.
"""
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_layer
from common.celltypes import tissue_cell_types
from common.splicevi_models import atse_codes, batch_tensors
from common.stats import pearson_r_from_sums

# Settings the scoring scripts take on the command line: option -> path in evaluation.held_out_populations
SCORING_OPTIONS = {"min_test_reads": ("min_test_reads",), "fold_seed": ("atse_folds", "seed"),
                   "atse_bootstrap_seed": ("atse_bootstrap", "seed"), "cell_bootstrap_seed": ("cell_bootstrap", "seed"),
                   "n_bootstrap_atse": ("atse_bootstrap", "n"), "n_bootstrap_cell": ("cell_bootstrap", "n")}
RANDOM_CELL_OPTIONS = {**SCORING_OPTIONS, "null_seed": ("null_seed",)}

# Predictor names in the output tables (the figures and the ledger select rows by them)
DECODER = "LOCO decoder"                                   # SpliceVI trained without the population
FULL_DECODER = "full (i') decoder (type seen)"             # SpliceVI trained with it
ORACLE = "oracle: held-out type's own TRAIN pseudobulk"
POPULATION_PSI = "population psi (reduced TRAIN)"
# The pseudobulks of other populations, by the start of their name (the comparators of SpliceVI in Figure 2c)
COMPARATOR_PREFIXES = ("nearest type, LOCO expression latent", "nearest type, matched scVI", "sibling pool",
                       "named sibling")
# The rows of SpliceVI minus a comparator: "<prefix><comparator>"
DIFFERENCE_PREFIX = f"DIFF {DECODER} minus "
CELL_DIFFERENCE_PREFIX = f"CELL-BOOTSTRAP DIFF {DECODER} minus "


def read_train_pseudobulks(train_mdata: str, population: str) -> dict:
    """TRAIN reads summed per tissue | cell type, and the population PSI with and without the held-out population.

    held_out_only marks the junctions whose TRAIN reads all come from the held-out population.
    """
    with h5py.File(train_mdata, "r") as handle:
        junction_reads = read_layer(handle, "cell_by_junction_matrix")
        atse_reads = read_layer(handle, "cell_by_cluster_matrix")
        labels = tissue_cell_types(read_elem(handle["obs"]))
    kept = labels != population
    n_junctions = junction_reads.shape[1]

    # TRAIN reads per junction with and without the held-out population, and the population PSI without it
    all_reads, all_atse_reads = (np.asarray(junction_reads.sum(0)).ravel(),
                                 np.asarray(atse_reads.sum(0)).ravel())
    kept_reads = np.asarray(junction_reads[kept].sum(0)).ravel()
    kept_atse_reads = np.asarray(atse_reads[kept].sum(0)).ravel()
    population_psi = np.divide(kept_reads, kept_atse_reads, out=np.zeros(n_junctions), where=kept_atse_reads > 0)

    # Reads summed per tissue | cell type (types in sorted order)
    types, type_of_cell = np.unique(labels, return_inverse=True)
    membership = sp.csr_matrix((np.ones(len(type_of_cell)), (type_of_cell, np.arange(len(type_of_cell)))),
                               shape=(len(types), len(type_of_cell)))
    return dict(
        labels=labels,
        kept=kept,
        types=types,
        type_of_cell=type_of_cell,
        type_reads=(membership @ junction_reads).toarray(),
        type_atse_reads=(membership @ atse_reads).toarray(),
        population_psi=population_psi,
        full_population_psi=np.divide(all_reads, all_atse_reads, out=np.zeros(n_junctions),
                                      where=all_atse_reads > 0),
        held_out_only=(kept_atse_reads > 0) & (kept_reads == 0) & (all_reads > 0))


def pseudobulk_of(train: dict, type_names) -> np.ndarray:
    """The read-pooled TRAIN PSI of the given tissue | cell types together, the population PSI where they have no
    reads."""
    rows = [np.flatnonzero(train["types"] == name)[0] for name in type_names]
    reads, atse_reads = train["type_reads"][rows].sum(0), train["type_atse_reads"][rows].sum(0)
    return np.where(atse_reads > 0, reads / np.maximum(atse_reads, 1e-12), train["population_psi"])


def same_cell_type_elsewhere(train: dict, population: str) -> list:
    """The populations of the held-out population's broad cell type in other tissues (sorted)."""
    broad = population.split(" | ")[1]
    return [name for name in train["types"] if name.split(" | ")[1] == broad and name != population]


def read_held_out_entries(mdata, population: str) -> dict:
    """The held-out population's TEST cells and their observed (cell, junction) entries with reads, and the
    read-pooled TEST PSI per junction (observed)."""
    splicing = mdata["splicing"]
    n_junctions = splicing.n_vars

    # The population's TEST cells and their observed entries
    cells = np.flatnonzero(tissue_cell_types(mdata.obs) == population)
    local_rows, columns = sp.csr_matrix(splicing.layers["psi_mask"])[cells].nonzero()
    rows = cells[local_rows]

    # Junction and ATSE reads at those entries, keeping the entries with ATSE reads
    reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_junction_matrix"])[rows, columns]).ravel()
    atse_reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"])[rows, columns]).ravel()
    reads, atse_reads = reads.astype(np.float64), atse_reads.astype(np.float64)
    has_reads = atse_reads > 0
    rows, columns, reads, atse_reads = rows[has_reads], columns[has_reads], reads[has_reads], atse_reads[has_reads]

    # Reads pooled over the population per junction
    pooled_reads = np.bincount(columns, reads, minlength=n_junctions)
    pooled_atse_reads = np.bincount(columns, atse_reads, minlength=n_junctions)
    codes = atse_codes(splicing.var)

    return dict(cells=cells,
                rows=rows,
                columns=columns,
                reads=reads,
                atse_reads=atse_reads,
                psi=reads / atse_reads,
                test_atse_reads=pooled_atse_reads,
                atse_codes=codes,
                n_atses=codes.max() + 1,
                observed=np.divide(pooled_reads, pooled_atse_reads, out=np.full(n_junctions, np.nan),
                                   where=pooled_atse_reads > 0))


def entry_values(decoded, entries: dict) -> np.ndarray:
    """The decoded values (cells x all junctions, rows in the order of entries["cells"]) at the observed entries."""
    local_row = {cell: i for i, cell in enumerate(entries["cells"])}
    return decoded[np.array([local_row[cell] for cell in entries["rows"]], dtype=np.int64), entries["columns"]]


def read_weighted_mean(entries: dict, values, weights=None, totals=None) -> np.ndarray:
    """Per junction, the mean of per-entry values weighted by the entries' ATSE reads (NaN without reads). In a cell
    bootstrap, weights (per entry) count how often each entry's cell was drawn and totals are the resampled ATSE
    reads per junction."""
    n_junctions = len(entries["observed"])
    entry_weights = entries["atse_reads"] if weights is None else entries["atse_reads"] * weights
    totals = entries["test_atse_reads"] if totals is None else totals
    weighted = np.bincount(entries["columns"], entry_weights * values, minlength=n_junctions)
    return np.divide(weighted, totals, out=np.full(n_junctions, np.nan), where=totals > 0)


def scored_junctions(entries: dict, settings) -> np.ndarray:
    """The junctions scored: at least min_test_reads TEST reads on their ATSE in the population."""
    return (entries["test_atse_reads"] >= settings["min_test_reads"]) & np.isfinite(entries["observed"])


def read_groups(entries: dict, scored, settings) -> np.ndarray:
    """The TEST-read group of each scored junction (0 = fewest reads, -1 for junctions not scored)."""
    groups = np.full(len(scored), -1)
    ranks = pd.Series(entries["test_atse_reads"][scored]).rank(method="first")
    groups[scored] = pd.qcut(ranks, settings["read_groups"], labels=False).values
    return groups


def atse_sums(entries: dict, population_psi, predicted, junctions) -> np.ndarray:
    """Per ATSE, the running sums of the correlation over the given junctions (n, sum x, sum y, sum xy, sum x^2,
    sum y^2), with x the observed and y the predicted departure from the population PSI."""
    x = (entries["observed"] - population_psi)[junctions]
    y = (predicted - population_psi)[junctions]
    atses, n_atses = entries["atse_codes"][junctions], entries["n_atses"]
    return np.stack([np.bincount(atses, minlength=n_atses).astype(float)]
                    + [np.bincount(atses, w, minlength=n_atses) for w in (x, y, x * y, x * x, y * y)], 1)


def r_of_sums(sums) -> float:
    """r from per-ATSE running sums (summed over ATSEs first)."""
    return pearson_r_from_sums(sums.sum(0))


def atse_bootstrap_samples(entries: dict, scored, settings) -> list:
    """The ATSE-bootstrap resamples: each a sample, with replacement, of the ATSEs with a scored junction."""
    bootstrap = settings["atse_bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    atses = np.unique(entries["atse_codes"][scored])
    return [rng.choice(atses, len(atses), replace=True) for _ in range(bootstrap["n"])]


def cell_bootstrap(entries: dict, settings):
    """For each cell-bootstrap resample (cells drawn with replacement): the observed PSI per junction, the junctions
    scored, and the entry weights (how often each entry's cell was drawn)."""
    bootstrap = settings["cell_bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    n_junctions = len(entries["observed"])
    unique_cells, cell_of_entry = np.unique(entries["rows"], return_inverse=True)
    for _ in range(bootstrap["n"]):
        # How often each entry's cell is drawn
        weights = np.bincount(rng.integers(0, len(unique_cells), len(unique_cells)),
                              minlength=len(unique_cells)).astype(float)[cell_of_entry]

        # The resampled pooled PSI and the junctions scored in it
        reads = np.bincount(entries["columns"], entries["reads"] * weights, minlength=n_junctions)
        atse_reads = np.bincount(entries["columns"], entries["atse_reads"] * weights, minlength=n_junctions)
        observed = np.divide(reads, atse_reads, out=np.full(n_junctions, np.nan), where=atse_reads > 0)
        scored = (atse_reads >= settings["min_test_reads"]) & np.isfinite(observed)
        yield observed, scored, weights, atse_reads


def bootstrap_r(entries: dict, population_psi, by_junction, by_entry, resample) -> float:
    """r of one predictor in one cell-bootstrap resample. A decoder's prediction (by_entry: its values at the observed
    entries) is averaged again over the resampled cells, a pseudobulk (by_entry None) is kept as it is."""
    observed, scored, weights, atse_reads = resample
    predicted = (by_junction if by_entry is None
                 else read_weighted_mean(entries, by_entry, weights=weights, totals=atse_reads))
    x, y = observed[scored] - population_psi[scored], predicted[scored] - population_psi[scored]
    return np.corrcoef(x, y)[0, 1] if y.std() > 0 else np.nan


def decode_from_latents(model, mdata, cells, latents, batch_size: int) -> np.ndarray:
    """Decoded PSI (cells x all junctions) of the given cells with their latent replaced by the given latents (one row
    per cell). The rest of the decoder input (library size, batch) is the cell's own."""
    import torch
    module = model.module
    decoded = np.zeros((len(cells), mdata["splicing"].n_vars))
    for start in range(0, len(cells), batch_size):
        rows = np.arange(start, min(start + batch_size, len(cells)))
        tensors = batch_tensors(model, mdata, cells[rows])
        with torch.no_grad():
            # The cells' own decoder input
            inference = module.inference(**module._get_inference_input(tensors))
            generative_input = module._get_generative_input(tensors, inference)

            # Their latent replaced, then decoded at the latent mean
            latent = torch.as_tensor(latents[rows], device=module.device)
            generative_input["z"], generative_input["qz_m"] = latent, latent
            decoded[rows] = module.generative(**generative_input, use_z_mean=True)["p"].cpu().numpy()
    return decoded


def latent_means(model, mdata, cells, batch_size: int) -> np.ndarray:
    """The joint latent mean (the decoder's qz_m) of the given cells, in batches of consecutive cells."""
    import torch
    module = model.module
    means = []
    for start in range(0, len(cells), batch_size):
        tensors = batch_tensors(model, mdata, cells[start:start + batch_size])
        with torch.no_grad():
            inference = module.inference(**module._get_inference_input(tensors))
            means.append(module._get_generative_input(tensors, inference)["qz_m"].cpu().numpy())
    return np.concatenate(means)


def best_comparator_profile(train: dict, population: str, best: str) -> np.ndarray:
    """The pseudobulk of a comparator from its predictor name: the populations of the same broad cell type in other
    tissues, or the one population named in brackets."""
    if best.startswith("sibling pool"):
        relatives = same_cell_type_elsewhere(train, population)

        assert f"({len(relatives)} types)" in best, best

        return pseudobulk_of(train, relatives)
    return pseudobulk_of(train, [best[best.index("(") + 1: -1]])

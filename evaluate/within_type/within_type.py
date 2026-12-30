"""Shared helper functions for the within-type evaluations: the TRAIN and TEST entries, groups of a tissue-cell type and
a junction, the within-type statistic with its mouse bootstrap and shuffled control, the regression on per-cell
quality covariates, the per-junction ridge, and the expression-neighbor prediction.

The within-type statistic of a predictor is r, pooled over all scored entries, of the observed departure (observed PSI
minus the leave-one-cell-out TEST pseudobulk of the group) with the predicted departure (prediction minus its mean over
the group's cells, weighted by ATSE reads). A predictor that knows only the cell type scores 0.

Settings: evaluation.within_type of config/settings.yaml.
"""
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_layer
from common.celltypes import tissue_cell_types
from common.stats import pearson_r_from_sums

# Settings the scripts take on the command line: option -> path in evaluation.within_type
OPTIONS = {"replicate": ("replicate",), "min_test_cells_per_type": ("min_test_cells_per_type",),
           "min_cells_per_group": ("min_cells_per_group",), "fold_seed": ("atse_folds", "seed"),
           "bootstrap_seed": ("bootstrap", "seed"), "n_bootstrap": ("bootstrap", "n"),
           "donor_halves_seed": ("donor_halves_seed",), "ridge_fit_seed": ("ridge_fit_seed",)}

# Predictor names in the output tables (the figure and the ledger select rows by them)
SPLICEVI = "SpliceVI (i'): joint"
PARTIAL = ", partial on QC"                  # appended to a predictor's name for its partial-on-QC rows
QUALITY_ONLY = "QC-only predictor (ridge on 4 QC covariates)"
SCVI_RIDGE = "ridge on matched scVI latent"
NEIGHBORS = "expression neighbours (scVI)"


def output_prefix(out_dir: str, label: str, settings) -> str:
    """The start of the output file names: <out_dir>/<atlas label>_rep<replicate>."""
    return f"{out_dir}/{label}_rep{settings['replicate']}"


# ----------------------------------------------------------------------------------------------------------------------
# Entries and groups
# ----------------------------------------------------------------------------------------------------------------------
def group_entries(type_of_cell, rows, columns, atse_reads, n_junctions: int, min_cells: int):
    """The group (tissue-cell type and junction) of each entry, and which entries are in groups with at least min_cells
    entries and reads in other cells of the group."""
    _, group = np.unique(type_of_cell[rows].astype(np.int64) * n_junctions + columns, return_inverse=True)
    cells = np.bincount(group)
    group_atse_reads = np.bincount(group, atse_reads)
    return group, (cells[group] >= min_cells) & (group_atse_reads[group] - atse_reads > 0)


def ridge_fit_cells(type_of_cell, n_types: int, target, seed: int, min_per_type: int) -> np.ndarray:
    """The TRAIN cells the ridges are fitted on: all, or about target cells drawn per tissue-cell type in proportion
    to its size (at least min_per_type per type)."""
    if not target:
        return np.ones(len(type_of_cell), bool)

    # Per type, a random draw proportional to its size
    rng = np.random.default_rng(seed)
    chosen = np.zeros(len(type_of_cell), bool)
    for index in range(n_types):
        cells = np.flatnonzero(type_of_cell == index)
        n_chosen = min(len(cells), max(min_per_type, int(round(len(cells) * target / len(type_of_cell)))))
        chosen[rng.choice(cells, n_chosen, replace=False)] = True
    return chosen


def read_train(train_mdata: str, settings, fit_target=None) -> dict:
    """TRAIN reads, the TRAIN pseudobulk of each tissue-cell type, the TRAIN entries (with the departure from their
    type's pseudobulk) of the cells the ridges are fitted on, and the halves of the TRAIN animals."""
    with h5py.File(train_mdata, "r") as handle:
        junction_reads = read_layer(handle, "cell_by_junction_matrix")
        atse_reads = read_layer(handle, "cell_by_cluster_matrix")
        observed = read_layer(handle, "psi_mask")
        obs = read_elem(handle["obs"])

    # TRAIN population PSI of each junction
    n_junctions = junction_reads.shape[1]
    total = np.asarray(atse_reads.sum(0)).ravel()
    population_psi = np.divide(np.asarray(junction_reads.sum(0)).ravel(), total, out=np.zeros(n_junctions),
                               where=total > 0)

    # TRAIN pseudobulk per tissue-cell type (type x junction), the population PSI where a type has no reads
    types, type_of_cell = np.unique(tissue_cell_types(obs), return_inverse=True)
    membership = sp.csr_matrix((np.ones(len(type_of_cell)), (type_of_cell, np.arange(len(type_of_cell)))),
                               shape=(len(types), len(type_of_cell)))
    type_reads, type_atse_reads = (membership @ junction_reads).toarray(), (membership @ atse_reads).toarray()
    pseudobulk = np.where(type_atse_reads > 0, type_reads / np.maximum(type_atse_reads, 1e-12), population_psi[None, :])

    # TRAIN entries with reads, and their departure from the type pseudobulk
    rows, columns = observed.nonzero()
    del observed
    reads = np.asarray(junction_reads[rows, columns]).ravel()
    entry_atse_reads = np.asarray(atse_reads[rows, columns]).ravel()
    has_reads = entry_atse_reads > 0
    rows, columns, reads, entry_atse_reads = (rows[has_reads],
                                              columns[has_reads],
                                              reads[has_reads],
                                              entry_atse_reads[has_reads])
    psi = reads / entry_atse_reads
    departure = psi - pseudobulk[type_of_cell[rows], columns]

    # The cells the ridges are fitted on
    fit_cells = ridge_fit_cells(type_of_cell, len(types), fit_target, settings["ridge_fit_seed"],
                                settings["min_fit_cells_per_type"])
    if fit_target:
        kept = fit_cells[rows]
        rows, columns, reads, entry_atse_reads, departure = (rows[kept],
                                                             columns[kept],
                                                             reads[kept],
                                                             entry_atse_reads[kept],
                                                             departure[kept])

    # Halves of the TRAIN animals: fit on half A, choose settings by the score on half B
    mice = obs["mouse.id"].astype(str).values
    animals = np.unique(mice)
    half_a = set(np.random.default_rng(settings["donor_halves_seed"]).permutation(animals)[: len(animals) // 2])
    in_half_a = np.isin(mice, list(half_a))

    return dict(junction_reads=junction_reads,
                atse_reads=atse_reads,
                n_junctions=n_junctions,
                types=types,
                type_of_cell=type_of_cell,
                pseudobulk=pseudobulk,
                fit_cells=fit_cells,
                rows=rows,
                columns=columns,
                reads=reads,
                entry_atse_reads=entry_atse_reads,
                departure=departure,
                in_half_a=in_half_a,
                half_b_entries=~in_half_a[rows])


def read_test(mdata, train: dict, settings) -> dict:
    """The scored TEST entries (observed, with reads, in tissue-cell types with enough TEST cells and in groups with
    enough cells), their mouse, the observed departure and the TRAIN pseudobulk of their type."""
    splicing = mdata["splicing"]
    n_junctions = train["n_junctions"]

    # Observed TEST entries: their reads, ATSE reads and PSI
    rows, columns = sp.csr_matrix(splicing.layers["psi_mask"]).nonzero()
    reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_junction_matrix"])[rows, columns]).ravel()
    atse_reads = np.asarray(sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"])[rows, columns]).ravel()
    reads, atse_reads = reads.astype(np.float64), atse_reads.astype(np.float64)
    ratio = splicing.layers["junc_ratio"]
    psi = (ratio[rows, columns] if not sp.issparse(ratio)
           else np.asarray(sp.csr_matrix(ratio)[rows, columns]).ravel()).astype(np.float64)
    del ratio

    # Entries with reads in tissue-cell types with enough TEST cells, then in groups with enough cells
    labels = tissue_cell_types(mdata.obs)
    _, type_of_cell = np.unique(labels, return_inverse=True)
    large_type = np.bincount(type_of_cell) >= settings["min_test_cells_per_type"]
    kept = large_type[type_of_cell[rows]] & (atse_reads > 0)
    rows, columns, reads, atse_reads, psi = rows[kept], columns[kept], reads[kept], atse_reads[kept], psi[kept]
    _, kept = group_entries(type_of_cell, rows, columns, atse_reads, n_junctions, settings["min_cells_per_group"])
    rows, columns, reads, atse_reads, psi = rows[kept], columns[kept], reads[kept], atse_reads[kept], psi[kept]

    # Groups, and the observed departure from the leave-one-cell-out TEST pseudobulk of the group
    group, in_group = group_entries(type_of_cell, rows, columns, atse_reads, n_junctions,
                                    settings["min_cells_per_group"])
    _, group = np.unique(np.where(in_group, group, -1), return_inverse=True)
    group_reads = np.bincount(group[in_group], reads[in_group])
    group_atse_reads = np.bincount(group[in_group], atse_reads[in_group])
    observed_departure = np.full(len(rows), np.nan)
    observed_departure[in_group] = psi[in_group] - ((group_reads[group[in_group]] - reads[in_group])
                                                  / (group_atse_reads[group[in_group]] - atse_reads[in_group]))

    # The TRAIN type of each TEST cell (-1 if the type has no TRAIN cells) and its TRAIN pseudobulk at each entry
    train_index = {name: i for i, name in enumerate(train["types"])}
    train_type = np.array([train_index.get(name, -1) for name in labels])

    # Each entry's animal
    mouse_ids, mouse = np.unique(mdata.obs["mouse.id"].astype(str).values[rows], return_inverse=True)

    return dict(n_junctions=n_junctions,
                rows=rows,
                columns=columns,
                atse_reads=atse_reads,
                group=group,
                in_group=in_group,
                group_atse_reads=group_atse_reads,
                observed_departure=observed_departure,
                train_type=train_type,
                pseudobulk=train["pseudobulk"][np.maximum(train_type[rows], 0), columns],
                mouse=mouse,
                n_mice=len(mouse_ids),
                signature=np.array([len(rows), int(rows[::997].sum()), int(columns[::991].sum())]))


def quality_covariates(mdata_path: str, settings) -> pd.DataFrame:
    """Per cell: log library size, log detected genes, log observed junctions and the Scrublet doublet score."""
    import anndata as ad
    import mudata as mu
    import scanpy as sc
    # Expression counts, and the observed junctions per cell
    expression = mu.read_h5ad(mdata_path, "rna")
    counts = sp.csr_matrix(expression.X)
    with h5py.File(mdata_path, "r") as handle:
        observed_junctions = np.asarray((read_layer(handle, "psi_mask") > 0).sum(1)).ravel()

    # The depth covariates
    covariates = pd.DataFrame({
        "log_library_size": np.log1p(np.asarray(expression.obsm["X_library_size"]).ravel()),
        "log_detected_genes": np.log1p(np.asarray((counts > 0).sum(1)).ravel()),
        "log_observed_junctions": np.log1p(observed_junctions)})

    # Scrublet's doublet score on the rounded counts
    doublets = ad.AnnData(X=counts.astype(np.float32))
    doublets.X.data = np.round(doublets.X.data)
    sc.pp.scrublet(doublets, **settings["scrublet"])
    covariates["doublet_score"] = doublets.obs["doublet_score"].values
    return covariates


# ----------------------------------------------------------------------------------------------------------------------
# The within-type statistic
# ----------------------------------------------------------------------------------------------------------------------
class WithinTypeScores:
    """The rows of the output table for one atlas: r of each predictor with its mouse-bootstrap interval and its
    shuffled control, and paired differences. One random generator gives first the mouse resamples, then the
    shuffles in the order the predictors are scored."""

    def __init__(self, label: str, test: dict, settings, shuffle_levels: int = 1):
        """Rows of the atlas labeled label, on the TEST entries test. Draws the mouse resamples first. Each shuffle
        draws shuffle_levels random vectors and uses the first, as the original runs drew one per cell-group level."""
        self.label, self.test, self.settings = label, test, settings
        self.shuffle_levels = shuffle_levels
        bootstrap = settings["bootstrap"]
        self.rng = np.random.default_rng(bootstrap["seed"])
        self.resamples = self.rng.integers(0, test["n_mice"], (bootstrap["n"], test["n_mice"]))
        self.rows, self.sums = [], {}

    def skip_models(self, n_models: int) -> None:
        """Draws and discards the shuffles of n_models predictors scored as is and partial on quality, as the original
        runs scored a model these scripts do not."""
        for _ in range(2 * n_models * self.shuffle_levels):
            self.rng.random(len(self.test["group"]))

    def predicted_departure(self, predicted):
        """The prediction minus its mean over the group's cells, weighted by ATSE reads."""
        test = self.test
        group, in_group = test["group"], test["in_group"]
        group_mean = np.zeros(len(predicted))
        group_mean[in_group] = (np.bincount(group[in_group], test["atse_reads"][in_group] * predicted[in_group])
                              / test["group_atse_reads"])[group[in_group]]
        return predicted - group_mean

    def shuffled(self, values):
        """The values permuted among the entries of each group."""
        groups = np.where(self.test["in_group"], self.test["group"], -1)
        target = np.argsort(groups, kind="stable")
        source = np.lexsort((self.rng.random(len(groups)), groups))
        for _ in range(self.shuffle_levels - 1):
            self.rng.random(len(groups))
        permuted = np.empty_like(values)
        permuted[target] = values[source]
        return permuted

    def mouse_sums(self, x, y, entries):
        """Per mouse, the running sums of the correlation (n, sum x, sum y, sum xy, sum x^2, sum y^2)."""
        mouse, x, y = self.test["mouse"][entries], x[entries], y[entries]
        n_mice = self.test["n_mice"]
        return np.stack([np.bincount(mouse, minlength=n_mice).astype(float)]
                        + [np.bincount(mouse, w, minlength=n_mice) for w in (x, y, x * y, x * x, y * y)], 1)

    def record(self, predictor, x, y, bootstrap=True, **extra) -> dict:
        """Adds the row of one predictor: pooled r, and with bootstrap its 95% mouse-bootstrap interval."""
        entries = self.test["in_group"]

        # Per-mouse sums, kept for the paired differences
        sums = self.mouse_sums(x, y, entries)
        self.sums[predictor] = sums

        # Pooled r, and r over the mouse resamples
        r = pearson_r_from_sums(sums.sum(0))
        samples = (np.array([pearson_r_from_sums(sums[sample].sum(0)) for sample in self.resamples]) if bootstrap
                   else None)

        row = dict(dataset=self.label,
                   level="type",
                   predictor=predictor,
                   subset="all",
                   n_entries=int(entries.sum()),
                   r=r,
                   ci_lo=float(np.nanpercentile(samples, 2.5)) if bootstrap else np.nan,
                   ci_hi=float(np.nanpercentile(samples, 97.5)) if bootstrap else np.nan,
                   **extra)
        self.rows.append(row)
        return row

    def score(self, predictor: str, predicted) -> None:
        """r of a prediction (per TEST entry), after its shuffled control."""
        x, y = self.test["observed_departure"], self.predicted_departure(predicted)
        shuffled = self.record(predictor + " [shuffled]", x, self.shuffled(y), bootstrap=False)
        self.record(predictor, x, y, r_shuffled=shuffled["r"])

    def score_partial_on_quality(self, predictor: str, predicted, quality) -> None:
        """r of a prediction after both departures are regressed, per junction, on the quality covariates centered
        within the group (quality: standardized covariates per entry), after its shuffled control."""
        test = self.test
        group, in_group = test["group"], test["in_group"]
        y = self.predicted_departure(predicted)
        y_shuffled = self.shuffled(y)

        # The quality covariates centered within each group
        centered = np.zeros_like(quality)
        cells_per_group = np.bincount(group[in_group])
        for column in range(quality.shape[1]):
            centered[in_group, column] = quality[in_group, column] - (
                np.bincount(group[in_group], quality[in_group, column]) / cells_per_group)[group[in_group]]

        # Both departures with the quality fit removed, the shuffled control first
        x = self.quality_residual(test["observed_departure"], centered)
        name = predictor + PARTIAL
        shuffled = self.record(name + " [shuffled]", x, self.quality_residual(y_shuffled, centered), bootstrap=False)
        self.record(name, x, self.quality_residual(y, centered), r_shuffled=shuffled["r"])

    def quality_residual(self, values, centered):
        """values minus their least-squares fit, per junction, on the centered quality covariates."""
        test = self.test
        in_group = test["in_group"]
        n_junctions = test["n_junctions"]
        junctions, covariates, kept = test["columns"][in_group], centered[in_group], values[in_group]

        # Per junction: the normal equations of the least-squares fit
        d = covariates.shape[1]
        gram = np.stack([np.bincount(junctions, covariates[:, a] * covariates[:, b], minlength=n_junctions)
                         for a in range(d) for b in range(d)], 1).reshape(n_junctions, d, d)
        moments = np.stack([np.bincount(junctions, covariates[:, a] * kept, minlength=n_junctions)
                            for a in range(d)], 1)

        # The fitted coefficients (with a small ridge) and the residuals
        beta = np.linalg.solve(gram + self.settings["qc_regression_ridge"] * np.eye(d)[None],
                               moments[..., None])[..., 0]
        residual = np.full(len(values), np.nan)
        residual[in_group] = kept - np.einsum("ij,ij->i", covariates, beta[junctions])
        return residual

    def paired_difference(self, first: str, second: str) -> None:
        """Adds the row of r(first) - r(second) with its paired mouse-bootstrap interval."""
        a, b = self.sums[first], self.sums[second]
        samples = np.array([pearson_r_from_sums(a[sample].sum(0)) - pearson_r_from_sums(b[sample].sum(0))
                            for sample in self.resamples])
        self.rows.append(dict(dataset=self.label,
                              level="type",
                              predictor=f"DIFF {first} minus {second}",
                              subset="all",
                              r=pearson_r_from_sums(a.sum(0)) - pearson_r_from_sums(b.sum(0)),
                              ci_lo=float(np.nanpercentile(samples, 2.5)),
                              ci_hi=float(np.nanpercentile(samples, 97.5))))


# ----------------------------------------------------------------------------------------------------------------------
# Predictions from a representation of the cells, fitted on TRAIN and chosen by the score on TRAIN half B
# ----------------------------------------------------------------------------------------------------------------------
def train_half_b_r(train: dict, predicted, settings) -> float:
    """The within-type r on the TRAIN half-B entries (groups of a tissue-cell type and a junction)."""
    entries = train["half_b_entries"]
    rows, columns = train["rows"][entries], train["columns"][entries]
    reads, atse_reads = train["reads"][entries], train["entry_atse_reads"][entries]

    # Groups (tissue-cell type and junction) with enough cells
    group, in_group = group_entries(train["type_of_cell"], rows, columns, atse_reads, train["n_junctions"],
                                 settings["min_cells_per_group"])
    _, group = np.unique(np.where(in_group, group, -1), return_inverse=True)
    group_reads, group_atse_reads = (np.bincount(group[in_group], reads[in_group]),
                                     np.bincount(group[in_group], atse_reads[in_group]))

    # Observed departure from the leave-one-cell-out group PSI, predicted departure from the group mean
    observed = reads[in_group] / atse_reads[in_group] - ((group_reads[group[in_group]] - reads[in_group])
                                                       / (group_atse_reads[group[in_group]] - atse_reads[in_group]))
    departure = predicted[in_group] - (np.bincount(group[in_group], atse_reads[in_group] * predicted[in_group])
                                      / group_atse_reads)[group[in_group]]
    return float(np.corrcoef(observed, departure)[0, 1])


def center_by_type(train: dict, test: dict, train_values, test_values):
    """A representation standardized on the fitting cells and centered on each TRAIN type's mean."""
    # Standardized on the fitting cells
    fit = train["fit_cells"]
    mean, sd = train_values[fit].mean(0), train_values[fit].std(0) + 1e-8
    train_z, test_z = (train_values - mean) / sd, (test_values - mean) / sd

    # Each TRAIN type's mean (zero for a type without fitting cells), subtracted from its cells
    type_of_cell = train["type_of_cell"]
    type_means = np.vstack([train_z[(type_of_cell == index) & fit].mean(0) if ((type_of_cell == index) & fit).any()
                            else np.zeros(train_z.shape[1]) for index in range(len(train["types"]))])
    return train_z - type_means[type_of_cell], test_z - type_means[np.maximum(test["train_type"], 0)]


def ridge_fit(train: dict, representation, entries, lambdas, settings) -> dict:
    """{lambda: junctions x dimensions}: per junction, the ridge of the TRAIN departure on the representation,
    weighted by ATSE reads, over the given TRAIN entries."""
    rows, columns = train["rows"][entries], train["columns"][entries]
    departure, weights = train["departure"][entries], train["entry_atse_reads"][entries]

    # Entries sorted by junction, with each junction's range
    order = np.argsort(columns, kind="stable")
    rows, columns, departure, weights = rows[order], columns[order], departure[order], weights[order]
    bounds = np.searchsorted(columns, np.arange(train["n_junctions"] + 1))
    d = representation.shape[1]
    coefficients = {penalty: np.zeros((train["n_junctions"], d)) for penalty in lambdas}
    identity = np.eye(d)

    # Per junction with enough entries: the weighted ridge for every penalty
    for junction in range(train["n_junctions"]):
        first, last = bounds[junction], bounds[junction + 1]
        if last - first < settings["min_entries_per_ridge"]:
            continue
        z, w = representation[rows[first:last]], weights[first:last]
        gram, moment = (z * w[:, None]).T @ z, (z * w[:, None]).T @ departure[first:last]
        for penalty in lambdas:
            coefficients[penalty][junction] = np.linalg.solve(gram + penalty * identity, moment)
    return coefficients


def ridge_predict(coefficients, representation, rows, columns, base) -> np.ndarray:
    """The ridge prediction at entries: the type pseudobulk plus the fitted departure, clipped to [0, 1]."""
    return np.clip(base + np.einsum("ij,ij->i", representation[rows], coefficients[columns]), 0, 1)


def ridge_by_cv(scores: WithinTypeScores, train: dict, name: str, train_values, test_values, settings,
                grid: list) -> tuple:
    """The ridge on a representation with the penalty chosen by the score on TRAIN half B (fitted on half A), then
    refitted on all fitting cells. Adds the CV rows to grid and returns (predictor name, TEST prediction)."""
    test = scores.test
    train_z, test_z = center_by_type(train, test, train_values, test_values)

    # Fitted on TRAIN half A, scored on half B for each penalty
    half_b = train["half_b_entries"]
    on_half_a = ridge_fit(train, train_z, train["in_half_a"][train["rows"]], settings["ridge_lambdas"], settings)
    rows = []
    for penalty in settings["ridge_lambdas"]:
        predicted = ridge_predict(on_half_a[penalty], train_z, train["rows"][half_b], train["columns"][half_b],
                                  train["pseudobulk"][train["type_of_cell"][train["rows"][half_b]],
                                                      train["columns"][half_b]])
        rows.append(dict(dataset=scores.label, predictor=name, setting=f"lambda={penalty:g}",
                         cv_r_trainB=train_half_b_r(train, predicted, settings)))

    # The best penalty, refitted on all fitting cells and applied to TEST
    best = max(rows, key=lambda row: row["cv_r_trainB"])
    best["chosen"] = True
    grid.extend(rows)
    penalty = float(best["setting"].split("=")[1])
    coefficients = ridge_fit(train, train_z, np.ones(len(train["rows"]), bool), [penalty], settings)[penalty]
    return (f"{name} ({best['setting']}, CV on TRAIN donors)",
            ridge_predict(coefficients, test_z, test["rows"], test["columns"], test["pseudobulk"]))


def neighbor_prediction(train: dict, train_latent, query_latent, query_type, entry_cell, entry_column, pool,
                         n_neighbors: int, kappa: float, settings) -> np.ndarray:
    """Per query entry: the read-pooled PSI of the n_neighbors nearest same-type pool cells (TRAIN) in the latent,
    with the TRAIN type pseudobulk added as kappa pseudo-reads. entry_cell indexes the query cells."""
    from sklearn.neighbors import NearestNeighbors
    predicted = np.zeros(len(entry_cell))
    entry_type = query_type[entry_cell]
    type_of_cell = train["type_of_cell"]
    batch = settings["neighbor_query_batch"]

    for index in np.unique(query_type):
        if index < 0:
            continue

        # The type's pool cells (TRAIN) and query cells
        pool_cells = np.flatnonzero((type_of_cell == index) & pool)
        query_cells = np.flatnonzero(query_type == index)
        k = min(n_neighbors, len(pool_cells))
        if k == 0 or len(query_cells) == 0:
            continue

        # The pool cells' reads, and a neighbor search in their latent
        pool_reads = train["junction_reads"][pool_cells].toarray().astype(np.float32)
        pool_atse_reads = train["atse_reads"][pool_cells].toarray().astype(np.float32)
        search = NearestNeighbors(n_neighbors=k).fit(train_latent[pool_cells])

        # The type's entries, and each query cell's position within the type
        type_entries = np.flatnonzero(entry_type == index)
        position = -np.ones(len(query_latent), np.int64)
        position[query_cells] = np.arange(len(query_cells))

        for start in range(0, len(query_cells), batch):
            # The reads of each query cell's neighbors, summed
            cells = query_cells[start:start + batch]
            neighbors = search.kneighbors(query_latent[cells], return_distance=False)
            weights = np.zeros((len(cells), len(pool_cells)), np.float32)
            np.put_along_axis(weights, neighbors, 1.0, axis=1)
            pooled_reads, pooled_atse_reads = weights @ pool_reads, weights @ pool_atse_reads

            # The entries of this batch of query cells
            entry_position = position[entry_cell[type_entries]]
            entries = type_entries[(entry_position >= start) & (entry_position < start + len(cells))]
            local, columns = position[entry_cell[entries]] - start, entry_column[entries]

            # Pooled PSI shrunk toward the type pseudobulk with kappa pseudo-reads
            prior = train["pseudobulk"][index, columns]
            predicted[entries] = ((pooled_reads[local, columns] + kappa * prior)
                                  / (pooled_atse_reads[local, columns] + kappa))

        del pool_reads, pool_atse_reads
    return predicted

"""The measures of Figure 1's tests on a latent space of the TEST cells: cell-type kNN accuracy, and how well
planted cells can be told apart from the others (out-of-fold AUROC, its interval over animals and a permutation chance
level). Every fold holds whole animals, so no animal is on both sides of a fold. Embeddings are scored in double
precision with a stable assignment of animals to folds.

Every measure takes the test settings as `settings` (config/settings.yaml, evaluation.latents, with any command-line
overrides).

replicate_files finds the exported embeddings of a model's replicates.
"""
import glob
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def replicate_files(embeddings_dir: str, prefix: str, model: str) -> list:
    """(replicate, path) of every replicate of a model: rep1 is the main fit, the others are in reps/."""
    files = [("rep1", os.path.join(embeddings_dir, f"{prefix}_{model}.npz"))]
    for path in sorted(glob.glob(os.path.join(embeddings_dir, "reps", f"{prefix}_{model}_rep*.npz"))):
        files.append((os.path.basename(path)[len(prefix) + len(model) + 2:-len(".npz")], path))
    return [(replicate, path) for replicate, path in files if os.path.exists(path)]


class StableGroupKFold:
    """K folds of whole groups (animals), as scikit-learn's GroupKFold: groups, largest first, each go to the fold with
    the fewest samples so far. Groups of equal size are taken in sorted order of their names (a stable sort), so the
    folds are the same in every process and on every CPU type, which scikit-learn's unstable sort does not ensure."""

    def __init__(self, n_splits: int):
        """Splits into n_splits folds."""
        self.n_splits = n_splits

    def split(self, groups):
        """Yields (train rows, test rows) for each fold."""
        _, group_of_row = np.unique(np.asarray(groups), return_inverse=True)
        group_sizes = np.bincount(group_of_row)

        # Each group, largest first, to the fold with the fewest samples so far
        fold_sizes, fold_of_group = np.zeros(self.n_splits), np.zeros(len(group_sizes), int)
        for group in np.argsort(-group_sizes, kind="stable"):
            fold = int(np.argmin(fold_sizes))
            fold_sizes[fold] += group_sizes[group]
            fold_of_group[group] = fold

        rows = np.arange(len(group_of_row))
        for fold in range(self.n_splits):
            yield rows[fold_of_group[group_of_row] != fold], rows[fold_of_group[group_of_row] == fold]


def knn_fold_predictions(embedding, cell_types, animals, settings):
    """For each fold: its test cells and whether the cell-type kNN (fitted on the other folds, the embedding
    standardized on them) predicts each one's cell type correctly."""
    embedding = np.asarray(embedding, np.float64)
    for train, test in StableGroupKFold(settings["n_folds"]).split(animals):
        scaler = StandardScaler().fit(embedding[train])
        classifier = KNeighborsClassifier(settings["knn_neighbors"], n_jobs=settings["threads"])
        classifier.fit(scaler.transform(embedding[train]), cell_types[train])
        yield test, classifier.predict(scaler.transform(embedding[test])) == cell_types[test]


def knn_fold_accuracies(embedding, cell_types, animals, settings) -> list:
    """Cell-type kNN accuracy on each fold's test cells."""
    return [correct.mean() for _, correct in knn_fold_predictions(embedding, cell_types, animals, settings)]


def knn_correct_cells(embedding, cell_types, animals, settings) -> np.ndarray:
    """Per cell, whether the cell-type kNN of the fold holding it out predicts its cell type correctly."""
    correct = np.zeros(len(cell_types), bool)
    for test, fold_correct in knn_fold_predictions(embedding, cell_types, animals, settings):
        correct[test] = fold_correct
    return correct


def out_of_fold_probabilities(embedding, planted, animals, settings) -> np.ndarray:
    """Each cell's probability of being planted, from a logistic regression fitted on the other folds."""
    embedding = np.asarray(embedding, np.float64)
    probabilities = np.zeros(len(planted))
    for train, test in StableGroupKFold(settings["n_folds"]).split(animals):
        scaler = StandardScaler().fit(embedding[train])
        model = LogisticRegression(max_iter=settings["logistic_max_iter"])
        model.fit(scaler.transform(embedding[train]), planted[train])
        probabilities[test] = model.predict_proba(scaler.transform(embedding[test]))[:, 1]
    return probabilities


def auroc_interval(planted, probabilities, animals, settings):
    """The 95% interval of the AUROC over resamples of whole animals (with replacement). The random generator is
    seeded anew every time, so the interval does not depend on what was computed before."""
    rng = np.random.default_rng(settings["bootstrap"]["seed"])
    animal_ids = np.unique(animals)
    rows_of = {animal: np.flatnonzero(animals == animal) for animal in animal_ids}

    # The AUROC of each resample of animals that holds both planted and other cells
    resampled = []
    for _ in range(settings["bootstrap"]["n"]):
        rows = np.concatenate([rows_of[animal] for animal in rng.choice(animal_ids, len(animal_ids))])
        if len(np.unique(planted[rows])) == 2:
            resampled.append(roc_auc_score(planted[rows], probabilities[rows]))
    return float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))


def permutation_chance(embedding, planted, animals, groups, settings):
    """The AUROC reached when the planted labels are permuted within each group (cell type and animal), as the 95th
    percentile and the mean over the permutations. Seeded anew every time, as auroc_interval."""
    rng = np.random.default_rng(settings["permutations"]["seed"])
    group_rows = [np.flatnonzero(groups == group) for group in np.unique(groups)]

    # Each permutation shuffles the labels within every group, then refits the classifier
    aurocs = []
    for _ in range(settings["permutations"]["n"]):
        permuted = planted.copy()
        for rows in group_rows:
            permuted[rows] = planted[rng.permutation(rows)]
        aurocs.append(roc_auc_score(permuted, out_of_fold_probabilities(embedding, permuted, animals, settings)))
    return float(np.quantile(aurocs, 0.95)), float(np.mean(aurocs))


def planted_auroc(embedding, planted, animals, groups, delta: float, settings) -> tuple:
    """How well planted cells are told apart from the others at one shift: the out-of-fold AUROC, its 95% interval
    over animals and, at the chance shift (settings chance_delta), the permutation chance level within groups.
    Returns the measures (auroc, ci_lo, ci_hi, chance95, chance_mean) and the out-of-fold probabilities."""
    probabilities = out_of_fold_probabilities(embedding, planted, animals, settings)
    low, high = auroc_interval(planted, probabilities, animals, settings)

    # The chance level at the chance shift only
    chance95, chance_mean = np.nan, np.nan
    if delta == settings["chance_delta"]:
        chance95, chance_mean = permutation_chance(embedding, planted, animals, groups, settings)

    return dict(auroc=roc_auc_score(planted, probabilities),
                ci_lo=low,
                ci_hi=high,
                chance95=chance95,
                chance_mean=chance_mean), probabilities


def score_latent_space(embeddings: dict, cell_types, animals, planted, identity: dict, settings) -> dict:
    """Every measure of one latent space. embeddings maps each input name ("real", "contentonly", "popavg",
    "planted_d<shift>") to a cells x dimensions array, and identity holds the columns naming the latent space.
    Returns the rows of the four tables knn (one row), knn_folds, planted (one row per shift) and planted_per_mouse."""
    # Cell-type kNN accuracy on the real input and the two inputs without cell-specific junction usage
    knn_row, fold_rows = dict(identity), []
    for name in ("real", "contentonly", "popavg"):
        accuracies = knn_fold_accuracies(embeddings[name], cell_types, animals, settings)
        fold_rows += [dict(identity, input=name, fold=i + 1, accuracy=a) for i, a in enumerate(accuracies)]
        knn_row[f"knn_{name}"] = float(np.mean(accuracies))
    knn_row["drop_contentonly"] = knn_row["knn_real"] - knn_row["knn_contentonly"]
    knn_row["drop_popavg"] = knn_row["knn_real"] - knn_row["knn_popavg"]

    # Planted vs other cells at each shift: pooled AUROC, its interval, the chance level (one shift) and per animal
    groups = np.char.add(np.char.add(cell_types, "||"), animals)
    planted_rows, mouse_rows = [], []
    for delta in settings["planted_deltas"]:
        measures, probabilities = planted_auroc(embeddings[f"planted_d{delta}"], planted, animals, groups, delta,
                                                settings)
        planted_rows.append(dict(identity, delta=delta, **measures))

        # Per animal with both planted and other cells
        for animal in np.unique(animals):
            rows = animals == animal
            if len(np.unique(planted[rows])) == 2:
                mouse_rows.append(dict(identity, delta=delta, mouse=animal, cells_n=int(rows.sum()),
                                       auroc=roc_auc_score(planted[rows], probabilities[rows])))
    return dict(knn=[knn_row], knn_folds=fold_rows, planted=planted_rows, planted_per_mouse=mouse_rows)

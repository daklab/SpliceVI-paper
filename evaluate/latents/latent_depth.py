"""How much of the agreement between SpliceVI's splicing and expression latent spaces within a cell type is sequencing
depth (the latent overlap supplementary figure and its numbers), for one dataset.

Per cell type with enough TEST cells, repeated random subsamples of the same size are drawn, and in each:
    depth readout   the cross-validated R^2 of log library size, log detected junctions and log junction reads from the
                    splicing latent, the expression latent and scVI's latent (ridge, folds of whole animals)
    neighbors      the 15 nearest cells in the splicing and in the expression latent space: their overlap, and how
                    far in depth the neighbors found by only one of the two (or by both, or 15 random cells) are from
                    the cell
    depth removed   the overlap again after regressing depth out of both latent spaces (linearly, and with squares and
                    the product), and with neighbors searched only within the cell's depth quintile
The values are averaged over subsamples per cell type and then over cell types (weighted by cells). A cell type is a
tissue | cell type in TMS and an AB subclass.

    latent   SpliceVI's expression latent space of the TEST cells (posterior means) -> <DS>_expression_latent.npz
    score    the tables -> <DS>_per_type.tsv, <DS>_overall.tsv

Inputs: the TEST MuData, the SpliceVI replicate (latent), and the exported embeddings of export_latents.py (splicing
latent of SpliceVI, scVI's latent, on the real input).

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/latent_depth.py latent --dataset TMS --test_mdata <test .h5mu> --model_dir <SpliceVI> \\
        --out_dir <dir>
    python evaluate/latents/latent_depth.py score --dataset TMS --test_mdata <test .h5mu> --embeddings_dir <dir> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.arrays import read_h5mu_element, read_layer
from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.scoring import StableGroupKFold

TAG = "LATENT DEPTH"
SETTINGS = setting("evaluation.latents.depth")
NEIGHBOR_CLASSES = ("spl_only", "expr_only", "shared", "random")


def cell_types(obs, dataset: str) -> np.ndarray:
    """The cell type of each cell: the AB subclass (cell_ontology_class without its cluster number), or TMS tissue |
    cell_ontology_class."""
    if dataset == "AB":
        return obs["cell_ontology_class"].astype(str).str.replace(r"^\d+_", "", regex=True).values
    return (obs["tissue"].astype(str) + " | " + obs["cell_ontology_class"].astype(str)).values


def expression_latent(arguments) -> None:
    """SpliceVI's expression latent space (posterior means) of every TEST cell."""
    import torch
    from common.splicevi_models import load_splicevi, read_model_mudata
    mdata = read_model_mudata(arguments.test_mdata)
    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))

    # Posterior means of the expression latent space
    with torch.no_grad():
        latent = np.asarray(model.get_latent_representation(adata=mdata, modality="expression",
                                                            indices=np.arange(mdata.n_obs), give_mean=True))
    np.savez_compressed(os.path.join(arguments.out_dir, f"{arguments.dataset}_expression_latent.npz"),
                        cells=mdata.obs_names.values.astype(str), expression=latent)
    log(TAG, f"{arguments.dataset}: expression latent of {mdata.n_obs:,} TEST cells")


def depth_inputs(arguments) -> dict:
    """The latent spaces (double precision), cell types, animals, and per cell the library size (rna X row sum), the
    detected junctions and the junction reads."""
    import h5py

    # The TEST cells' junction reads, expression counts and labels
    with h5py.File(arguments.test_mdata, "r") as handle:
        junction_reads = read_layer(handle, "cell_by_junction_matrix")
        counts = read_layer(handle, "X", modality="rna")
    obs = read_h5mu_element(arguments.test_mdata, "obs")
    cells = obs.index.astype(str).values

    # The latent spaces, all in the TEST file's cell order
    splicevi = np.load(os.path.join(arguments.embeddings_dir, f"{arguments.dataset}_devp.npz"), allow_pickle=True)
    scvi = np.load(os.path.join(arguments.embeddings_dir, f"{arguments.dataset}_scvi.npz"), allow_pickle=True)
    expression = np.load(os.path.join(arguments.out_dir, f"{arguments.dataset}_expression_latent.npz"))
    for name, data in (("SpliceVI", splicevi), ("scVI", scvi), ("expression latent", expression)):
        assert np.array_equal(data["cells"].astype(str), cells), f"{name}: TEST cell order differs"

    # Depth per cell: library size, detected junctions and junction reads
    library = np.asarray(sp.csr_matrix(counts).sum(1)).ravel()
    detected = np.asarray((junction_reads > 0).sum(1)).ravel().astype(float)
    reads = np.asarray(junction_reads.sum(1)).ravel()

    assert (detected > 0).all() and (library > 0).all()

    return dict(types=cell_types(obs, arguments.dataset),
                mice=obs["mouse.id"].astype(str).values,
                splicing=np.asarray(splicevi["splicing__real"], np.float64),
                expression=np.asarray(expression["expression"], np.float64),
                scvi=np.asarray(scvi["expression__real"], np.float64),
                log_library=np.log(library.astype(float)),
                log_detected=np.log(detected),
                log_reads=np.log(reads))


def nearest(latent, k: int, allowed=None) -> np.ndarray:
    """The k nearest other cells of each cell (Euclidean), optionally only among cells with the same label."""
    distances = ((latent[:, None, :] - latent[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(distances, np.inf)
    if allowed is not None:
        distances[allowed[:, None] != allowed[None, :]] = np.inf
    return np.argsort(distances, 1, kind="stable")[:, :k]


def overlap(first, second) -> float:
    """The mean share of a cell's neighbors in one space that are also its neighbors in the other."""
    return float(((first[:, :, None] == second[:, None, :]).any(2).sum(1) / first.shape[1]).mean())


def residual(latent, covariates) -> np.ndarray:
    """The latent space minus its least-squares fit on the covariates and an intercept."""
    design = np.column_stack([np.ones(len(covariates)), covariates])
    coefficients, *_ = np.linalg.lstsq(design, latent, rcond=None)
    return latent - design @ coefficients


def cross_validated_r2(latent, target, folds, settings) -> float:
    """R^2 of a ridge (standardized, penalty by internal CV) of the target on the latent, pooled over held-out cells."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    alphas = np.logspace(*settings["ridge_alphas"])
    predicted = np.empty_like(target)
    for train, test in folds:
        predicted[test] = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(latent[train],
                                                                                    target[train]).predict(latent[test])
    return 1 - ((target - predicted) ** 2).sum() / ((target - target.mean()) ** 2).sum()


def neighbor_depth(expression_neighbors, splicing_neighbors, depth, rng, k: int) -> dict:
    """Per class of neighbor (splicing only, expression only, both, k random cells), the mean |depth difference| from
    the cell over all pairs, for each depth column."""
    differences = {name: [] for name in NEIGHBOR_CLASSES}
    n = len(expression_neighbors)
    for i in range(n):
        # Neighbors in splicing only, in expression only, and in both
        in_expression, in_splicing = set(expression_neighbors[i]), set(splicing_neighbors[i])
        for name, others in (("spl_only", in_splicing - in_expression),
                             ("expr_only", in_expression - in_splicing),
                             ("shared", in_splicing & in_expression)):
            if others:
                differences[name].append(np.abs(depth[list(others)] - depth[i]))

        # k random other cells as a reference
        random_cells = rng.choice(np.delete(np.arange(n), i), k, replace=False)
        differences["random"].append(np.abs(depth[random_cells] - depth[i]))

    return {name: (np.vstack(values).mean(0) if values else np.full(depth.shape[1], np.nan))
            for name, values in differences.items()}


def score_subsample(cells, data: dict, rng, settings) -> dict:
    """The measures of one subsample of cells."""
    k = settings["neighbors"]
    splicing, expression = data["splicing"][cells], data["expression"][cells]
    depth = np.c_[data["log_library"][cells], data["log_detected"][cells]]
    mice = data["mice"][cells]
    row = {}

    # Depth readout from each latent space, folds of whole animals
    n_mice = len(np.unique(mice))
    if n_mice >= 2:
        folds = list(StableGroupKFold(min(settings["max_folds"], n_mice)).split(mice))
        for target_name, target in (("loglib", data["log_library"][cells]),
                                    ("logdetj", data["log_detected"][cells]),
                                    ("logjreads", data["log_reads"][cells])):
            for latent_name, latent in (("splicing", splicing),
                                        ("expression", expression),
                                        ("scvi", data["scvi"][cells])):
                row[f"r2_{target_name}_{latent_name}"] = cross_validated_r2(latent, target, folds, settings)
    row["n_mice_sub"] = n_mice

    # Neighbors in both spaces, and how far in depth each class of neighbor is
    by_expression, by_splicing = nearest(expression, k), nearest(splicing, k)
    row["ov_raw"] = overlap(by_expression, by_splicing)
    for name, values in neighbor_depth(by_expression, by_splicing, depth, rng, k).items():
        row[f"dlib_{name}"], row[f"ddetj_{name}"] = values

    # Depth regressed out linearly
    by_expression, by_splicing = nearest(residual(expression, depth), k), nearest(residual(splicing, depth), k)
    row["ov_resid"] = overlap(by_expression, by_splicing)
    for name, values in neighbor_depth(by_expression, by_splicing, depth, rng, k).items():
        row[f"resid_dlib_{name}"], row[f"resid_ddetj_{name}"] = values

    # Depth regressed out with squares and the product
    squares = np.c_[depth, depth ** 2, depth[:, 0] * depth[:, 1]]
    row["ov_resid_poly2"] = overlap(nearest(residual(expression, squares), k), nearest(residual(splicing, squares), k))

    # Neighbors only within depth quintiles, their chance level, and with the splicing latent shuffled
    score = ((depth - depth.mean(0)) / depth.std(0)).mean(1)
    bins = np.searchsorted(np.quantile(score, np.linspace(0, 1, settings["depth_bins"] + 1)[1:-1]), score, side="right")
    row["ov_bin5"] = overlap(nearest(expression, k, allowed=bins), nearest(splicing, k, allowed=bins))
    row["null_bin5"] = float(np.mean([k / (np.sum(bins == bins[i]) - 1) for i in range(len(bins))]))
    row["ov_bin5_shuffle"] = overlap(nearest(expression, k, allowed=bins),
                                     nearest(splicing[rng.permutation(len(cells))], k, allowed=bins))
    return row


def score(arguments, settings) -> None:
    """The per-type and overall tables."""
    from scipy.stats import spearmanr
    data = depth_inputs(arguments)

    # Cell types with enough TEST cells
    counts = pd.Series(data["types"]).value_counts()
    types = counts[counts >= settings["min_type_cells"]].index.tolist()
    log(TAG, f"{arguments.dataset}: {len(data['types']):,} TEST cells, {len(types)} cell types")

    # Per type: the measures averaged over random subsamples
    rng = np.random.default_rng(settings["seed"])
    rows = []
    for cell_type in types:
        cells = np.flatnonzero(data["types"] == cell_type)
        samples = [score_subsample(cells[rng.choice(len(cells), settings["subsample"], replace=False)], data, rng,
                                   settings) for _ in range(settings["reps"])]
        means = pd.DataFrame(samples).mean().to_dict()
        rows.append(dict(dataset=arguments.dataset,
                         type=cell_type,
                         n_cells=len(cells),
                         n_mice=len(np.unique(data["mice"][cells])),
                         reps=settings["reps"],
                         **means))
        log(TAG, f"{cell_type}: overlap {means['ov_raw']:.3f}, depth regressed {means['ov_resid']:.3f}")

    # Overlap above chance, ranks, and the types in order of overlap
    table = pd.DataFrame(rows)
    null = settings["neighbors"] / (settings["subsample"] - 1)
    table["ex_raw"] = (table.ov_raw - null) / (1 - null)
    table["ex_resid"] = (table.ov_resid - null) / (1 - null)
    table["ex_bin5"] = (table.ov_bin5 - table.null_bin5) / (1 - table.null_bin5)
    for column in ("ov_raw", "ov_resid", "ov_resid_poly2", "ex_bin5"):
        table[f"rank_{column}"] = table[column].rank(method="first").astype(int)
    table = table.sort_values("ov_raw", kind="stable").reset_index(drop=True)
    table.to_csv(os.path.join(arguments.out_dir, f"{arguments.dataset}_per_type.tsv"), sep="\t", index=False,
                 float_format="%.5g")

    # Cell-weighted means over types, medians of the R^2, the null, and rank agreement with the raw overlap
    weights = table.n_cells.values
    numeric = [c for c in table.columns if c not in ("dataset", "type") and table[c].dtype.kind == "f"]
    overall = [dict(dataset=arguments.dataset,
                    metric=c,
                    scope="cell-weighted mean over types",
                    value=float(np.average(table[c], weights=weights)))
               for c in numeric]
    overall += [dict(dataset=arguments.dataset,
                     metric=c,
                     scope="median over types",
                     value=float(table[c].median()))
                for c in numeric if c.startswith("r2_")]
    overall.append(dict(dataset=arguments.dataset,
                        metric="null_raw",
                        scope="analytic",
                        value=null))
    for column in ("ov_resid", "ov_resid_poly2", "ex_bin5"):
        overall.append(dict(dataset=arguments.dataset,
                            metric=f"spearman_types(ov_raw, {column})",
                            scope=f"across {len(table)} types",
                            value=float(spearmanr(table.ov_raw, table[column])[0])))
    pd.DataFrame(overall).to_csv(os.path.join(arguments.out_dir, f"{arguments.dataset}_overall.tsv"), sep="\t",
                                 index=False, float_format="%.5g")
    log(TAG, "done")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["latent", "score"])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_dir", help="latent: the SpliceVI replicate")
    parser.add_argument("--embeddings_dir", help="score: the exported embeddings (<DS>_devp.npz, <DS>_scvi.npz)")
    parser.add_argument("--reps", type=int, default=SETTINGS["reps"],
                        help=f"subsamples per cell type (default {SETTINGS['reps']}, evaluation.latents.depth.reps)")
    arguments = parser.parse_args()

    needed = {"latent": "model_dir", "score": "embeddings_dir"}[arguments.step]
    if not getattr(arguments, needed):
        parser.error(f"{arguments.step} needs --{needed}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    settings = dict(SETTINGS, reps=arguments.reps)
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_latent_depth_{arguments.step}_{arguments.dataset}.json", settings=settings)
    if arguments.step == "latent":
        expression_latent(arguments)
    else:
        score(arguments, settings)


if __name__ == "__main__":
    main()

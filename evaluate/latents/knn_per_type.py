"""Cell-type kNN accuracy per cell type, SpliceVI's joint latent space against scVI's (Figure 1g and its numbers), for
one atlas.

Each replicate's TEST embedding is scored as in score_latents.py (15 neighbors on the standardized embedding, folds of
whole animals), and each cell is counted as correct or not by the fold that holds it out. Per cell type and model the
accuracy is averaged over the three replicates. Among the cell types with at least min_cells TEST cells, SpliceVI is
higher than scVI where its mean is above scVI's by more than the tie margin, lower where it is below by more, and tied
otherwise.

Inputs: the exported embeddings (export_latents.py), <dataset>_<model>.npz for replicate 1 and
reps/<dataset>_<model>_rep<k>.npz for the others. Outputs in out_dir:
    knn_per_type_<dataset>.tsv           accuracy per model, replicate and cell type
    knn_per_type_<dataset>_summary.tsv   per SpliceVI model, the cell types higher, lower and tied against scVI
    run_info_knn_per_type_<dataset>.json

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/knn_per_type.py --dataset TMS --embeddings_dir <dir> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.latents.scoring import knn_correct_cells, replicate_files

TAG = "KNN PER TYPE"
SETTINGS = setting("evaluation.latents")


def accuracy_per_type(embeddings_dir: str, dataset: str, settings) -> pd.DataFrame:
    """kNN accuracy per model, replicate and cell type, the cells and their order checked equal in every file."""
    per_type = settings["per_type"]

    # The cell types and animals, from the reference model's first file
    reference = np.load(replicate_files(embeddings_dir, dataset, per_type["reference"])[0][1], allow_pickle=True)
    cell_types, animals = reference["label"].astype(str), reference["mouse"].astype(str)

    rows = []
    for model in per_type["models"] + [per_type["reference"]]:
        key = "expression__real" if model in settings["expression_only"] else "joint__real"
        files = replicate_files(embeddings_dir, dataset, model)

        assert [replicate for replicate, _ in files] == [f"rep{r}" for r in per_type["replicates"]], files

        for replicate, path in files:
            data = np.load(path, allow_pickle=True)

            assert np.array_equal(data["label"].astype(str), cell_types), path
            assert np.array_equal(data["mouse"].astype(str), animals), path

            # Which cells kNN classifies correctly, then the share per cell type
            correct = knn_correct_cells(data[key], cell_types, animals, settings)
            accuracy = pd.Series(correct).groupby(cell_types).mean()
            rows += [dict(model=settings["models"][model],
                          replicate=replicate,
                          type=cell_type,
                          n_cells=int((cell_types == cell_type).sum()),
                          knn=value)
                     for cell_type, value in accuracy.items()]
            log(TAG, f"{settings['models'][model]} {replicate}: overall {correct.mean():.4f}")
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame, settings) -> pd.DataFrame:
    """Per SpliceVI model, the cell types (with enough cells) where its mean accuracy is higher, lower or tied
    against scVI's."""
    per_type = settings["per_type"]

    # Mean and range over replicates, per model and cell type
    means = table.groupby(["model", "type"]).agg(n_cells=("n_cells", "first"),
                                                 mean=("knn", "mean"),
                                                 min=("knn", "min"),
                                                 max=("knn", "max")).reset_index()
    scvi = means[means.model == settings["models"][per_type["reference"]]].set_index("type")

    # Per model: types with enough cells where it is higher, lower or tied against scVI
    rows = []
    for model in per_type["models"]:
        own = means[means.model == settings["models"][model]].set_index("type")
        difference = (own["mean"] - scvi["mean"])[own.n_cells >= per_type["min_cells"]]
        tie = per_type["tie_margin"]
        rows.append(dict(model=settings["models"][model],
                         vs=per_type["reference_description"],
                         types=len(difference),
                         higher=int((difference > tie).sum()),
                         lower=int((difference < -tie).sum()),
                         tied=int((difference.abs() <= tie).sum()),
                         higher_strict=int((difference > 0).sum())))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=list(SETTINGS["datasets"]),
                        help="embedding file prefix (TMS or AB)")
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_cells", type=int, default=SETTINGS["per_type"]["min_cells"],
                        help=f"default {SETTINGS['per_type']['min_cells']} (evaluation.latents.per_type.min_cells)")
    parser.add_argument("--tie_margin", type=float, default=SETTINGS["per_type"]["tie_margin"],
                        help=f"default {SETTINGS['per_type']['tie_margin']} (evaluation.latents.per_type.tie_margin)")
    return parser.parse_args()


def main():
    """Scores every replicate per cell type and writes the table and the summary."""
    arguments = parse_arguments()
    settings = dict(SETTINGS, per_type=dict(SETTINGS["per_type"], min_cells=arguments.min_cells,
                                            tie_margin=arguments.tie_margin))
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_knn_per_type_{arguments.dataset}.json",
                     settings=settings)

    # Accuracy per type, then the summary against scVI
    table = accuracy_per_type(arguments.embeddings_dir, arguments.dataset, settings)
    table.to_csv(os.path.join(arguments.out_dir, f"knn_per_type_{arguments.dataset}.tsv"), sep="\t", index=False)
    counts = summary(table, settings)
    counts.to_csv(os.path.join(arguments.out_dir, f"knn_per_type_{arguments.dataset}_summary.tsv"), sep="\t",
                  index=False)
    log(TAG, "\n" + counts.to_string(index=False))


if __name__ == "__main__":
    main()

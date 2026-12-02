"""A noise ceiling for the within-type neighbor overlap of the latent overlap supplementary figure, for one dataset.

Each TEST cell's junction reads are split at random into two halves (each read count thinned binomially with p = 0.5),
and each half's ATSE totals, junction usage and observed mask are rebuilt from its own reads. SpliceVI's splicing
encoder embeds both halves (posterior means), with the expression input unchanged. Within each cell type, 15-NN
overlaps are computed on random subsamples of the same size as the depth check (latent_depth.py):
    half_vs_half   the splicing latent of half 1 against half 2 (the ceiling: the same cells, independent reads)
    full_vs_expr   the splicing latent (all reads) against the expression latent (the figure's quantity)
    half_vs_expr   half 1 against the expression latent (what halving the reads does to that quantity)
    full_vs_half   all reads against half 1
Outputs in out_dir: <DS>_per_type.tsv, <DS>_overall.tsv (cell-weighted means over types), <DS>_latents.npz.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/latent_noise_ceiling.py --dataset TMS --test_mdata <test .h5mu> --model_dir <SpliceVI> \\
        --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import atse_codes, load_splicevi, read_model_mudata
from evaluate.latents.latent_depth import cell_types

TAG = "NOISE CEILING"
SETTINGS = setting("evaluation.latents.depth")
LAYERS = ("cell_by_junction_matrix", "cell_by_cluster_matrix", "junc_ratio", "psi_mask")
COMPARISONS = ("half_vs_half", "full_vs_expr", "half_vs_expr", "full_vs_half")


def as_layer(values, reference):
    """values (sparse) in the storage and type of the layer it replaces."""
    if sp.issparse(reference):
        return values.astype(reference.dtype)
    return np.asarray(values.todense()).astype(reference.dtype)


class SplicingEmbedder:
    """Embeds junction reads with the model's splicing encoder, the layers rebuilt from the reads."""

    def __init__(self, model, mdata):
        """Keeps the original layers and the junction -> ATSE map."""
        self.model, self.mdata = model, mdata
        self.splicing = mdata["splicing"]
        self.original = {name: self.splicing.layers[name] for name in LAYERS}
        codes = atse_codes(self.splicing.var)
        self.to_atse = sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)),
                                     shape=(len(codes), int(codes.max()) + 1))

    def atse_totals(self, reads):
        """Each junction's ATSE total of reads, per cell."""
        return sp.csr_matrix((reads @ self.to_atse) @ self.to_atse.T)

    def latent(self, modality: str = "splicing") -> np.ndarray:
        """The posterior means of one latent space on the current layers."""
        import torch
        with torch.no_grad():
            return np.asarray(self.model.get_latent_representation(adata=self.mdata, modality=modality,
                                                                   give_mean=True))

    def embed(self, reads) -> np.ndarray:
        """The splicing latent of the given junction reads."""
        totals = self.atse_totals(reads)

        # The layers rebuilt from the reads: ATSE totals, PSI and the observed mask
        rows, columns = totals.nonzero()
        ratio = sp.csr_matrix((np.asarray(reads[rows, columns]).ravel() / np.asarray(totals[rows, columns]).ravel(),
                               (rows, columns)), shape=reads.shape)
        observed = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=reads.shape)

        # Put them in place of the original layers, then embed
        for name, values in (("cell_by_junction_matrix", reads),
                             ("cell_by_cluster_matrix", totals),
                             ("junc_ratio", ratio),
                             ("psi_mask", observed)):
            self.splicing.layers[name] = as_layer(values, self.original[name])
        self.splicing.X = reads.astype(np.float32)
        return self.latent()

    def restore(self) -> None:
        """Puts the original layers back."""
        for name, values in self.original.items():
            self.splicing.layers[name] = values


def neighbors(latent, k: int) -> np.ndarray:
    """The k nearest other cells of each cell."""
    from sklearn.neighbors import NearestNeighbors
    _, indices = NearestNeighbors(n_neighbors=k + 1).fit(latent).kneighbors(latent)
    return indices[:, 1:]


def overlap(first, second, k: int) -> float:
    """The mean share of a cell's k neighbors in one space that are also its neighbors in the other."""
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(first, second)]))


def type_overlaps(types, latents: dict, dataset: str, settings) -> pd.DataFrame:
    """Per cell type with enough TEST cells, the mean overlaps of each comparison over random subsamples. The subsample
    generator restarts for every type, and a type's four comparisons use the same subsamples."""
    k = settings["neighbors"]
    counts = pd.Series(types).value_counts()
    rows = []
    for cell_type in counts[counts >= settings["min_type_cells"]].index:
        cells = np.flatnonzero(types == cell_type)
        subsample_rng = np.random.default_rng(settings["seed"])
        values = {name: [] for name in COMPARISONS}
        for _ in range(settings["reps"]):
            # One subsample, its neighbors in every latent space, and the four overlaps
            chosen = subsample_rng.choice(cells, settings["subsample"], replace=False)
            near = {name: neighbors(latent[chosen], k) for name, latent in latents.items()}
            values["half_vs_half"].append(overlap(near["half_one"], near["half_two"], k))
            values["full_vs_expr"].append(overlap(near["full"], near["expression"], k))
            values["half_vs_expr"].append(overlap(near["half_one"], near["expression"], k))
            values["full_vs_half"].append(overlap(near["full"], near["half_one"], k))

        rows.append(dict(dataset=dataset, type=cell_type, n_cells=len(cells),
                         **{name: float(np.mean(v)) for name, v in values.items()}))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--model_dir", required=True, help="the SpliceVI replicate")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--split_seed", type=int, default=SETTINGS["noise_ceiling_seed"],
                        help=f"default {SETTINGS['noise_ceiling_seed']} (evaluation.latents.depth.noise_ceiling_seed)")
    return parser.parse_args()


def main():
    """Splits the reads, embeds both halves, and writes the overlap tables."""
    arguments = parse_arguments()
    settings, dataset, k = SETTINGS, arguments.dataset, SETTINGS["neighbors"]
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_latent_noise_ceiling_{dataset}.json",
                     settings=settings, splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # The TEST cells, the model and the original junction reads
    mdata = read_model_mudata(arguments.test_mdata)
    model = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                          setting("evaluation.splicevi_load"))
    embedder = SplicingEmbedder(model, mdata)
    reads = sp.csr_matrix(embedder.original["cell_by_junction_matrix"]).astype(np.float64)

    assert np.allclose(reads.data, np.round(reads.data)), "junction counts are not integers"

    # The full-read latent spaces, then the two halves of the reads
    full, expression = embedder.latent("splicing"), embedder.latent("expression")

    # Each read to one half or the other (binomial, probability 0.5)
    rng = np.random.default_rng(arguments.split_seed)
    half_one = reads.copy()
    half_one.data = rng.binomial(reads.data.astype(np.int64), 0.5).astype(np.float64)
    half_one.eliminate_zeros()
    half_two = sp.csr_matrix(reads - half_one)
    half_two.eliminate_zeros()
    log(TAG, f"{dataset}: reads {reads.sum():,.0f}, half 1 {half_one.sum():,.0f}, half 2 {half_two.sum():,.0f}")

    # The splicing latent of each half, then the original layers back
    first, second = embedder.embed(half_one), embedder.embed(half_two)
    embedder.restore()

    assert np.abs(embedder.latent("splicing") - full).max() < 1e-4, "restoring the layers did not give back the latent"

    np.savez_compressed(os.path.join(arguments.out_dir, f"{dataset}_latents.npz"),
                        Zs=full,
                        Zx=expression,
                        Z1=first,
                        Z2=second,
                        obs_names=mdata.obs_names.values.astype(str))

    # Overlaps per cell type, then the cell-weighted mean over types
    table = type_overlaps(cell_types(mdata.obs, dataset), dict(full=full, expression=expression, half_one=first,
                                                               half_two=second), dataset, settings)
    table.to_csv(os.path.join(arguments.out_dir, f"{dataset}_per_type.tsv"), sep="\t", index=False)
    weights = table.n_cells / table.n_cells.sum()
    overall = {name: float((table[name] * weights).sum()) for name in COMPARISONS}
    pd.DataFrame([dict(dataset=dataset, types=len(table), cells=int(table.n_cells.sum()),
                       null=k / (settings["subsample"] - 1), **overall)]).to_csv(
        os.path.join(arguments.out_dir, f"{dataset}_overall.tsv"), sep="\t", index=False)
    log(TAG, f"overall {overall}")


if __name__ == "__main__":
    main()

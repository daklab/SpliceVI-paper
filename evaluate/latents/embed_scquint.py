"""scQuint's latent spaces of the TEST inputs of Figure 1: the main test's inputs, and the planted-change inputs of the
Figure 1c open-marker test (the shifted ATSEs inside tuVI / TRVI's input), with how much of each shifted ATSE
scQuint's input keeps. Runs in the scQuint environment, on the CPU.

Why scQuint has its own script: scQuint needs an old software stack (Python 3.7, scvi 0.5.0, torch 1.6) that cannot
be installed next to SpliceVI's, so it cannot be applied by export_latents.py, which embeds SpliceVI, scVI, tuVI and
TRVI in SpliceVI's environment. export_latents.py --model_kind counts writes the inputs as count matrices instead, and
this script applies scQuint to them in its own environment.

As for every model in the tests, the model fitted on the TRAIN cells is applied to the TEST inputs. scQuint's training
saved only its network weights, so its junction set and intron groups are rebuilt first, as in its training
(group_introns by the 3' splice site, which drops singleton groups and groups spanning more than one gene), and checked
against the training's junction table. For the inset test, the rebuilt model must also reproduce the main test's
embedding of the real input (to within check_tolerance) before the new inputs are embedded.

    main_test  the splicing latent space of every input of the main test (real, content-only, population average and
               the three planted changes) -> <out_dir>/<DS>_scquint.npz
    coverage   per shifted ATSE (the inset test's and the main test's): its junctions and the dominant and second
               junction scQuint keeps, and whether those two are in the same intron group -> scquint_coverage_<DS>.tsv
    embed      the splicing latent space of each planted input of the inset test -> <out_dir>/emb/<DS>_scquint.npz

Inputs: scQuint's training folder (<DS>_junctions.tsv, <DS>_vae_state.pt), the main test's count matrices
(export_latents.py --model_kind counts), and for the inset test the main test's scQuint embedding and the inset test's
count matrices (export_latents.py --model_kind counts --inputs planted_d...).

It writes no run record (common/run_records.py needs Python 3.8 or later); the job log holds the arguments.

Usage (scQuint environment, PYTHONPATH = repository root):
    python evaluate/latents/embed_scquint.py main_test --dataset TMS --scquint_dir <dir> --main_counts_dir <dir> \\
        --out_dir <embeddings dir>
    python evaluate/latents/embed_scquint.py coverage --dataset TMS --scquint_dir <dir> --main_counts_dir <dir> \\
        --fair_test_dir <dir> --planted_atses <main test planted ATSEs> --out_dir <dir>
    python evaluate/latents/embed_scquint.py embed --dataset TMS --scquint_dir <dir> --main_counts_dir <dir> \\
        --counts_dir <this test's counts> --main_embedding <main test <DS>_scquint.npz> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log

TAG = "SCQUINT"
SETTINGS = setting("training.splicing_baselines.scquint")
EMBED = setting("evaluation.latents.fair_test.scquint")
DELTAS = setting("evaluation.latents.planted_deltas")


def junction_table(main_counts_dir: str, dataset: str) -> pd.DataFrame:
    """The junction table of the count matrices, with chromosome, start, end, strand and the column position."""
    var = pd.read_csv(os.path.join(main_counts_dir, f"{dataset}_var.tsv"), sep="\t")

    # The first column holds the junction names (the index of the written table)
    ids = var.iloc[:, 0].astype(str).values
    var = var.iloc[:, 1:]
    var.columns = [column.split(".")[0] for column in var.columns]
    var.index = ids

    # Position columns from the junction id (chrom_start_end_strand)
    parts = var.junction_id.astype(str).str.rsplit("_", n=3, expand=True)
    var["chromosome"] = parts[0].values
    var["start"], var["end"] = parts[1].astype(int).values, parts[2].astype(int).values
    var["strand"], var["jpos"] = parts[3].values, np.arange(len(var))
    return var


def coverage(arguments) -> None:
    """How much of each shifted ATSE scQuint's input keeps, for this test's and the main test's shifted ATSEs."""
    # The junctions scQuint kept, with their intron groups, by column position
    kept_table = pd.read_csv(os.path.join(arguments.scquint_dir, f"{arguments.dataset}_junctions.tsv"), sep="\t",
                             index_col=0)
    kept_table["jpos"] = kept_table["jpos"].astype(int)
    kept = kept_table.set_index("jpos").kept.astype(bool)
    group = kept_table.set_index("jpos").intron_group.fillna("").astype(str)

    # The ATSE of each junction column
    atse_of = pd.read_csv(os.path.join(arguments.main_counts_dir, f"{arguments.dataset}_var.tsv"),
                          sep="\t").event_id.astype(str).values
    # Per shifted ATSE of both sets: junctions kept, and whether both shifted junctions are kept in one group
    rows = []
    for name, path in (("in_input", os.path.join(arguments.fair_test_dir, f"events_{arguments.dataset}_TU.csv")),
                       ("record", arguments.planted_atses)):
        for atse in pd.read_csv(path).itertuples():
            junctions = np.flatnonzero(atse_of == atse.event_id)
            dominant, second = int(atse.dom_j), int(atse.sec_j)
            rows.append(dict(set=name,
                             atse=int(atse.atse),
                             event_id=atse.event_id,
                             n_junctions=len(junctions),
                             n_kept=int(kept.loc[junctions].sum()),
                             dom_kept=bool(kept.loc[dominant]),
                             sec_kept=bool(kept.loc[second]),
                             dom_sec_same_cluster=bool(kept.loc[dominant]
                                                       and kept.loc[second]
                                                       and group.loc[dominant] == group.loc[second])))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(arguments.out_dir, f"scquint_coverage_{arguments.dataset}.tsv"), sep="\t", index=False)

    for name, subset in table.groupby("set", sort=False):
        both = int((subset.dom_kept & subset.sec_kept).sum())
        log(TAG, f"{arguments.dataset} {name}: {len(subset)} ATSEs, both shifted junctions kept {both}, "
                 f"in the same group {int(subset.dom_sec_same_cluster.sum())}")


def scquint_junctions(main_counts_dir: str, scquint_dir: str, dataset: str):
    """The junctions scQuint keeps (column positions) and their intron groups, rebuilt as in its training and checked
    against the training's junction table."""
    import anndata as ad
    import scipy.sparse as sp
    from scquint.data import group_introns

    # scQuint's intron grouping on an empty matrix with the junction table
    var = junction_table(main_counts_dir, dataset)
    columns = ["chromosome", "start", "end", "strand", "gene_id", "gene_name", "event_id", "jpos"]
    empty = ad.AnnData(X=sp.csr_matrix((1, len(var)), dtype=np.float32), var=var[columns].copy())
    empty.var.index = empty.var.index.astype(str)
    grouped = group_introns(empty, by=SETTINGS["intron_groups"])
    keep = grouped.var.jpos.values.astype(int)

    # The kept junctions must be those of scQuint's training
    trained = pd.read_csv(os.path.join(scquint_dir, f"{dataset}_junctions.tsv"), sep="\t", index_col=0)
    assert np.array_equal(np.sort(keep), np.sort(trained.jpos[trained.kept.astype(bool)].values.astype(int))), \
        "the junction set differs from scQuint's training"

    log(TAG, f"group_introns: {len(keep)} of {len(var)} junctions kept (= scQuint's training)")
    return keep, grouped.var


def scquint_input(counts, keep, intron_var):
    """A count matrix (cells x all junctions) as scQuint's input: the kept junctions, with their intron groups."""
    import anndata as ad
    import scipy.sparse as sp
    data = ad.AnnData(X=sp.csr_matrix(counts)[:, keep].astype(np.float32), var=intron_var.copy())
    data.obs_names = [str(i) for i in range(data.n_obs)]
    return data


def scquint_latent(model, counts, keep, intron_var) -> np.ndarray:
    """scQuint's latent means of a count matrix."""
    from scquint.dimensionality_reduction import vae
    posterior = vae.Posterior(model, vae.Dataset(scquint_input(counts, keep, intron_var)), use_cuda=False,
                              data_loader_kwargs={"batch_size": EMBED["batch_size"]})
    return np.asarray(posterior.get_latent(sample=False)[0], np.float32)


def saved_model(arguments, real, keep, intron_var):
    """The saved scQuint model: the network with run_vae's settings, sized from the real input, and its saved
    weights."""
    import torch
    from scquint.dimensionality_reduction import vae

    reference = vae.Dataset(scquint_input(real, keep, intron_var))
    model = vae.VAE(reference.n_genes, reference.n_introns, reference.n_intron_groups, reference.intron_groups,
                    use_cuda=False, **SETTINGS["vae"])
    model.load_state_dict(torch.load(os.path.join(arguments.scquint_dir, f"{arguments.dataset}_vae_state.pt"),
                                     map_location="cpu"))
    model.eval()
    return model


def checked_model(arguments, keep, intron_var, main):
    """The saved scQuint model, checked to reproduce the main test's embedding of the real input."""
    import scipy.sparse as sp

    real = sp.load_npz(os.path.join(arguments.main_counts_dir, f"{arguments.dataset}_TEST_real.npz"))
    model = saved_model(arguments, real, keep, intron_var)

    # Check: re-embedding the real input gives the main test's embedding
    difference = float(np.abs(scquint_latent(model, real, keep, intron_var) - main["splicing__real"]).max())
    log(TAG, f"check: the main test's real input re-embedded, max |difference| {difference:.3g}")

    assert difference < EMBED["check_tolerance"], "the saved scQuint model does not reproduce the main test's embedding"
    return model


def seed_everything() -> None:
    """Seeds torch and numpy as in scQuint's training (the posterior means themselves draw no random numbers)."""
    import torch
    torch.manual_seed(SETTINGS["seed"])
    np.random.seed(SETTINGS["seed"])


def main_test(arguments) -> None:
    """scQuint's splicing latent space of every input of the main test, from the saved model."""
    import scipy.sparse as sp
    seed_everything()

    # The kept junctions and the saved model
    dataset = arguments.dataset
    keep, intron_var = scquint_junctions(arguments.main_counts_dir, arguments.scquint_dir, dataset)
    real = sp.load_npz(os.path.join(arguments.main_counts_dir, f"{dataset}_TEST_real.npz"))
    model = saved_model(arguments, real, keep, intron_var)

    # The cell labels of the main test
    labels = dict(np.load(os.path.join(arguments.main_counts_dir, f"{dataset}_TEST_obs.npz"), allow_pickle=True))
    out = {key: labels[key] for key in ("cells", "label", "mouse", "planted")}

    # Each input's latent means, in the order of evaluate/latents/test_inputs.py input_names (not importable here)
    for name in ["real", "contentonly", "popavg"] + [f"planted_d{delta}" for delta in DELTAS]:
        counts = sp.load_npz(os.path.join(arguments.main_counts_dir, f"{dataset}_TEST_{name}.npz"))
        out[f"splicing__{name}"] = scquint_latent(model, counts, keep, intron_var)
        log(TAG, f"embedded {name}")

    np.savez_compressed(os.path.join(arguments.out_dir, f"{dataset}_scquint.npz"), **out)
    log(TAG, f"wrote {os.path.join(arguments.out_dir, f'{dataset}_scquint.npz')}")


def embed(arguments) -> None:
    """scQuint's splicing latent space of each planted input, after checking the saved model on the main test."""
    import scipy.sparse as sp
    seed_everything()

    # The kept junctions and the checked model
    dataset = arguments.dataset
    keep, intron_var = scquint_junctions(arguments.main_counts_dir, arguments.scquint_dir, dataset)
    main = np.load(arguments.main_embedding, allow_pickle=True)
    model = checked_model(arguments, keep, intron_var, main)

    # This test's planted inputs
    labels = dict(np.load(os.path.join(arguments.counts_dir, f"{dataset}_TEST_obs.npz"), allow_pickle=True))
    assert np.array_equal(labels["cells"].astype(str), main["cells"].astype(str)) and \
        np.array_equal(labels["planted"], main["planted"]), "cells or planted labels differ from the main test"

    # Each planted input's latent means
    out = {key: labels[key] for key in ("cells", "label", "mouse", "planted")}
    for delta in DELTAS:
        name = f"planted_d{delta}"
        counts = sp.load_npz(os.path.join(arguments.counts_dir, f"{dataset}_TEST_{name}.npz"))
        out[f"splicing__{name}"] = scquint_latent(model, counts, keep, intron_var)
        log(TAG, f"embedded {name}")

    os.makedirs(os.path.join(arguments.out_dir, "emb"), exist_ok=True)
    np.savez_compressed(os.path.join(arguments.out_dir, "emb", f"{dataset}_scquint.npz"), **out)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["main_test", "coverage", "embed"])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--scquint_dir", required=True, help="scQuint's training folder (junctions, saved model)")
    parser.add_argument("--main_counts_dir", required=True, help="the main test's count matrices")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--fair_test_dir", help="coverage: the outputs of fair_test_atses.py")
    parser.add_argument("--planted_atses", help="coverage: the main test's planted ATSEs")
    parser.add_argument("--counts_dir", help="embed: this test's count matrices")
    parser.add_argument("--main_embedding", help="embed: the main test's scQuint embedding")
    return parser.parse_args()


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    steps = {"main_test": main_test, "coverage": coverage, "embed": embed}
    steps[arguments.step](arguments)


if __name__ == "__main__":
    main()

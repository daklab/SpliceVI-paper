#!/usr/bin/env python3
"""SpliceVI's imputed (decoded) Slain1 expression per EasySci training metacell and per AB test cell (panel d of the
Slain1 supplementary figure and its numbers).

The value is the expression decoder's expected normalized expression (1 - pi) * px_scale of the gene, which is what
SpliceVI's DE with norm_expression_function="zinb_expected" compares: SPLICEVI.get_normalized_expression(gene_list=
[gene], expected=True) with the defaults of the DE runs. These models register a library size, so px_scale does not
sum to 1 over the genes. value x 1e4 is the decoded expected count per 10,000 of the registered library size, and
value_renorm_x1e4 divides by the decoded total over all genes (expected_rowsum), the closest analogue of counts per
10,000.

    easysci   the transfer model with fine-tuned decoders on every training metacell of the EasySci cell types studied,
              depth inputs fixed to their mean as in the DE runs, and a check against the DE run's tables
              -> slain1_imputed_easysci.tsv, slain1_imputed_de_check.tsv
    allen     AB model replicate 1 on the AB test cells of the figure's five groups, depth inputs at the training
              mean (standardized value 0), with the depth inputs fixed to the test cells' mean as a sensitivity column
              -> slain1_imputed_allen.tsv
    summary   per group: median, quartiles and mean of the decoded value, and the raw pooled counts per 10,000
              -> slain1_imputed_summary.tsv

Usage:
    export PYTHONPATH=$PWD
    python evaluate/easysci/slain1_imputed.py easysci --model_dir <transfer model> --mdata <EasySci training nuclei> \\
        --de_dir <the model's DE run (ZINB expected)> --out_dir <dir>
    python evaluate/easysci/slain1_imputed.py allen --model_dir <AB replicate 1> --mdata <AB TEST .h5mu> --out_dir <dir>
    python evaluate/easysci/slain1_imputed.py summary --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from evaluate.easysci.slain1_figure import allen_groups

TAG = "SLAIN1 IMPUTED"
SETTINGS = setting("evaluation.easysci_slain1")
CELL_TYPES = setting("evaluation.splicevi_de_ds.cell_types.easysci")
ROW_SUM_BATCH = 4096   # cells decoded at once for the row sums over all genes
VALUE_UNIT = ("(1 - pi) * px_scale x 1e4 = decoded expected counts per 10,000 of the registered library size "
              "(obsm X_library_size)")
# The dataset labels of the summary table (the figure and the ledger find the rows by the first word)
DATASET_NAMES = {"easysci": "EasySci training metacells (fine-tuned model)",
                 "allen": "Allen test cells (AB model, replicate 1)"}


def load(model_dir: str, mdata_path: str, easysci: bool):
    """The MuData (with the cell types studied for EasySci) and the model on it, in evaluation mode."""
    import mudata as mu
    import torch
    from splicevi import SPLICEVI
    from common.celltypes import set_easysci_cell_types

    mdata = mu.read_h5mu(mdata_path)
    if easysci:
        set_easysci_cell_types(mdata)

    model = SPLICEVI.load(model_dir, adata=mdata)
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")
    model.module.eval()
    return mdata, model


def gene_column(mdata, model) -> tuple:
    """The gene's column in the expression modality and its var name."""
    names = mdata["rna"].var["gene_name"].astype(str).values
    column = np.flatnonzero(names == SETTINGS["gene"])

    assert len(column) == 1, column

    column = int(column[0])
    var_names = mdata.var_names[: model.n_genes]

    assert (var_names == var_names[column]).sum() == 1, "the gene's var name is not unique among the modeled genes"

    return column, str(var_names[column])


def decode(model, mdata, cells, var_name, expected=True) -> np.ndarray:
    """The decoded normalized expression of one gene for the given cells."""
    return model.get_normalized_expression(adata=mdata, indices=cells, gene_list=[var_name], expected=expected,
                                           return_numpy=True).ravel()


def row_sums_and_library(model, mdata, cells) -> tuple:
    """Per cell: (1 - pi) * px_scale summed over all modeled genes, and the registered library size."""
    from scvi import REGISTRY_KEYS

    # Decoded in batches of cells
    row_sums = np.concatenate([
        model.get_normalized_expression(adata=mdata, indices=cells[i:i + ROW_SUM_BATCH], expected=True,
                                        return_numpy=True).sum(1)
        for i in range(0, len(cells), ROW_SUM_BATCH)])

    # The library size the model registered, if any
    if REGISTRY_KEYS.SIZE_FACTOR_KEY in model.adata_manager.data_registry:
        library = np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.SIZE_FACTOR_KEY)).ravel()[cells]
    else:
        library = np.full(len(cells), np.nan)
    return row_sums, library


def log_checks(model, mdata, cells, var_name, column) -> None:
    """Logs, on the first 256 cells: px_scale and (1 - pi) * px_scale row sums, that two decodes agree, and that the
    one-gene decode equals the gene's column of the full decode. These decodes run before the outputs' decodes, in the
    same order as the original run."""
    first = cells[:256]
    full = model.get_normalized_expression(adata=mdata, indices=first, return_numpy=True)
    expected = model.get_normalized_expression(adata=mdata, indices=first, expected=True, return_numpy=True)
    once, again = decode(model, mdata, first, var_name), decode(model, mdata, first, var_name)
    log(TAG, f"px_scale row sums {full.sum(1).min():.6f}-{full.sum(1).max():.6f}, (1 - pi) * px_scale row sums "
             f"{expected.sum(1).min():.4f}-{expected.sum(1).max():.4f}; two decodes differ by "
             f"{np.abs(once - again).max():.3g}; one gene vs full column "
             f"{np.abs(once - expected[:, column]).max():.3g}")


def gene_and_library(matrix, column) -> tuple:
    """Per row of a cells x genes matrix: the gene's counts and the counts summed over all genes."""
    import scipy.sparse as sp
    matrix = sp.csr_matrix(matrix) if not sp.issparse(matrix) else matrix.tocsr()
    return np.asarray(matrix[:, column].todense()).ravel(), np.asarray(matrix.sum(1)).ravel()


def registered_expression(model, mdata):
    """The expression matrix the model was registered on (a layer or X)."""
    registry = model.adata_manager.data_registry["X"]
    return mdata["rna"].layers[registry.attr_key] if registry.attr_name == "layers" else mdata["rna"].X


def easysci(arguments) -> None:
    """slain1_imputed_easysci.tsv and the check against the DE run."""
    from common.splicevi_models import fix_depth_inputs_to_mean

    # The model on the training metacells of the cell types studied
    mdata, model = load(arguments.model_dir, arguments.mdata, easysci=True)
    column, var_name = gene_column(mdata, model)
    cell_types = mdata.obs["broad_cell_type"].astype(str).values
    cells = np.flatnonzero(np.isin(cell_types, CELL_TYPES))

    # Decode with the depth inputs fixed to their mean, as in the DE run (the checks first, as in the original run)
    undo, mean_depth = fix_depth_inputs_to_mean(model, mdata)
    log(TAG, f"{len(cells)} training metacells; depth inputs fixed to {mean_depth}")
    log_checks(model, mdata, cells, var_name, column)
    value = decode(model, mdata, cells, var_name)
    px_scale = decode(model, mdata, cells, var_name, expected=False)
    row_sums, size_factor = row_sums_and_library(model, mdata, cells)
    if undo:
        undo()

    # The gene's observed counts, raw and as the model was registered
    raw, raw_library = gene_and_library(mdata["rna"].layers["raw"][cells], column)
    registered, registered_library = gene_and_library(registered_expression(model, mdata)[cells], column)

    # One row per metacell (the original column names)
    table = pd.DataFrame(dict(
        unit=mdata.obs_names[cells].astype(str),
        cell_type=cell_types[cells],
        value=value,
        value_x1e4=value * 1e4,
        px_scale_x1e4=px_scale * 1e4,
        raw_counts=raw,
        raw_library=raw_library,
        regX_cp10k=1e4 * registered / registered_library,
        expected_rowsum=row_sums,
        value_renorm_x1e4=1e4 * value / row_sums,
        size_factor_library=size_factor,
        regX_library=registered_library))
    table.to_csv(os.path.join(arguments.out_dir, "slain1_imputed_easysci.tsv"), sep="\t", index=False)

    # Check against the DE run
    check = de_check(table, arguments.de_dir)
    check.to_csv(os.path.join(arguments.out_dir, "slain1_imputed_de_check.tsv"), sep="\t", index=False)


def de_check(table: pd.DataFrame, de_dir: str) -> pd.DataFrame:
    """slain1_imputed_de_check.tsv: per pair of the DE run, its lfc_mean against the mean log2 difference of the
    decoded values, and its raw normalized means against the registered expression."""
    # Per cell type: mean log2 decoded value, mean decoded value and mean registered counts per 10,000
    mean_log2 = table.assign(log2_value=np.log2(table.value)).groupby("cell_type").log2_value.mean()
    mean_value = table.groupby("cell_type").value.mean()
    raw_normalized = table.groupby("cell_type").regX_cp10k.mean()

    # One row per pair, with the DE run's values beside the decoded ones
    rows = []
    for pair in sorted(pair for pair in os.listdir(de_dir) if "__vs__" in pair):   # pair folders, not run_info.json
        type_a, type_b = pair.split("__vs__")
        de = pd.read_csv(os.path.join(de_dir, pair, "DE.csv.gz"))
        gene_row = de[de.gene_name == SETTINGS["gene"]].iloc[0]
        rows.append(dict(
            pair=pair,
            A=type_a,
            B=type_b,
            de_lfc_mean=gene_row.lfc_mean,
            mine_mean_log2_diff=mean_log2[type_a] - mean_log2[type_b],
            mine_log2_ratio_of_means=np.log2(mean_value[type_a] / mean_value[type_b]),
            de_proba=gene_row.proba_de,
            de_raw_norm_mean1=gene_row.raw_normalized_mean1,
            mine_raw_norm_mean1=raw_normalized[type_a],
            de_raw_norm_mean2=gene_row.raw_normalized_mean2,
            mine_raw_norm_mean2=raw_normalized[type_b],
            de_columns=";".join(c for c in de.columns if c != "Unnamed: 0")))
    check = pd.DataFrame(rows)

    difference = check.mine_mean_log2_diff - check.de_lfc_mean
    log(TAG, f"DE check over {len(check)} pairs: "
             f"r {np.corrcoef(check.de_lfc_mean, check.mine_mean_log2_diff)[0, 1]:.4f}, "
             f"largest |difference| {difference.abs().max():.3f}")
    return check


def allen(arguments) -> None:
    """slain1_imputed_allen.tsv."""
    import torch
    from common.splicevi_models import fix_depth_inputs_to_mean

    # The model on the AB test cells of the five groups
    mdata, model = load(arguments.model_dir, arguments.mdata, easysci=False)
    column, var_name = gene_column(mdata, model)
    clusters = mdata.obs["cell_ontology_class"].astype(str)
    group = allen_groups(clusters.values, mdata.obs["broad_cell_type"].astype(str).values)
    cells = np.flatnonzero(group != "")
    log(TAG, f"{len(cells)} of {mdata.n_obs} AB test cells in the five groups")

    # Sensitivity first: depth inputs fixed to the test cells' mean
    undo, mean_depth = fix_depth_inputs_to_mean(model, mdata)
    log(TAG, f"sensitivity: depth inputs fixed to the test cells' mean {mean_depth}")
    value_test_mean = decode(model, mdata, cells, var_name)
    undo()

    # The value: depth inputs at the training mean (an infinite scale gives a standardized depth of 0 for every cell,
    # as for the transfer model)
    with torch.no_grad():
        model.module.depth_cov_std.fill_(float("inf"))
    log_checks(model, mdata, cells, var_name, column)
    value = decode(model, mdata, cells, var_name)
    px_scale = decode(model, mdata, cells, var_name, expected=False)
    row_sums, size_factor = row_sums_and_library(model, mdata, cells)

    # The gene's observed counts, raw and as the model was registered
    raw, raw_library = gene_and_library(mdata["rna"].X[cells], column)
    registered, registered_library = gene_and_library(registered_expression(model, mdata)[cells], column)

    # One row per cell (the original column names)
    pd.DataFrame(dict(
        cell=mdata.obs_names[cells].astype(str),
        group=group[cells],
        value=value,
        value_x1e4=value * 1e4,
        px_scale_x1e4=px_scale * 1e4,
        value_testmean_x1e4=value_test_mean * 1e4,
        raw_counts=raw,
        raw_library=raw_library,
        cluster=clusters.values[cells],
        expected_rowsum=row_sums,
        value_renorm_x1e4=1e4 * value / row_sums,
        size_factor_library=size_factor,
        regX_cp10k=1e4 * registered / registered_library,
        regX_library=registered_library)).to_csv(os.path.join(arguments.out_dir, "slain1_imputed_allen.tsv"),
                                                 sep="\t", index=False)


def summary(out_dir: str) -> None:
    """slain1_imputed_summary.tsv from the two per-cell tables."""
    easysci_table = pd.read_csv(os.path.join(out_dir, "slain1_imputed_easysci.tsv"), sep="\t").rename(
        columns={"cell_type": "group"})
    allen_table = pd.read_csv(os.path.join(out_dir, "slain1_imputed_allen.tsv"), sep="\t")

    # Per dataset and group, in the order the groups appear
    rows = []
    for dataset, table in ((DATASET_NAMES["easysci"], easysci_table), (DATASET_NAMES["allen"], allen_table)):
        for group, cells in table.groupby("group", sort=False):
            value = cells.value_x1e4
            rows.append(dict(
                dataset=dataset,
                group=group,
                n=len(cells),
                median=value.median(),
                q25=value.quantile(0.25),
                q75=value.quantile(0.75),
                mean=value.mean(),
                raw_pseudobulk_cp10k=1e4 * cells.raw_counts.sum() / cells.raw_library.sum(),
                px_scale_median=cells.px_scale_x1e4.median(),
                renorm_median=cells.value_renorm_x1e4.median(),
                regX_pseudobulk_cp10k=(1e4 * (cells.regX_cp10k * cells.regX_library / 1e4).sum()
                                       / cells.regX_library.sum()),
                testmean_depth_median=(cells.value_testmean_x1e4.median() if "value_testmean_x1e4" in cells
                                       else np.nan),
                value_unit=VALUE_UNIT))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "slain1_imputed_summary.tsv"), sep="\t", index=False)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["easysci", "allen", "summary"])
    parser.add_argument("--model_dir",
                        help="easysci: the transfer model with fine-tuned decoders. allen: AB replicate 1")
    parser.add_argument("--mdata", help="easysci: EasySci training nuclei. allen: the AB TEST file")
    parser.add_argument("--de_dir", help="easysci: the model's DE run (ZINB expected), for the check")
    parser.add_argument("--out_dir", required=True)
    arguments = parser.parse_args()

    # The options each step needs
    needed = {"easysci": ["model_dir", "mdata", "de_dir"], "allen": ["model_dir", "mdata"], "summary": []}
    for name in needed[arguments.step]:
        if not getattr(arguments, name):
            parser.error(f"{arguments.step} needs --{name}")
    return arguments


def main():
    """Runs one step."""
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_slain1_imputed_{arguments.step}.json",
                     settings=SETTINGS)
    {"easysci": lambda: easysci(arguments), "allen": lambda: allen(arguments),
     "summary": lambda: summary(arguments.out_dir)}[arguments.step]()
    log(TAG, f"{arguments.step} done")


if __name__ == "__main__":
    main()

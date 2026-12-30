#!/usr/bin/env python3
"""Checks whether the transfer model with fine-tuned decoders predicts EasySci's splicing or carries over the AB
atlas's splicing (Figure 4a).

For each cell type both atlases have and each junction, three PSI values are compared:
    AB PSI     pooled reads of the AB training cells of the type
    EasySci PSI   pooled reads of all EasySci nuclei of the type (training and unseen nuclei of the same metacells),
                  and of the unseen nuclei alone as a check
    model PSI     the model's decoded PSI averaged over the type's training metacells, weighted by their nuclei (decoder
                  output at the latent mean, depth inputs at 0, technology input EasySci)
Junctions enter when they pass the junction filter (var strict_pass), have >= --min_reads ATSE reads in each atlas
and differ by >= --min_difference between the atlases. Reported: the share of junctions where the model is closer to
EasySci than to AB, overall, per cell type and per quintile of EasySci read depth.

Outputs in --out_dir: <out_name>.tsv (group, n, frac_closer_easysci, frac_closer_easysci_heldout, reads_median) and
<out_name>_junctions.tsv.gz (one row per cell type and junction).

Usage:
    python evaluate/easysci/transfer_closer_to_easysci.py --model_dir <transfer model> --mdata <training nuclei .h5mu> \
        --unseen_mdata <unseen nuclei .h5mu> --allen_mdata <AB training .h5mu> --out_dir <dir>
    (thresholds, batch size, environment and GPU type: config/settings.yaml, evaluation.easysci_transfer)
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

from common.arrays import read_h5mu_element, read_layer
from common.celltypes import EASYSCI_TO_SHARED, allen_shared_labels
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "CLOSER TO EASYSCI"
DEFAULTS = setting("evaluation.easysci_transfer.closer_to_easysci")
CELL_TYPES = list(EASYSCI_TO_SHARED.values())   # shared labels, in the order of the output table


def pooled_reads(mdata_path: str, rows_by_type: dict) -> dict:
    """Junction and ATSE reads summed over each cell type's rows: {cell type: (junction reads, ATSE reads)}."""
    with h5py.File(mdata_path, "r") as handle:
        junction_reads = read_layer(handle, "cell_by_junction_matrix", dtype=None)
        atse_reads = read_layer(handle, "cell_by_cluster_matrix", dtype=None)
    return {cell_type: (np.asarray(junction_reads[rows].sum(0)).ravel(),
                        np.asarray(atse_reads[rows].sum(0)).ravel())
            for cell_type, rows in rows_by_type.items()}


def psi(junction_reads, atse_reads) -> np.ndarray:
    """Junction reads over ATSE reads (NaN where the ATSE has no reads)."""
    return np.divide(junction_reads, atse_reads, out=np.full(len(junction_reads), np.nan), where=atse_reads > 0)


def decoded_psi(model_dir: str, mdata_path: str, rows_by_type: dict, weights, batch_size: int) -> dict:
    """The model's decoded PSI averaged over each cell type's rows with the given weights, computed batch by batch so
    that the full matrix is never held: {cell type: PSI per junction}."""
    import mudata as mu
    import torch
    from splicevi import SPLICEVI

    mdata = mu.read_h5mu(mdata_path)
    model = SPLICEVI.load(model_dir, adata=mdata)   # the technology input and depth handling are stored in the model
    model.to_device("cuda" if torch.cuda.is_available() else "cpu")
    module = model.module
    module.eval()

    # Each row's cell type, and the running weighted sums per cell type
    type_of_row = np.full(mdata.n_obs, -1)
    for index, cell_type in enumerate(CELL_TYPES):
        type_of_row[rows_by_type[cell_type]] = index
    weighted_sum = np.zeros((len(CELL_TYPES), mdata["splicing"].n_vars))
    weight_total = np.zeros(len(CELL_TYPES))
    rows = np.flatnonzero(type_of_row >= 0)

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        loader = model._make_data_loader(adata=mdata, indices=batch_rows, batch_size=len(batch_rows), shuffle=False)
        tensors = {key: (value.to(module.device) if torch.is_tensor(value) else value)
                   for key, value in next(iter(loader)).items()}

        # Decoder output at the latent mean, with the standardized depth inputs at 0
        with torch.no_grad():
            inference = module.inference(**module._get_inference_input(tensors))
            generative_input = module._get_generative_input(tensors, inference)
            if generative_input.get("depth_cov") is not None:
                generative_input["depth_cov"] = torch.zeros_like(generative_input["depth_cov"])
            batch_psi = module.generative(**generative_input, use_z_mean=True)["p"].double().cpu().numpy()

        # Add the batch to each cell type's weighted sum
        batch_weights = weights[batch_rows]
        for index in np.unique(type_of_row[batch_rows]):
            selected = type_of_row[batch_rows] == index
            weighted_sum[index] += (batch_psi[selected] * batch_weights[selected, None]).sum(0)
            weight_total[index] += batch_weights[selected].sum()
        if (start // batch_size) % 50 == 0:
            log(TAG, f"decoded {start + len(batch_rows):,} / {len(rows):,} metacells")
    return {cell_type: weighted_sum[index] / weight_total[index] for index, cell_type in enumerate(CELL_TYPES)}


def compare_junctions(splicing_var, reads: dict, model_psi: dict, arguments) -> pd.DataFrame:
    """One row per cell type and entering junction, with the three PSI values and which atlas the model is closer to.
    reads = {"training": ..., "unseen": ..., "allen": ...} as returned by pooled_reads."""
    passes_filter = splicing_var.strict_pass.values.astype(bool)
    rows = []
    for cell_type in CELL_TYPES:
        # Pooled reads: EasySci (training and unseen nuclei together), the unseen nuclei alone, and AB
        all_junction_reads = reads["training"][cell_type][0] + reads["unseen"][cell_type][0]
        all_atse_reads = reads["training"][cell_type][1] + reads["unseen"][cell_type][1]
        unseen_junction_reads, unseen_atse_reads = reads["unseen"][cell_type]
        allen_junction_reads, allen_atse_reads = reads["allen"][cell_type]

        # The PSI of each atlas and of the model
        psi_easysci, psi_unseen = (psi(all_junction_reads, all_atse_reads),
                                   psi(unseen_junction_reads, unseen_atse_reads))
        psi_allen, psi_model = psi(allen_junction_reads, allen_atse_reads), model_psi[cell_type]

        # Junctions that enter: pass the catalog filter, enough reads in both atlases, and the atlases differ
        enters = (passes_filter
                  & (all_atse_reads >= arguments.min_reads)
                  & (allen_atse_reads >= arguments.min_reads)
                  & (np.abs(psi_allen - psi_easysci) >= arguments.min_difference))

        # Whether the model is closer to EasySci (and to its unseen nuclei) than to AB (the original column names)
        for j in np.flatnonzero(enters):
            closer_unseen = (abs(psi_model[j] - psi_unseen[j]) < abs(psi_model[j] - psi_allen[j])
                             if unseen_atse_reads[j] >= arguments.min_reads else np.nan)
            rows.append(dict(cls=cell_type,
                             junction=splicing_var.index[j],
                             psi_allen=psi_allen[j],
                             psi_easysci=psi_easysci[j],
                             psi_easysci_heldout=psi_unseen[j],
                             psi_model=psi_model[j],
                             easysci_reads=all_atse_reads[j],
                             closer_easysci=abs(psi_model[j] - psi_easysci[j]) < abs(psi_model[j] - psi_allen[j]),
                             closer_easysci_heldout=closer_unseen))
    return pd.DataFrame(rows)


def summarize(junctions: pd.DataFrame) -> pd.DataFrame:
    """The share closer to EasySci overall, per cell type and per quintile of EasySci read depth (the median reads are
    reported for the quintiles only)."""
    def summary_row(group, name):
        """The summary of one group of junctions."""
        return dict(group=name,
                    n=len(group),
                    frac_closer_easysci=group.closer_easysci.mean(),
                    frac_closer_easysci_heldout=group.closer_easysci_heldout.astype(float).mean(),
                    reads_median=group.easysci_reads.median())

    # All junctions, per cell type and per quintile of EasySci reads
    depth_quintile = pd.qcut(junctions.easysci_reads, 5, labels=[f"Q{i}" for i in range(1, 6)], duplicates="drop")
    summary = pd.DataFrame([summary_row(junctions, "all")]
                           + [summary_row(group, cell_type) for cell_type, group in junctions.groupby("cls")]
                           + [summary_row(group, str(quintile))
                              for quintile, group in junctions.groupby(depth_quintile, observed=True)])
    summary.loc[~summary.group.str.startswith("Q"), "reads_median"] = np.nan
    return summary


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", required=True, help="the transfer model with fine-tuned decoders")
    parser.add_argument("--mdata", required=True, help="EasySci training nuclei (the metacells the model was tuned on)")
    parser.add_argument("--unseen_mdata", required=True, help="EasySci unseen nuclei of the same metacells")
    parser.add_argument("--allen_mdata", required=True, help="the AB training file")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--out_name", default=DEFAULTS["out_name"], help="file stem of the outputs")
    parser.add_argument("--min_reads", type=int, default=DEFAULTS["min_reads"])
    parser.add_argument("--min_difference", type=float, default=DEFAULTS["min_difference"])
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    arguments = parser.parse_args()
    return arguments


def main():
    """Pool the reads, decode the model and write both tables."""
    arguments = parse_arguments()
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_{arguments.out_name}.json")

    # The rows of each cell type: EasySci training metacells and AB training cells
    easysci_obs = read_h5mu_element(arguments.mdata, "obs")
    unseen_obs = read_h5mu_element(arguments.unseen_mdata, "obs")
    if not (easysci_obs.index == unseen_obs.index).all():
        raise ValueError("the training and unseen nuclei files must list the same metacells in the same order")

    easysci_labels = easysci_obs.broad_cell_type.astype(str).map(EASYSCI_TO_SHARED).values
    easysci_rows = {cell_type: np.flatnonzero(easysci_labels == cell_type) for cell_type in CELL_TYPES}
    allen_labels = allen_shared_labels(read_h5mu_element(arguments.allen_mdata, "obs"))
    allen_rows = {cell_type: np.flatnonzero(allen_labels == cell_type) for cell_type in CELL_TYPES}
    log(TAG, "metacells per cell type (EasySci) / cells (AB): "
        + ", ".join(f"{t} {len(easysci_rows[t])}/{len(allen_rows[t])}" for t in CELL_TYPES))

    # Pooled reads, the model's PSI, and the comparison
    reads = {"training": pooled_reads(arguments.mdata, easysci_rows),
             "unseen": pooled_reads(arguments.unseen_mdata, easysci_rows),
             "allen": pooled_reads(arguments.allen_mdata, allen_rows)}
    model_psi = decoded_psi(arguments.model_dir, arguments.mdata, easysci_rows,
                            easysci_obs.n_cells.values.astype(float), arguments.batch_size)
    junctions = compare_junctions(read_h5mu_element(arguments.mdata, "mod/splicing/var"), reads, model_psi, arguments)
    junctions.to_csv(os.path.join(arguments.out_dir, f"{arguments.out_name}_junctions.tsv.gz"), sep="\t", index=False)

    summary = summarize(junctions)
    summary.to_csv(os.path.join(arguments.out_dir, f"{arguments.out_name}.tsv"), sep="\t", index=False)
    log(TAG, "summary:\n" + summary.round(3).to_string(index=False))
    log(TAG, f"share of junctions closer to EasySci than to AB: {junctions.closer_easysci.mean():.3f}")


if __name__ == "__main__":
    main()

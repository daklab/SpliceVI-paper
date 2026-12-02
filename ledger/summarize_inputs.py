"""Takes the few values the ledger needs from the large input files (model-ready AnnData and MuData, the downsampled AB
data, the EasySci build, the genome annotation and the saved models) and writes them as small tables, so the ledger
rules read only tables. One part per ledger area that reads large files (--part), so each area waits only for the jobs
that make its own inputs.

Inputs: the sources of config/ledger_inputs.yaml that are large files (row counts and single columns of .h5ad / .h5mu
files read with h5py, the models' records read with torch).
Outputs: the files of config/ledger_inputs.yaml group summaries (<run>/data/ledger_summaries/):
    part data:
        row_counts_data.tsv                 rows of each counted file (source, split, element, rows)
        model_ready_counts.tsv              cells per atlas, distinct ATSEs and genes of the model-ready splicing data
        easysci_junctions.tsv.gz            the EasySci junction table's liftover and alignment check columns
        easysci_metacell_nuclei.tsv.gz      training and unseen nuclei of each EasySci metacell
        easysci_training_cell_types.tsv     the EasySci training metacells of each Main_cluster_name
        cacna1d_exons.tsv                   the Cacna1d exons of the genome annotation and their transcripts
        model_records_data.json             the pool divisors and the transfer model's fine-tuning record
    part downsampled_allen:
        downsampled_obs_{thinned,full}.tsv.gz   the downsampled and full-depth AB metacells (cells, type, group)
        model_records_downsampled_allen.json    the epochs the downsampled model trained
    part easysci:
        row_counts_easysci.tsv              rows of the AB replay subset
        slain1_mature_oligodendrocytes.tsv  the AB cells of the mature oligodendrocyte group with their Slain1 reads
        transfer_finetune_history.tsv       validation loss per epoch of the transfer model's decoder fine-tuning
        model_records_easysci.json          the fine-tuning records of both transfer models

Usage:
    export PYTHONPATH=$PWD
    python ledger/summarize_inputs.py --run_id <run> --part data --model_folders <folders of the models it reads>
"""
import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
import torch

from common.arrays import read_h5mu_element
from common.config import OVERLAY_VARIABLE, load_config
from common.messages import log
from common.run_records import write_run_record
from evaluate.easysci.slain1_figure import allen_groups, csr_columns, h5_column
from ledger.ledger_rows import Sources, n_rows
from ledger.rules.easysci_slain1 import GROUPS, JUNCTIONS

TAG = "LEDGER SUMMARIES"
SPLITS = ("train_70_30", "test_30_70")
EXAMPLE_GENE = "Cacna1d"   # the gene of the Figure 3 example, whose exon length the ledger quotes

# The model sources each part reads
MODEL_SOURCES = {"data": ("data.tms_model", "data.allen_model", "data.transfer_model"),
                 "downsampled_allen": ("downsampled_allen.model",),
                 "easysci": ("data.transfer_model", "easysci.frozen_decoder_result")}


def column(path: str, group: str, name: str) -> np.ndarray:
    """One column of a table (obs or var) of an .h5ad or .h5mu file, as strings or numbers."""
    values = read_h5mu_element(path, f"{group}/{name}")
    return np.asarray(values.astype(str) if isinstance(values, pd.Categorical) else values)


# ----------------------------------------------------------------------------------------------------------------------
# Row counts and the model-ready data
# ----------------------------------------------------------------------------------------------------------------------

def row_counts_data(sources) -> pd.DataFrame:
    """The obs (and var) row counts of the counted files of the data area, and the rows of the singleton junction
    table."""
    rows = []
    for name in ("data.tms_split", "data.allen_split"):
        rows += [(name, split, "obs", n_rows(sources.path(name, split=split))) for split in SPLITS]

    # Files without a split
    model_ready = sources.path("data.model_ready_splicing")
    rows += [("data.model_ready_splicing", "", table, n_rows(model_ready, table)) for table in ("obs", "var")]
    for name in ("data.cells_after_qc", "data.pooled_junction_matrix", "data.easysci_training_splicing"):
        rows.append((name, "", "obs", n_rows(sources.path(name))))
    rows.append(("data.singleton_junctions", "", "rows", len(sources.table("data.singleton_junctions"))))
    return pd.DataFrame(rows, columns=["source", "split", "element", "rows"])


def row_counts_easysci(sources) -> pd.DataFrame:
    """The rows of the AB replay subset."""
    rows = [("easysci.replay_cells", "", "obs", n_rows(sources.path("easysci.replay_cells")))]
    return pd.DataFrame(rows, columns=["source", "split", "element", "rows"])


def model_ready_counts(sources) -> pd.DataFrame:
    """The cells of each atlas (obs "dataset") and the distinct ATSEs and genes of the model-ready splicing data."""
    path = sources.path("data.model_ready_splicing")
    atlases = pd.Series(column(path, "obs", "dataset")).value_counts().sort_index()
    rows = [(f"cells_{atlas}", int(cells)) for atlas, cells in atlases.items()]
    rows += [(f"distinct_{name}", len(set(column(path, "var", name)))) for name in ("event_id", "gene_name")]
    return pd.DataFrame(rows, columns=["quantity", "value"])


# ----------------------------------------------------------------------------------------------------------------------
# EasySci and the genome annotation
# ----------------------------------------------------------------------------------------------------------------------

def easysci_junctions(sources) -> pd.DataFrame:
    """The liftover route, mm39 position, alignment check and ATSE of every junction of the EasySci junction table."""
    path = sources.path("data.easysci_junction_counts")
    return pd.DataFrame({name: column(path, "var", name) for name in ("route", "mm39", "s129_atse_pass", "event_id")})


def easysci_metacell_nuclei(sources) -> pd.DataFrame:
    """The nuclei and the unseen nuclei of each EasySci metacell, from the nucleus membership table (whose column
    unit names the metacell)."""
    membership = sources.table("data.easysci_membership", usecols=["unit", "heldout"])
    per_metacell = membership.groupby("unit").heldout.agg(["sum", "size"])
    return pd.DataFrame({"metacell": per_metacell.index, "nuclei": per_metacell["size"].values,
                         "unseen": per_metacell["sum"].values})


def easysci_training_cell_types(sources) -> pd.DataFrame:
    """The EasySci training metacells of each Main_cluster_name."""
    names = pd.Series(column(sources.path("data.easysci_training_splicing"), "obs", "Main_cluster_name"))
    counts = names.value_counts().sort_index()
    return pd.DataFrame({"Main_cluster_name": counts.index, "metacells": counts.values})


def gene_exons(gtf: str, gene: str) -> pd.DataFrame:
    """The exons of a gene in the genome annotation: one row per exon and transcript that has it."""
    rows = set()
    with open(gtf) as handle:
        for line in handle:
            fields = line.split("\t")
            if len(fields) < 9 or fields[2] != "exon" or f'gene_name "{gene}";' not in fields[8]:
                continue
            transcript = fields[8].split('transcript_name "')[1].split('"')[0]
            rows.add((int(fields[3]), int(fields[4]), transcript))
    return pd.DataFrame(sorted(rows), columns=["start", "end", "transcript"])


# ----------------------------------------------------------------------------------------------------------------------
# The downsampled AB data and the AB cells of the Slain1 example
# ----------------------------------------------------------------------------------------------------------------------

def downsampled_obs(sources, depth: str) -> pd.DataFrame:
    """The metacells of the downsampled (thinned) or full-depth AB splicing data: cells, cell type and donor group."""
    obs = read_h5mu_element(sources.path(f"downsampled_allen.{depth}_splicing"), "obs")
    return pd.DataFrame({"metacell": obs.index.values, "n_cells": obs.n_cells.values,
                         "broad_cell_type": obs.broad_cell_type.astype(str).values,
                         "animal": obs.animal.astype(str).values})


def mature_oligodendrocyte_cells(path: str) -> pd.DataFrame:
    """Every AB cell of the mature oligodendrocyte group: cluster, mouse, skipping-junction and ATSE reads."""
    with h5py.File(path, "r") as handle:
        splicing = handle["mod/splicing"]
        position = int(np.flatnonzero(h5_column(splicing["var"], "junction_id") == JUNCTIONS["skipping"])[0])
        clusters = h5_column(splicing["obs"], "cell_ontology_class")
        mice, broad = h5_column(splicing["obs"], "mouse.id"), h5_column(splicing["obs"], "broad_cell_type")
        skip = csr_columns(splicing["layers"]["cell_by_junction_matrix"], [position])[0][:, 0]
        atse = csr_columns(splicing["layers"]["cell_by_cluster_matrix"], [position])[0][:, 0]
    cells = pd.DataFrame(dict(cluster=clusters, mouse=mice, skip=skip, atse=atse, group=allen_groups(clusters, broad)))
    return cells[cells.group == GROUPS["MatureOligo"]].drop(columns="group")


# ----------------------------------------------------------------------------------------------------------------------
# The models' records
# ----------------------------------------------------------------------------------------------------------------------

def finetune_params(sources) -> dict:
    """The transfer model's fine-tuning record (the keys the ledger reads)."""
    transfer = torch.load(sources.path("data.transfer_model"), map_location="cpu", weights_only=False)["attr_dict"]
    return {key: transfer["finetune_params_"][key] for key in ("n_query", "validation_fraction", "best_epoch",
                                                               "stop_reason")}


def model_records_data(sources) -> dict:
    """The pool divisor of the partial splicing encoder of each atlas's replicate 1, and the transfer model's
    fine-tuning record."""
    divisors = {}
    for prefix in ("tms", "allen"):
        state = torch.load(sources.path(f"data.{prefix}_model"), map_location="cpu", weights_only=False)
        divisors[prefix] = float(state["model_state_dict"]["z_encoder_splicing.pool_divisor"])
    return dict(pool_divisor=divisors, transfer_finetune_params=finetune_params(sources))


def model_records_downsampled_allen(sources) -> dict:
    """The number of epochs in the downsampled model's training history."""
    model = torch.load(sources.path("downsampled_allen.model"), map_location="cpu", weights_only=False)
    return dict(downsampled_epochs=len(model["attr_dict"]["history_"]["train_loss_epoch"]))


def model_records_easysci(sources) -> dict:
    """The fine-tuning records of the transfer model with fine-tuned decoders and of the one with frozen decoders."""
    with open(sources.path("easysci.frozen_decoder_result")) as handle:
        frozen = json.load(handle)["train"]
    keys = ("epochs_run", "best_epoch_reconstruction_loss_validation")
    return dict(transfer_finetune_params=finetune_params(sources),
                frozen_decoder_train={key: frozen[key] for key in keys})


def finetune_history(sources) -> pd.DataFrame:
    """The validation loss of each epoch of the transfer model's decoder fine-tuning (epoch -1 = before training)."""
    transfer = torch.load(sources.path("data.transfer_model"), map_location="cpu", weights_only=False)["attr_dict"]
    return transfer["finetune_history_"][["epoch", "validation_loss"]]


def check_model_folders(sources, part: str, folders: list) -> None:
    """Stops if a model source of the part is outside the model folders the job was given (the pipeline passes the
    folders so the job waits for the jobs that provide them)."""
    if not folders:
        return
    given = [os.path.realpath(folder) for folder in folders]
    for name in MODEL_SOURCES[part]:
        path = os.path.realpath(sources.path(name))
        assert any(path.startswith(folder + os.sep) for folder in given), (name, path)


# ----------------------------------------------------------------------------------------------------------------------

def plain(value):
    """A value of a model record as a JSON value (numpy and torch numbers as Python numbers)."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return value.item() if hasattr(value, "item") else value


def write_table(table: pd.DataFrame, path: str) -> None:
    """Writes a tab-separated table, gzip-compressed with a fixed header time when the name ends in .gz (the same
    table gives the same bytes)."""
    compression = {"method": "gzip", "mtime": 0} if path.endswith(".gz") else None
    table.to_csv(path, sep="\t", index=False, compression=compression)


def part_outputs(sources, part: str) -> dict:
    """The tables of one part (summary key -> function making the table), and its model record."""
    if part == "data":
        tables = {
            "row_counts": lambda: row_counts_data(sources),
            "model_ready_counts": lambda: model_ready_counts(sources),
            "easysci_junctions": lambda: easysci_junctions(sources),
            "easysci_metacell_nuclei": lambda: easysci_metacell_nuclei(sources),
            "easysci_training_cell_types": lambda: easysci_training_cell_types(sources),
            "cacna1d_exons": lambda: gene_exons(sources.path("data.genome_annotation"), EXAMPLE_GENE),
        }
        return tables, model_records_data
    if part == "downsampled_allen":
        return {}, model_records_downsampled_allen
    tables = {
        "row_counts": lambda: row_counts_easysci(sources),
        "slain1_mature_oligodendrocytes": lambda: mature_oligodendrocyte_cells(sources.path("easysci.allen_mdata")),
        "transfer_finetune_history": lambda: finetune_history(sources),
    }
    return tables, model_records_easysci


def write_tables(sources, part: str) -> None:
    """Every summary table of one part, each at its path of config/ledger_inputs.yaml (group summaries)."""
    tables, records = part_outputs(sources, part)
    for name, make in tables.items():
        path = sources.path(f"summaries.{name}", part=part)
        table = make()
        write_table(table, path)
        log(TAG, f"{name}: {len(table)} rows -> {path}")

    # The downsampled data at both depths
    if part == "downsampled_allen":
        for depth in ("thinned", "full"):
            path = sources.path("summaries.downsampled_obs", depth=depth)
            write_table(downsampled_obs(sources, depth), path)
            log(TAG, f"downsampled_obs ({depth}) -> {path}")

    # The values taken from the models
    path = sources.path("summaries.model_records", part=part)
    with open(path, "w") as handle:
        json.dump(plain(records(sources)), handle, indent=1)
    log(TAG, f"model records -> {path}")


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run_id", required=True, help="the run whose inputs are summarized")
    parser.add_argument("--part", required=True, choices=list(MODEL_SOURCES),
                        help="the ledger area whose summaries are written")
    parser.add_argument("--config_overlay", help="a YAML file merged over the configuration")
    parser.add_argument("--model_folders", nargs="*", default=[],
                        help="the folders of the models read (every model source must be inside one of them)")
    return parser.parse_args()


def main():
    """Writes the summary tables of one run."""
    arguments = parse_arguments()
    if arguments.config_overlay:
        os.environ[OVERLAY_VARIABLE] = os.path.abspath(arguments.config_overlay)
    config = load_config(overlay=arguments.config_overlay)
    run_folder = os.path.join(config["paths"]["output_root"], arguments.run_id)
    sources = Sources(config["ledger_inputs"], run_folder, config["paths"])

    # The record of the job, the check of the model folders, then the tables
    out_dir = os.path.dirname(sources.path("summaries.model_records", part=arguments.part))
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name=f"run_info_summarize_inputs_{arguments.part}.json")
    check_model_folders(sources, arguments.part, arguments.model_folders)
    write_tables(sources, arguments.part)


if __name__ == "__main__":
    main()

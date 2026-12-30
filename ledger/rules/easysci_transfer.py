"""Ledger numbers of the transfer models (evaluate/easysci/transfer_closer_to_easysci.py, transfer_by_pair_group.py,
the fine-tuning records saved with the models and data/make_replay_subset.py): how often the transfer model's decoded
PSI is closer to EasySci than to AB, the pairs where both transfer models can be compared, and the fine-tuning's epochs
and AB replay cells."""
import re

from common.config import setting
from ledger.ledger_rows import Number, count, model_records, percent, summary_rows, word
from ledger.rules.easysci_shared import FDR, MIN_PER_PAIR, UNTESTABLE

CLOSER = setting("evaluation.easysci_transfer.closer_to_easysci")



def leakage_numbers(sources) -> list:
    """Figure 4a: per junction and cell type both atlases have, whether the transfer model's decoded PSI is closer to
    EasySci's reads than to AB's."""
    # The cell types of the table (its other rows: all, and the EasySci read quintiles Q1-Q5) and the share closer to
    # EasySci
    table = sources.table("easysci.leakage").set_index("group")
    cell_types = [group for group in table.index if group != "all" and not re.fullmatch(r"Q\d", str(group))]
    closer = float(table.loc["all", "frac_closer_easysci"])

    # The cell types, junctions and share
    where = (f"Transfer model with fine-tuned decoders, junctions and cell types with at least {CLOSER['min_reads']} "
             f"ATSE reads in both EasySci and AB and a PSI difference of at least {CLOSER['min_difference']:g} between "
             "the atlases")
    return [
        Number("LeakageCellTypes", len(cell_types), word(len(cell_types)), "cell types",
               f"{where}: the cell types they are in", "easysci.leakage"),
        Number("LeakageJunctions", int(table.loc["all", "n"]), count(table.loc["all", "n"]), "junctions",
               f"{where}: their number, over all cell types", "easysci.leakage"),
        Number("LeakageCloserEasySci", closer, percent(closer), "share",
               f"{where}: the share whose decoded PSI is closer to EasySci's than to AB's", "easysci.leakage"),
    ]


def pairs_both_qualify(sources) -> list:
    """S_easysci_validation h: the pairs where both transfer models have enough LeafCutter-untestable DS junctions
    assessed for replication."""
    per_pair = sources.table("easysci.transfer_by_pair_group")
    per_pair = per_pair[(per_pair.option == "DM sample") & (per_pair.untestable_n_checkable >= MIN_PER_PAIR)]
    both = per_pair.pivot_table(index="pair", columns="model", values="untestable_sign").dropna()

    # The pairs where both have enough
    return [Number("TransferPairsBothQualify", len(both), count(len(both)), "pairs",
                   f"EasySci, DS junctions at an expected FDR of {FDR:g} (DM posterior sample, no read-support filter) "
                   f"{UNTESTABLE}: the pairs where both transfer models have at least {MIN_PER_PAIR} of them",
                   "easysci.transfer_by_pair_group")]


def fine_tuned_decoder_epochs(sources) -> tuple:
    """The epoch at which early stopping ended the fine-tuning of the transfer model's decoders, and the epoch whose
    state was kept, from the fine-tuning record SPLICEVI.finetune_decoders saves in the model (finetune_params_, and
    finetune_history_ with one row per epoch, epoch -1 = before training), as ledger/summarize_inputs.py took them
    from it (summaries.model_records, summaries.transfer_finetune_history)."""
    params = model_records(sources, "easysci")["transfer_finetune_params"]
    history = sources.table("summaries.transfer_finetune_history", float_precision="round_trip")

    # The last epoch trained, and the epoch with the lowest validation loss
    trained = history[history.epoch >= 0]
    stop = int(trained.epoch.max())
    best = int(params["best_epoch"])

    assert params["stop_reason"].startswith(f"early stopping at epoch {stop} "), params["stop_reason"]
    assert best == int(trained.epoch[trained.validation_loss.idxmin()]), (best, "lowest validation loss")

    return stop, best


def fine_tuning_numbers(sources) -> list:
    """The epochs at which the two transfer models' fine-tuning stopped and whose state was kept, and the AB cells
    replayed during fine-tuning."""
    # The fine-tuned decoders' epochs, from the model's fine-tuning record
    stop, best = fine_tuned_decoder_epochs(sources)

    # The frozen decoders' training record, and the replayed AB cells
    frozen = model_records(sources, "easysci")["frozen_decoder_train"]
    replay = summary_rows(sources, "easysci.replay_cells")

    # The epochs of both models and the replayed cells
    fine_tuned, frozen_name = "Transfer model with fine-tuned decoders", "Transfer model with frozen decoders"
    return [
        Number("TransferStopEpoch", stop, count(stop), "epoch",
               f"{fine_tuned}: the epoch at which early stopping ended the fine-tuning", "data.transfer_model"),
        Number("TransferBestEpoch", best, count(best), "epoch",
               f"{fine_tuned}: the epoch with the best validation loss, whose state was kept",
               "data.transfer_model"),
        Number("FrozenStopEpoch", int(frozen["epochs_run"]), count(frozen["epochs_run"]), "epoch",
               f"{frozen_name}: the epochs trained before early stopping", "easysci.frozen_decoder_result"),
        Number("FrozenBestEpoch", int(frozen["best_epoch_reconstruction_loss_validation"]),
               count(frozen["best_epoch_reconstruction_loss_validation"]), "epoch",
               f"{frozen_name}: the epoch with the best validation reconstruction loss, whose state was kept",
               "easysci.frozen_decoder_result"),
        Number("TransferReplayCells", replay, count(replay), "cells",
               "AB training cells replayed with the EasySci metacells while the transfer model's decoders were "
               "fine-tuned", "easysci.replay_cells"),
    ]


def numbers(sources) -> list:
    """Every number of the transfer models."""
    return leakage_numbers(sources) + pairs_both_qualify(sources) + fine_tuning_numbers(sources)

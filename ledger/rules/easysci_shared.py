"""Shared helper functions for the EasySci ledger numbers (ledger/rules/easysci*.py): the settings they read, the
validation run of a model and DS setting, and the per-pair tables of the validation runs."""
import pandas as pd

from common.config import setting
from evaluate.easysci.validation_tables import entered_share
from ledger.ledger_rows import fdr, fdr_label

FDR = fdr()
FDR_LABEL = fdr_label()                        # the threshold label of the validation tables
MIN_READS = setting("evaluation.easysci_validation.min_reads")
MIN_SUPPORT = setting("differential_testing.min_cells_with_reads")   # read support: metacells with ATSE reads
REPLICATE_DELTA = setting("evaluation.easysci_validation.confirm_delta")
CONFIRMED = setting("evaluation.easysci_figure4.confirmed")
MIN_PER_PAIR = CONFIRMED["min_per_pair"]
RUNS = setting("evaluation.easysci_validation.runs")

# The column suffix of the confirmed tables for the replication threshold (conf10 for 0.1)
REPLICATED = next(name for name, delta in CONFIRMED["confirm_thresholds"].items() if delta == REPLICATE_DELTA)

# The DS settings of the paper (macro part -> the DS run's setting folder, and how the text names it)
OPTIONS = {"PostMean": ("decoder_and_posterior_mean", "DM posterior mean"),
           "PostSample": ("zinb_mean_and_posterior_sample", "DM posterior sample")}

# The models (training folder of the DS runs) and the count test's top junctions per pair
FINE_TUNED = "transfer_finetuned_decoders"
COUNT_TEST = f"count_test/{FINE_TUNED}"

# How the descriptions name the junctions assessed for replication and what replicated means
ASSESSED = f"assessed for replication in the unseen nuclei (at least {MIN_READS} ATSE reads in each cell type)"
UNTESTABLE = f"in introns LeafCutter could not test on the training nuclei and {ASSESSED}"
REPLICATED_TEXT = (f"replicated (the unseen nuclei's pooled dPSI at least {REPLICATE_DELTA:g} in the direction of the "
                   "method's dPSI)")


def validation_run(model: str, option: str, min_support: int) -> str:
    """The folder of the validation run of a model's DS junctions at a DS setting (macro part PostMean / PostSample)
    and read support (0 = none, 3 = read-supported junctions only), from evaluation.easysci_validation.runs."""
    prefix = f"{model}/{OPTIONS[option][0]}"
    found = [name for name, run in RUNS.items()
             if run["run"].startswith(prefix) and run["min_support"] == min_support]

    assert len(found) == 1, (model, option, min_support, found)

    return found[0]


def validation_table(sources, name: str, run: str) -> pd.DataFrame:
    """A validation run's per-pair table (name: easysci.validation or easysci.validation_replicated) at the paper's
    FDR level, indexed by pair."""
    table = sources.table(name, {"run": run})
    return table[table.threshold == FDR_LABEL].set_index("pair")


def against_count_test(sources, name: str, option: str, min_support: int, measure: str = "confirmed"):
    """SpliceVI against the count test at the same number of DS junctions per pair, for one DS setting and read
    support: the pairs where both have at least MIN_PER_PAIR junctions assessed for replication, with each method's
    share (columns share_splicevi, share_count_test)."""
    # Each method's junctions assessed for replication and their share with the measure, per pair
    splicevi = entered_share(validation_table(sources, name, validation_run(FINE_TUNED, option, min_support)), measure)
    count_test = entered_share(validation_table(sources, name, validation_run(COUNT_TEST, option, min_support)),
                               measure)

    # The pairs where both have enough of them
    both = splicevi.join(count_test, lsuffix="_splicevi", rsuffix="_count_test", how="inner")
    return both[(both.entered_splicevi >= MIN_PER_PAIR) & (both.entered_count_test >= MIN_PER_PAIR)]

"""Ledger numbers of the FDR calibration (evaluate/fdr_calibration/): the share of false DS junctions among those
significant at the paper's expected FDR (DM posterior sample), on the downsampled AB data judged against full depth and
on EasySci judged against the unseen nuclei, and the size of the null test within cell types."""
from common.config import setting
from ledger.ledger_rows import Number, count, fdr, one_row, percent

SETTINGS = setting("evaluation.fdr_calibration")
LEVEL = fdr()                        # the expected FDR level the text quotes
DS_DELTA = setting("differential_testing.delta_psi")
SETTING = "posterior sample"         # the DS setting of the paper (DM posterior sample)

# The read-support minimums the text quotes (metacells with reads in the less-observed cell type): read-supported, and
# the highest of the calibration table
READ_SUPPORTED = setting("differential_testing.min_cells_with_reads")
MOST_SUPPORT = max(SETTINGS["support"])

# Both are rows of the calibration table, and the DS setting is one of its settings
assert READ_SUPPORTED in SETTINGS["support"] and SETTING in SETTINGS["runs"], (READ_SUPPORTED, SETTING)

# The null test's models and kinds of split (macro part, what the split is)
NULL_MODELS = {"ab": ("AB", "the model trained on the downsampled AB data"),
               "easysci": ("EasySci", "the transfer model with fine-tuned decoders on the EasySci training metacells")}
NULL_SPLITS = {"donor_balanced": ("Balanced", "each donor's metacells dealt to both groups"),
               "mouse": ("Mouse", "a random half of the donors against the rest")}


def level_row(table, data: str, support: int):
    """The row of the calibration table for one data set at the expected FDR level, posterior sample and a read-support
    minimum (metacells with reads in the less-observed cell type)."""
    return one_row(table, data=data, setting=SETTING, level=LEVEL, support_min=support)


def significant_text(data: str) -> str:
    """The start of a description: the significant DS junctions of a data set (named with its pairs)."""
    return (f"{data}, DS junctions significant at an expected FDR of {LEVEL:g} (DM posterior sample, delta "
            f"{DS_DELTA:g})")


def pair_counts(sources) -> dict:
    """The cell-type pairs of each data set: those of the downsampled AB scoring and of the EasySci pair groups."""
    downsampled = sources.table("downsampled_allen.scores").pair.nunique()

    assert downsampled == SETTINGS["downsampled_pairs"], downsampled

    return {"downsampled AB": downsampled, "EasySci": len(sources.table("easysci.pair_groups"))}


def downsampled_numbers(table, pairs: int) -> list:
    """The downsampled AB data: the share of significant DS junctions that full depth does not confirm."""
    where = significant_text(f"Downsampled AB data ({pairs} pairs)")
    found = []
    for support, macro, places in ((READ_SUPPORTED, "FdrABFalseFullSupport", 0),
                                   (MOST_SUPPORT, "FdrABFalseFullTen", 1)):
        row = level_row(table, "downsampled AB", support)
        found.append(Number(macro, float(row.false_B), percent(row.false_B, places), "share",
                            f"{where} with read support of at least {support} metacells in both cell types: the share "
                            f"whose full-depth pooled dPSI is not at least {SETTINGS['delta_psi']:g} in SpliceVI's "
                            f"direction, among the {int(row.scored_B):,} with at least {SETTINGS['min_full_reads']} "
                            "full-depth ATSE reads in each cell type",
                            ("fdr_calibration.calls_table", "downsampled_allen.scores")))
    return found


def easysci_numbers(table, pairs: int) -> list:
    """EasySci: the significant DS junctions, those assessed for replication in the unseen nuclei, and the share not
    replicated."""
    # The rows of the two read-support minimums
    supported, most = level_row(table, "EasySci", READ_SUPPORTED), level_row(table, "EasySci", MOST_SUPPORT)

    # The DS junctions, those assessed for replication and the share not replicated
    where = significant_text(f"EasySci (transfer model with fine-tuned decoders, {pairs} pairs)")
    sources = ("fdr_calibration.calls_table", "easysci.pair_groups")
    return [
        Number("FdrEasySciCallsSupport", int(supported.calls), count(supported.calls), "DS junctions",
               f"{where} with read support of at least {READ_SUPPORTED} metacells in both cell types: their number",
               sources),
        Number("FdrEasySciCallsTen", int(most.calls), count(most.calls), "DS junctions",
               f"{where} with read support of at least {MOST_SUPPORT} metacells in both cell types: their number",
               sources),
        Number("FdrEasySciCheckableTen", int(most.scored_B), count(most.scored_B), "DS junctions",
               f"{where} with read support of at least {MOST_SUPPORT}: those assessed for replication in the unseen "
               f"nuclei (at least {SETTINGS['min_unseen_reads']} ATSE reads in each cell type)",
               sources),
        Number("FdrEasySciFalseUnseenTen", float(most.false_B), percent(most.false_B, 1), "share",
               f"{where} with read support of at least {MOST_SUPPORT}: the share of those assessed for replication "
               f"that the unseen nuclei do not replicate (raw dPSI below {SETTINGS['delta_psi']:g} in SpliceVI's "
               "direction)",
               sources),
    ]


def null_numbers(summary) -> list:
    """The null test: the number of random within-type splits of each model and kind of split."""
    found = []
    for model, (model_part, model_text) in NULL_MODELS.items():
        for kind, (kind_part, kind_text) in NULL_SPLITS.items():
            splits = int(one_row(summary, model=model, split_kind=kind, cell_type="all cell types").splits)
            found.append(Number(f"FdrNull{model_part}{kind_part}Splits", splits, count(splits), "splits",
                                f"Null test of {model_text}: random splits of one cell type's metacells into two "
                                f"groups ({kind_text}), summed over the cell types tested",
                                "fdr_calibration.null_summary"))
    return found


def numbers(sources) -> list:
    """The FDR calibration numbers."""
    table = sources.table("fdr_calibration.calls_table")
    summary = sources.table("fdr_calibration.null_summary")
    pairs = pair_counts(sources)
    return (downsampled_numbers(table, pairs["downsampled AB"]) + easysci_numbers(table, pairs["EasySci"])
            + null_numbers(summary))

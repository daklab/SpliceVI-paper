"""Ledger numbers of the replication tables (evaluate/easysci/figure4_confirmed.py): how often the unseen EasySci
nuclei replicate DS junctions found on the training nuclei, for Figure 4d-e, the LeafCutter comparison (S_easysci_data
f, g) and the two transfer models (S_easysci_validation h)."""
from ledger.ledger_rows import Number, count, decimal, one_row, percent
from ledger.rules.easysci_shared import (ASSESSED, CONFIRMED, FDR, MIN_PER_PAIR, MIN_SUPPORT, REPLICATE_DELTA,
                                         REPLICATED, REPLICATED_TEXT, UNTESTABLE)

# The two transfer models: macro part -> how the text names it, and their labels in the per-group tables
# (S_easysci_validation h) and in the pooled table
TRANSFER_NAMES = {"FineTuned": "the transfer model with fine-tuned decoders",
                  "Frozen": "the transfer model with frozen decoders"}
GROUP_LABELS = {"FineTuned": "fine-tuned decoders", "Frozen": "frozen-decoder transfer"}
POOLED_LABELS = {("Frozen" if "frozen" in label else "FineTuned"): label
                 for label in CONFIRMED["transfer_pooled_runs"]}

FIGURE4 = (f"EasySci, read-supported DS junctions (at least {MIN_SUPPORT} metacells with ATSE reads in each cell "
           f"type) of the transfer model with fine-tuned decoders at an expected FDR of {FDR:g} (DM posterior sample)")


# ----------------------------------------------------------------------------------------------------------------------
# Figure 4d-e and the LeafCutter comparison
# ----------------------------------------------------------------------------------------------------------------------

def untestable_numbers(sources) -> list:
    """Figure 4d: the untestable DS junctions assessed for replication, pooled and per pair, against depth-matched
    junctions that are not DS."""
    # The pooled row of the size summary
    summary = sources.table("easysci.untestable_size")
    pooled = summary[summary.set.str.startswith("untestable") & ~summary.set.str.contains("unseen reads")]

    assert len(pooled) == 1, len(pooled)

    # Its per-pair row, and the medians over pairs of the replication table
    pooled, per_pair = pooled.iloc[0], summary[summary.set.str.startswith("per pair")].iloc[0]
    by_pair = one_row(sources.table("easysci.untestable_replicated"), group="all")

    # Pooled over pairs, then per pair
    where = f"{FIGURE4}, {UNTESTABLE}"
    return [
        Number("UntestableCallsUnseenPostSample", int(pooled.n), count(pooled.n), "DS junctions",
               f"{where}, pooled over pairs: their number", "easysci.untestable_size"),
        Number("UntestableRUnseenPostSample", float(pooled.r), decimal(pooled.r), "r",
               f"{where}, pooled over pairs: Pearson's r of SpliceVI's dPSI and the unseen nuclei's raw dPSI",
               "easysci.untestable_size"),
        Number("UntestableShareSameTenPostSample", float(pooled.share_same_ge_0_1), percent(pooled.share_same_ge_0_1),
               "share", f"{where}, pooled over pairs: the share {REPLICATED_TEXT}", "easysci.untestable_size"),
        Number("UntestablePairsTenPostSample", int(per_pair.pairs), count(per_pair.pairs), "pairs",
               f"{where}: the pairs with at least {MIN_PER_PAIR} of them (the pairs Figure 4d draws)",
               "easysci.untestable_size"),
        Number("UnseenConfPostSample", float(by_pair[f"{REPLICATED}_calls_median"]),
               decimal(by_pair[f"{REPLICATED}_calls_median"]), "share",
               f"{where}, in the {int(by_pair.pairs)} pairs with at least {MIN_PER_PAIR} of them: the median share "
               f"{REPLICATED_TEXT}", "easysci.untestable_replicated"),
        Number("UnseenConfUncalledPostSample", float(by_pair[f"{REPLICATED}_uncalled_median"]),
               decimal(by_pair[f"{REPLICATED}_uncalled_median"]), "share",
               f"{where}, the same pairs: the median share replicated of depth-matched junctions that are not DS "
               "(signed by SpliceVI's dPSI)", "easysci.untestable_replicated"),
    ]


def count_test_numbers(sources) -> list:
    """Figure 4e: SpliceVI against the count test at the same number of read-supported junctions per pair."""
    summary = sources.table("easysci.count_test_replicated")
    found = []
    for part, group in (("", "all"), ("BothSmall", "both small")):
        row = one_row(summary, group=group)
        pairs = "pairs" if group == "all" else "pairs of two small cell types"
        where = (f"{FIGURE4}, and the count test's top read-supported junctions per pair (as many as SpliceVI's), in "
                 f"the {int(row.pairs)} {pairs} where both have at least {MIN_PER_PAIR} junctions {ASSESSED}")
        found += [
            Number(f"CountTestConfSpliceVI{part}", float(row[f"{REPLICATED}_splicevi_median"]),
                   decimal(row[f"{REPLICATED}_splicevi_median"]), "share",
                   f"{where}: SpliceVI's median share {REPLICATED_TEXT}", "easysci.count_test_replicated"),
            Number(f"CountTestConfTest{part}", float(row[f"{REPLICATED}_count_test_median"]),
                   decimal(row[f"{REPLICATED}_count_test_median"]), "share",
                   f"{where}: the count test's median share replicated", "easysci.count_test_replicated"),
        ]
        if group == "all":
            higher = int(row[f"{REPLICATED}_pairs_splicevi_higher"])
            found.append(Number("CountTestPairsConfSpliceVIHigher", higher, count(higher), "pairs",
                                f"{where}: the pairs where SpliceVI's share replicated is higher than the count "
                                "test's", "easysci.count_test_replicated"))
    return found


def annotation_numbers(sources) -> list:
    """The LeafCutter comparison's scatter plots: the share replicated of the introns only LeafCutter finds DS."""
    # The share replicated with LeafCutter's dPSI (DM posterior mean panel) and with SpliceVI's (DM posterior sample)
    table = sources.table("easysci.scatter_annotations")
    leafcutter = one_row(table, setting="PostMean", group="LeafCutter only", method="leafcutter").confirmed
    splicevi = one_row(table, setting="PostSample", group="LeafCutter only", method="splicevi").confirmed

    # Both shares
    where = (f"EasySci, introns LeafCutter tested on the training nuclei and {ASSESSED}, found DS only by LeafCutter "
             f"(SpliceVI at an expected FDR of {FDR:g}")
    return [
        Number("LeafCutterOnlyLeafCutterConfUnseen", float(leafcutter), percent(leafcutter), "share",
               f"{where} with the DM posterior mean): the share whose LeafCutter dPSI is replicated (the unseen "
               f"nuclei's pooled dPSI at least {REPLICATE_DELTA:g} in its direction)",
               "easysci.scatter_annotations"),
        Number("LeafCutterOnlySpliceVIConfPostSample", float(splicevi), percent(splicevi), "share",
               f"{where} with the DM posterior sample): the share whose SpliceVI dPSI is replicated (the unseen "
               f"nuclei's pooled dPSI at least {REPLICATE_DELTA:g} in its direction)",
               "easysci.scatter_annotations"),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# The two transfer models
# ----------------------------------------------------------------------------------------------------------------------

def transfer_group_numbers(sources) -> list:
    """Frozen against fine-tuned decoders: the median share replicated over all pairs, and the pairs where the
    fine-tuned decoders' share is higher."""
    groups = sources.table("easysci.transfer_group_replicated")
    where = (f"EasySci, DS junctions at an expected FDR of {FDR:g} (DM posterior sample, no read-support filter) "
             f"{UNTESTABLE}")
    found = []
    for part, label in GROUP_LABELS.items():
        share = one_row(groups, group="all pairs", model=label)["DS untestable confirmed (DM sample)"]
        found.append(Number(f"TransferConf{part}AllPairs", float(share), decimal(share, 3), "share",
                            f"{where}, {TRANSFER_NAMES[part]}, pairs with at least {MIN_PER_PAIR} of them: the median "
                            f"share {REPLICATED_TEXT}", "easysci.transfer_group_replicated"))

    # The pairs where both models have enough of them, and where the fine-tuned decoders' share is higher
    per_pair = sources.table("easysci.transfer_group_replicated_per_pair")
    per_pair = per_pair[per_pair.option == "DM sample"]
    wide = per_pair.pivot_table(index="pair", columns="model", values="untestable_confirmed").dropna()
    higher = int((wide[GROUP_LABELS["FineTuned"]] > wide[GROUP_LABELS["Frozen"]]).sum())
    found.append(Number("TransferPairsConfFineTunedHigher", higher, count(higher), "pairs",
                        f"{where}: of the {len(wide)} pairs where both transfer models have at least {MIN_PER_PAIR} of "
                        "them, those where the share replicated is higher with fine-tuned decoders than with frozen "
                        "decoders", "easysci.transfer_group_replicated_per_pair"))
    return found


def transfer_pooled_numbers(sources) -> list:
    """Both transfer models' untestable DS junctions pooled over pairs: their number, the share replicated, the share
    the raw training-nuclei dPSI would replicate, and the same on the junctions both models find."""
    table = sources.table("easysci.transfer_pooled")
    own, shared = table[table.set.str.startswith("own")], table[~table.set.str.startswith("own")]
    where = (f"EasySci, DS junctions at an expected FDR of {FDR:g} (DM posterior sample, no read-support filter) "
             f"{UNTESTABLE}, pooled over pairs")
    found = []
    for part, label in POOLED_LABELS.items():
        row, name = one_row(own, model=label), TRANSFER_NAMES[part]
        found += [
            Number(f"TransferPooledCalls{part}", int(row["calls"]), count(row["calls"]), "DS junctions",
                   f"{where}, {name}: their number", "easysci.transfer_pooled"),
            Number(f"TransferPooledValidated{part}", float(row.validated), decimal(row.validated, 3), "share",
                   f"{where}, {name}: the share {REPLICATED_TEXT}", "easysci.transfer_pooled"),
            Number(f"TransferRawTrainValidated{part}", float(row.raw_train_validated),
                   decimal(row.raw_train_validated, 3), "share",
                   f"{where}, {name}: the share replicated when the raw pooled dPSI of the training nuclei takes the "
                   "place of SpliceVI's (junctions without training reads count as not replicated)",
                   "easysci.transfer_pooled"),
        ]

    # The junctions both models find
    fine_tuned = one_row(shared, model=POOLED_LABELS["FineTuned"])
    found += [
        Number("TransferSharedCalls", int(fine_tuned["calls"]), count(fine_tuned["calls"]), "DS junctions",
               f"{where}: those both transfer models find", "easysci.transfer_pooled"),
        Number("TransferSharedValidatedFineTuned", float(fine_tuned.validated), decimal(fine_tuned.validated, 3),
               "share", f"{where}, those both transfer models find: the share {REPLICATED_TEXT}, with the dPSI of "
               f"{TRANSFER_NAMES['FineTuned']}", "easysci.transfer_pooled"),
    ]
    return found


def numbers(sources) -> list:
    """Every number of the replication tables."""
    return (untestable_numbers(sources) + count_test_numbers(sources) + annotation_numbers(sources)
            + transfer_group_numbers(sources) + transfer_pooled_numbers(sources))

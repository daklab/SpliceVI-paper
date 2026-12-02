"""Ledger numbers of the EasySci validation runs (evaluate/easysci/validate_ds_junctions.py, count_test.py): DS
junctions found on the training nuclei and assessed for replication in the unseen nuclei, per model, DS setting and
read support, and SpliceVI against the count test at the same number of junctions per pair."""
from evaluate.easysci.validation_tables import entered_share
from ledger.ledger_rows import Number, count, decimal, percent, rounded_count
from ledger.rules.easysci_shared import (ASSESSED, COUNT_TEST, FDR, FDR_LABEL, FINE_TUNED, MIN_PER_PAIR, MIN_SUPPORT,
                                         OPTIONS, REPLICATED_TEXT, UNTESTABLE, against_count_test,
                                         validation_run, validation_table)

# The models of the model comparison (macro part -> training folder of the DS runs, how the text names it)
MODELS = {"FineTuned": (FINE_TUNED, "the transfer model with fine-tuned decoders"),
          "Joint": ("joint_allen_easysci", "the model trained on AB and EasySci together"),
          "EasySciOnly": ("easysci_only", "the model trained on EasySci alone")}

# The views of SpliceVI against the count test (macro part -> DS setting, read support)
COUNT_TEST_VIEWS = {"AllPostSample": ("PostSample", 0), "SupportPostMean": ("PostMean", MIN_SUPPORT),
                    "AllPostMean": ("PostMean", 0)}

# The obs_bin labels of the tables by read support (metacells with ATSE reads in the less-observed cell type)
NO_READS_BIN, MOST_READS_BIN = "0", "10+"

READ_SUPPORT = f"read-supported (at least {MIN_SUPPORT} metacells with ATSE reads in each cell type)"
COUNT_TEST_TEXT = "and the count test's top junctions per pair (as many as SpliceVI's)"


def where(option: str, min_support: int, model: str = MODELS["FineTuned"][1]) -> str:
    """The start of a description: the DS junctions of a model at a DS setting and read support."""
    support = READ_SUPPORT if min_support else "without a read-support filter"
    return f"EasySci, DS junctions of {model} at an expected FDR of {FDR:g} ({OPTIONS[option][1]}), {support}"


def run_table(sources, name: str, model: str, option: str, min_support: int):
    """The per-pair validation table of one model, DS setting and read support."""
    return validation_table(sources, name, validation_run(model, option, min_support))


# ----------------------------------------------------------------------------------------------------------------------
# DS junctions and those assessed for replication, summed over pairs
# ----------------------------------------------------------------------------------------------------------------------

def junction_counts(sources) -> list:
    """The numbers of DS junctions and of those assessed for replication, summed over the pairs (DM posterior
    sample)."""
    # (macro, model, read support, whether only those assessed for replication are counted)
    counted_sets = [("CallsSpliceVIAllPostSample", FINE_TUNED, 0, False),
                    ("EasySciReadSupportedCallsPostSample", FINE_TUNED, MIN_SUPPORT, False),
                    ("CheckableSpliceVIAllPostSample", FINE_TUNED, 0, True),
                    ("CheckableSpliceVISupportPostSample", FINE_TUNED, MIN_SUPPORT, True),
                    ("CheckableCountTestAllPostSample", COUNT_TEST, 0, True),
                    ("CheckableCountTestSupportPostSample", COUNT_TEST, MIN_SUPPORT, True)]

    found = []
    for macro, model, min_support, assessed in counted_sets:
        table = run_table(sources, "easysci.validation", model, "PostSample", min_support)
        per_pair = entered_share(table).entered if assessed else table.n_called
        total = int(per_pair.sum())

        # What is counted: SpliceVI's DS junctions or the count test's junctions, all or those assessed
        counted = f", {COUNT_TEST_TEXT}: the count test's junctions" if model == COUNT_TEST else ": the DS junctions"
        counted += f" {ASSESSED}" if assessed else ""
        found.append(Number(macro, total, count(total), "DS junctions",
                            f"{where('PostSample', min_support)}{counted}, summed over pairs", "easysci.validation"))

    # The share of read-supported DS junctions LeafCutter could not test on the training nuclei
    table = run_table(sources, "easysci.validation", FINE_TUNED, "PostSample", MIN_SUPPORT)
    untestable = 1 - table.n_lc_testable.sum() / table.n_called.sum()
    found.append(Number("EasySciReadSupportedUntestablePct", float(untestable), percent(untestable, 1), "share",
                        f"{where('PostSample', MIN_SUPPORT)}: the share in introns LeafCutter could not test on the "
                        "training nuclei, pooled over pairs", "easysci.validation"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# SpliceVI against the count test
# ----------------------------------------------------------------------------------------------------------------------

def count_test_pairs(sources) -> list:
    """The pairs where SpliceVI and the count test both have enough junctions assessed for replication."""
    found = []
    for macro, option, min_support in (("CountTestPairs", "PostSample", MIN_SUPPORT),
                                       ("CountTestPairsAllPostSample", "PostSample", 0),
                                       ("CountTestPairsSupportPostMean", "PostMean", MIN_SUPPORT),
                                       ("CountTestPairsAllPostMean", "PostMean", 0)):
        pairs = len(against_count_test(sources, "easysci.validation", option, min_support, "sign_agree"))
        found.append(Number(macro, pairs, count(pairs), "pairs",
                            f"{where(option, min_support)}, {COUNT_TEST_TEXT}: the pairs where both have at least "
                            f"{MIN_PER_PAIR} junctions {ASSESSED}", "easysci.validation"))
    return found


def count_test_replicated(sources) -> list:
    """Per view, the median share replicated of SpliceVI and of the count test, and the pairs where SpliceVI's share
    is higher."""
    found = []
    for view, (option, min_support) in COUNT_TEST_VIEWS.items():
        pairs = against_count_test(sources, "easysci.validation_replicated", option, min_support)
        start = (f"{where(option, min_support)}, {COUNT_TEST_TEXT}, in the {len(pairs)} pairs where both have at "
                 f"least {MIN_PER_PAIR} junctions {ASSESSED}")
        splicevi, test = pairs.share_splicevi.median(), pairs.share_count_test.median()
        higher = int((pairs.share_splicevi > pairs.share_count_test).sum())
        found += [
            Number(f"CountTestConfSpliceVI{view}", float(splicevi), decimal(splicevi), "share",
                   f"{start}: SpliceVI's median share {REPLICATED_TEXT}", "easysci.validation_replicated"),
            Number(f"CountTestConfTest{view}", float(test), decimal(test), "share",
                   f"{start}: the count test's median share replicated", "easysci.validation_replicated"),
            Number(f"CountTestPairsConfSpliceVIHigher{view}", higher, count(higher), "pairs",
                   f"{start}: the pairs where SpliceVI's share replicated is higher than the count test's",
                   "easysci.validation_replicated"),
        ]
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The two DS settings and the three models
# ----------------------------------------------------------------------------------------------------------------------

def settings_numbers(sources) -> list:
    """The read-supported DS junctions of both DS settings, in the pairs where both have enough LeafCutter-untestable
    junctions assessed for replication: the number of pairs, the DS junctions per pair and the shares replicated."""
    tables = {option: run_table(sources, "easysci.validation", FINE_TUNED, option, MIN_SUPPORT)
              for option in OPTIONS}
    replicated = {option: run_table(sources, "easysci.validation_replicated", FINE_TUNED, option, MIN_SUPPORT)
                  for option in OPTIONS}
    pairs = [pair for pair in tables["PostMean"].index.intersection(tables["PostSample"].index)
             if min(tables[option].loc[pair, "untestable_n_checkable"] for option in OPTIONS) >= MIN_PER_PAIR]
    start = (f"EasySci, DS junctions of {MODELS['FineTuned'][1]} at an expected FDR of {FDR:g}, {READ_SUPPORT}, in "
             f"the {len(pairs)} pairs with at least {MIN_PER_PAIR} DS junctions {UNTESTABLE} with both the DM "
             "posterior mean and the DM posterior sample")

    # The pairs, and the DS junctions per pair with each setting
    ds_per_pair = {option: tables[option].loc[pairs, "n_called"] for option in OPTIONS}
    ratio = (ds_per_pair["PostMean"] / ds_per_pair["PostSample"]).median()
    found = [Number("SettingsPairsBoth", len(pairs), count(len(pairs)), "pairs", f"{start}: their number",
                    "easysci.validation")]
    for option in OPTIONS:
        median = ds_per_pair[option].median()
        found.append(Number(f"SettingsCalls{option}Both", float(median), rounded_count(median), "DS junctions",
                            f"{start}: the median number of DS junctions per pair with the {OPTIONS[option][1]}",
                            "easysci.validation"))
    found.append(Number("SettingsCallsRatio", float(ratio), rounded_count(ratio), "ratio",
                        f"{start}: the median over pairs of the number of DS junctions with the DM posterior mean "
                        "divided by that with the DM posterior sample", "easysci.validation"))

    # The share of the untestable DS junctions replicated with each setting
    for option in OPTIONS:
        median = replicated[option].loc[pairs, "untestable_confirmed"].median()
        found.append(Number(f"SettingsConf{option}Both", float(median), decimal(median), "share",
                            f"{start}: with the {OPTIONS[option][1]}, the median share of those DS junctions "
                            f"{REPLICATED_TEXT}", "easysci.validation_replicated"))
    return found


def settings_without_support(sources) -> list:
    """Both DS settings without a read-support filter: the median shares replicated of the untestable DS junctions
    and of the depth-matched junctions that are not DS."""
    found = []
    for option in OPTIONS:
        table = run_table(sources, "easysci.validation_replicated", FINE_TUNED, option, 0)
        drawn = table[table.untestable_n_checkable >= MIN_PER_PAIR]
        start = f"{where(option, 0)}, in the {len(drawn)} pairs with at least {MIN_PER_PAIR} DS junctions {UNTESTABLE}"
        ds, baseline = drawn.untestable_confirmed.median(), drawn.baseline_confirmed.median()
        found += [
            Number(f"SettingsDSConf{option}", float(ds), decimal(ds), "share",
                   f"{start}: the median share of those DS junctions {REPLICATED_TEXT}",
                   "easysci.validation_replicated"),
            Number(f"SettingsDSConfUncalled{option}", float(baseline), decimal(baseline), "share",
                   f"{start}: the median share replicated of depth-matched junctions that are not DS (signed by "
                   "SpliceVI's dPSI)", "easysci.validation_replicated"),
        ]
    return found


def model_numbers(sources) -> list:
    """Per model and DS setting, the median share replicated of the read-supported DS junctions LeafCutter could not
    test, over the pairs with enough of them assessed for replication."""
    found = []
    for part, (model, name) in MODELS.items():
        for option in OPTIONS:
            table = run_table(sources, "easysci.validation_replicated", model, option, MIN_SUPPORT)
            drawn = table[table.untestable_n_checkable >= MIN_PER_PAIR]
            median = drawn.untestable_confirmed.median()
            found.append(Number(f"ModelConf{part}{option}", float(median), decimal(median), "share",
                                f"{where(option, MIN_SUPPORT, name)}, in the {len(drawn)} pairs with at least "
                                f"{MIN_PER_PAIR} DS junctions {UNTESTABLE}: the median share of those "
                                f"{REPLICATED_TEXT}",
                                "easysci.validation_replicated"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# By read support
# ----------------------------------------------------------------------------------------------------------------------

def by_read_support(sources) -> list:
    """Per DS setting, the share of DS junctions whose ATSE has no reads in the training metacells of one cell type,
    and the share replicated of those with reads in at least 10 metacells of each, pooled over pairs."""
    found = []
    for option in OPTIONS:
        run = validation_run(FINE_TUNED, option, 0)
        start = f"{where(option, 0)}, pooled over pairs"

        # The DS junctions whose ATSE has reads in no training metacell of one of the cell types
        table = sources.table("easysci.validation_by_obs", {"run": run})
        table = table[table.threshold == FDR_LABEL]
        per_bin = table.groupby(table.obs_bin.astype(str)).n_called.sum()
        none = per_bin[NO_READS_BIN] / per_bin.sum()
        found.append(Number(f"UnseenShareNoReads{option}", float(none), percent(none), "share",
                            f"{start}: the share whose ATSE has reads in no training metacell of the less-observed "
                            "cell type", "easysci.validation_by_obs"))

        # The DS junctions with reads in at least 10 metacells of each cell type, replicated
        table = sources.table("easysci.validation_replicated_by_obs", {"run": run})
        table = table[(table.threshold == FDR_LABEL) & (table.obs_bin.astype(str) == MOST_READS_BIN)]
        share = (table.confirmed.fillna(0) * table.n_checkable).sum() / table.n_checkable.sum()
        found.append(Number(f"UnseenConfTenPlus{option}", float(share), decimal(share), "share",
                            f"{start}, those whose ATSE has reads in at least 10 training metacells of each cell type "
                            f"and that were {ASSESSED}: the share {REPLICATED_TEXT}",
                            "easysci.validation_replicated_by_obs"))
    return found


def numbers(sources) -> list:
    """Every number of the validation runs."""
    return (junction_counts(sources) + count_test_pairs(sources) + count_test_replicated(sources)
            + settings_numbers(sources) + settings_without_support(sources) + model_numbers(sources)
            + by_read_support(sources))

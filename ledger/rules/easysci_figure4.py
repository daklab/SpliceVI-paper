"""Ledger numbers of the Figure 4 tables (evaluate/easysci/figure4_tables.py): the EasySci cell types and pairs, the
sparsity of the training nuclei, LeafCutter's coverage, SpliceVI against LeafCutter per intron, and the Prkg1
example."""
import numpy as np

from common.config import setting
from ledger.ledger_rows import Number, count, decimal, one_row, percent, rounded_count, word
from ledger.rules.easysci_shared import ASSESSED, FDR, MIN_READS

# The pair groups of the Methods (macro part -> group label of pair_groups.tsv)
PAIR_GROUPS = {"BothLarge": "both large", "OneSmallInAllen": "one small, in Allen",
               "OneSmallNotInAllen": "one small, not in Allen", "BothSmallInAllen": "both small, in Allen",
               "BothSmallNotInAllen": "both small, not in Allen", "BothSmallMixed": "both small, one in, one not"}

SMALL = setting("evaluation.easysci_figure4.small_metacells")
EXAMPLE_PAIR = setting("evaluation.easysci_figure4.examples")[0].split("=")[0]   # Figure 4f
EXAMPLE_BETA = setting("evaluation.easysci_figure4.lookup.prkg1_first_exons.beta")
PRIMARY_TYPE = EXAMPLE_PAIR.split("__vs__")[0]   # the example's first cell type, whose metacells the text quotes


# ----------------------------------------------------------------------------------------------------------------------
# Cell types and pairs
# ----------------------------------------------------------------------------------------------------------------------

def cell_type_numbers(sources) -> list:
    """The cell types of the pairs: how many, which are small, their training metacells, nuclei and mice."""
    # The cell types of the pairs, the pairs, and the training metacells of the small and the large cell types
    groups = sources.table("easysci.cell_type_groups").set_index("cell_type")
    counts = sources.table("easysci.cell_type_counts")
    pairs = len(sources.table("easysci.pair_groups"))
    small, large = groups[groups["size"] == "small"]["units"], groups[groups["size"] == "large"]["units"]
    what = f"the EasySci cell types of the {pairs} pairs"

    # The cell types, those with an AB counterpart and the small ones
    found = [
        Number("EasySciPairCellTypes", len(counts), count(len(counts)), "cell types", f"The number of {what}",
               ("easysci.cell_type_counts", "easysci.pair_groups")),
        Number("EasySciTypesInAllen", int(groups.in_allen.sum()), count(groups.in_allen.sum()), "cell types",
               f"Of {what}, those with a counterpart in AB", "easysci.cell_type_groups"),
        Number("EasySciSmallTypes", len(small), word(len(small)), "cell types",
               f"Of {what}, the small ones (fewer than {SMALL} training metacells)", "easysci.cell_type_groups"),
    ]

    # The training metacells of the small and the large cell types, and of the cortical projection neurons
    for macro, values, what_type in (("EasySciSmallTypeMetacellsMin", small.min(), "fewest, small cell types"),
                                     ("EasySciSmallTypeMetacellsMax", small.max(), "most, small cell types"),
                                     ("EasySciLargeTypeMetacellsMin", large.min(), "fewest, large cell types"),
                                     ("EasySciLargeTypeMetacellsMax", large.max(), "most, large cell types"),
                                     ("EasySciCorticalProjectionMetacells", groups.loc[PRIMARY_TYPE, "units"],
                                      "cortical projection neurons")):
        found.append(Number(macro, int(values), count(values), "metacells",
                            f"Training metacells per cell type ({what_type})", "easysci.cell_type_groups"))

    # The nuclei and mice
    mice = int(min(counts.mice_training.min(), counts.mice_validation.min()))

    assert (counts.mice_training == mice).all() and (counts.mice_validation == mice).all(), "mice differ by type"

    found += [
        Number("EasySciMicePerType", mice, count(mice), "mice",
               f"Mice with training and unseen nuclei in each of {what} (every cell type has the same number)",
               "easysci.cell_type_counts"),
        Number("EasySciTrainingNuclei", int(counts.nuclei_training.sum()), count(counts.nuclei_training.sum()),
               "nuclei", f"Training nuclei of {what}, summed", "easysci.cell_type_counts"),
        Number("EasySciUnseenNuclei", int(counts.nuclei_validation.sum()), count(counts.nuclei_validation.sum()),
               "nuclei", f"Unseen nuclei of {what}, summed", "easysci.cell_type_counts"),
    ]
    return found


def pair_numbers(sources) -> list:
    """The pairs and their groups by cell type size and AB counterpart."""
    groups = sources.table("easysci.pair_groups")

    # All pairs, and the pairs of each group
    found = [Number("EasySciPairs", len(groups), count(len(groups)), "pairs", "The number of EasySci cell-type pairs",
                    "easysci.pair_groups")]
    for part, label in PAIR_GROUPS.items():
        n = int((groups.group == label).sum())
        found.append(Number(f"EasySciPairs{part}", n, count(n), "pairs",
                            f"EasySci cell-type pairs in the group '{label}' (small: fewer than {SMALL} training "
                            "metacells, in Allen: the cell type has an AB counterpart)", "easysci.pair_groups"))
    return found


def sparsity_numbers(sources) -> list:
    """The reads per mouse and cell type of the training nuclei, and the ATSEs LeafCutter tested per pair."""
    # The median reads per gene and per ATSE of the samples with reads
    sparsity = sources.table("easysci.sparsity")
    per_gene, per_atse = (sparsity.reads_per_gene.replace(0, np.nan).median(),
                          sparsity.reads_per_event.replace(0, np.nan).median())

    # The median ATSEs LeafCutter tested per pair, in pairs of two large and of two small cell types
    tested = sources.table("easysci.leafcutter_by_pair")
    both_large = tested[tested.group == "both large"].events_tested.median()
    both_small = tested[tested.group.str.startswith("both small")].events_tested.median()

    # The numbers
    where = "EasySci training nuclei, per mouse and cell type (samples with reads)"
    return [
        Number("EasySciCountsPerGene", float(per_gene), rounded_count(per_gene), "reads",
               f"{where}: the median expression reads per gene", "easysci.sparsity"),
        Number("EasySciReadsPerEvent", float(per_atse), decimal(per_atse), "reads",
               f"{where}: the median junction reads per ATSE", "easysci.sparsity"),
        Number("LeafCutterEventsBothLarge", float(both_large), rounded_count(both_large), "ATSEs",
               "LeafCutter on the training nuclei: the median number of ATSEs tested per pair, pairs of two large "
               "cell types", "easysci.leafcutter_by_pair"),
        Number("LeafCutterEventsBothSmall", float(both_small), word(both_small), "ATSEs",
               "LeafCutter on the training nuclei: the median number of ATSEs tested per pair, pairs of two small "
               "cell types", "easysci.leafcutter_by_pair"),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# SpliceVI against LeafCutter, per intron LeafCutter tested
# ----------------------------------------------------------------------------------------------------------------------

def pearson(x, y) -> float:
    """Pearson's r of two columns."""
    return float(np.corrcoef(x, y)[0, 1])


def leafcutter_introns(table):
    """The introns LeafCutter tested that were assessed for replication, and which method finds each DS."""
    entered = table[(table.reads_A_unseen >= MIN_READS) & (table.reads_B_unseen >= MIN_READS)]
    splicevi, leafcutter = entered.splicevi_call.astype(bool), entered.leafcutter_call.astype(bool)
    return entered, splicevi, leafcutter


def leafcutter_all_introns(sources) -> list:
    """Over every intron LeafCutter tested: their number, pairs and the r of the two methods' dPSI."""
    # Every intron LeafCutter tested, and the r of the two methods' dPSI over them
    table = sources.table("easysci.leafcutter_vs_splicevi")
    r = pearson(table.leafcutter_dpsi, table.splicevi_dpsi)

    # The introns, their pairs and the r
    where = "EasySci, introns LeafCutter tested on the training nuclei (status Success)"
    return [
        Number("LeafCutterTestedIntrons", len(table), count(len(table)), "introns", f"{where}: their number",
               "easysci.leafcutter_vs_splicevi"),
        Number("LeafCutterTestedPairs", table.pair.nunique(), count(table.pair.nunique()), "pairs",
               f"{where}: the pairs they are in", "easysci.leafcutter_vs_splicevi"),
        Number("SpliceVILeafCutterR", r, decimal(r), "r",
               f"{where}: Pearson's r of LeafCutter's and SpliceVI's dPSI (DM posterior mean)",
               "easysci.leafcutter_vs_splicevi"),
    ]


def leafcutter_posterior_mean(sources) -> list:
    """SpliceVI with the DM posterior mean against LeafCutter, on the introns assessed for replication."""
    table, splicevi, leafcutter = leafcutter_introns(sources.table("easysci.leafcutter_vs_splicevi"))
    shared, splicevi_only = table[splicevi & leafcutter], table[splicevi & ~leafcutter]
    where = (f"EasySci, introns LeafCutter tested on the training nuclei and {ASSESSED}, SpliceVI with the DM "
             f"posterior mean (DS at an expected FDR of {FDR:g})")
    source = "easysci.leafcutter_vs_splicevi"

    # The introns, and those each method or both find DS
    found = [
        Number("LeafCutterTestedCheckableIntrons", len(table), count(len(table)), "introns",
               f"{where}: their number", source),
        Number("SpliceVITestableCallsPostMean", int(splicevi.sum()), count(splicevi.sum()), "DS junctions",
               f"{where}: those SpliceVI finds DS", source),
        Number("SharedCallsPostMean", len(shared), count(len(shared)), "DS junctions",
               f"{where}: those both SpliceVI and LeafCutter find DS", source),
        Number("SharedCallsPctPostMean", len(shared) / splicevi.sum(), percent(len(shared) / splicevi.sum()),
               "share", f"{where}: the share of SpliceVI's DS junctions LeafCutter also finds", source),
        Number("LeafCutterOnlyIntronsPostMean", int((~splicevi & leafcutter).sum()),
               count((~splicevi & leafcutter).sum()), "introns", f"{where}: those only LeafCutter finds DS", source),
        Number("SpliceVIOnlyIntrons", len(splicevi_only), count(len(splicevi_only)), "introns",
               f"{where}: those only SpliceVI finds DS", source),
    ]

    # Correlations with the unseen nuclei's raw dPSI, and the sizes of the SpliceVI-only differences
    for macro, rows, column, what in (
            ("SharedRUnseenPostMean", shared, "splicevi_dpsi", "found by both: SpliceVI's dPSI"),
            ("SpliceVIOnlyRUnseen", splicevi_only, "splicevi_dpsi", "found only by SpliceVI: SpliceVI's dPSI"),
            ("SpliceVIOnlyLeafCutterRUnseen", splicevi_only, "leafcutter_dpsi",
             "found only by SpliceVI: LeafCutter's dPSI"),
            ("TestableSpliceVIRUnseen", table, "splicevi_dpsi", "all: SpliceVI's dPSI"),
            ("TestableLeafCutterRUnseen", table, "leafcutter_dpsi", "all: LeafCutter's dPSI")):
        r = pearson(rows[column], rows.raw_dpsi_unseen)
        found.append(Number(macro, r, decimal(r), "r", f"{where}, {what} against the unseen nuclei's raw dPSI "
                            "(Pearson's r)", source))
    for macro, column, what in (("SpliceVIOnlySpliceVIAbsDPSI", "splicevi_dpsi", "SpliceVI's absolute dPSI"),
                                ("SpliceVIOnlyLeafCutterAbsDPSI", "leafcutter_dpsi", "LeafCutter's absolute dPSI"),
                                ("SpliceVIOnlyRawAbsDPSI", "raw_dpsi_unseen", "the unseen nuclei's absolute raw dPSI")):
        median = float(splicevi_only[column].abs().median())
        found.append(Number(macro, median, decimal(median), "dPSI",
                            f"{where}, found only by SpliceVI: the median of {what}", source))
    return found


def leafcutter_posterior_sample(sources) -> list:
    """SpliceVI with the DM posterior sample against LeafCutter, on the introns assessed for replication."""
    table, splicevi, leafcutter = leafcutter_introns(sources.table("easysci.leafcutter_vs_splicevi_dmsample"))
    shared, leafcutter_only = table[splicevi & leafcutter], table[~splicevi & leafcutter]
    where = (f"EasySci, introns LeafCutter tested on the training nuclei and {ASSESSED}, SpliceVI with the DM "
             f"posterior sample (DS at an expected FDR of {FDR:g})")
    source = "easysci.leafcutter_vs_splicevi_dmsample"

    # SpliceVI's dPSI against the unseen nuclei's raw dPSI, on the introns both find and those only LeafCutter finds
    shared_r = pearson(shared.splicevi_dpsi, shared.raw_dpsi_unseen)
    only_r = pearson(leafcutter_only.raw_dpsi_unseen, leafcutter_only.splicevi_dpsi)

    # The counts and correlations
    return [
        Number("SpliceVITestableCallsPostSample", int(splicevi.sum()), count(splicevi.sum()), "DS junctions",
               f"{where}: those SpliceVI finds DS", source),
        Number("SharedCallsPostSample", len(shared), count(len(shared)), "DS junctions",
               f"{where}: those both SpliceVI and LeafCutter find DS", source),
        Number("SharedRUnseenPostSample", shared_r, decimal(shared_r), "r",
               f"{where}, found by both: SpliceVI's dPSI against the unseen nuclei's raw dPSI (Pearson's r)", source),
        Number("LeafCutterOnlyIntronsPostSample", len(leafcutter_only), count(len(leafcutter_only)), "introns",
               f"{where}: those only LeafCutter finds DS", source),
        Number("LeafCutterOnlySpliceVIRPostSample", only_r, decimal(only_r), "r",
               f"{where}, found only by LeafCutter: SpliceVI's dPSI against the unseen nuclei's raw dPSI (Pearson's "
               "r)", source),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# The Prkg1 example of Figure 4f
# ----------------------------------------------------------------------------------------------------------------------

def example_numbers(sources) -> list:
    """The Prkg1 example: SpliceVI's and the unseen nuclei's dPSI of the I-beta first exon's junction, and the most
    ATSE reads any mouse had in the training nuclei."""
    # The junction's row of the DS junction table
    run = setting("evaluation.easysci_figure4.candidates.junction_table")
    row = one_row(sources.table("easysci.ds_junctions", {"run": run}), pair=EXAMPLE_PAIR, junction_id=EXAMPLE_BETA)

    # The most ATSE reads of any mouse in the training nuclei
    trace = sources.table("easysci.example_trace")
    trace = trace[(trace.pair == EXAMPLE_PAIR)
                  & (trace.gene_name == row.gene_name)
                  & (trace.source == "training nuclei")]
    most = int(trace.event_reads.max())

    # The numbers
    cell_types = " against ".join(name.replace("_", " ") for name in EXAMPLE_PAIR.split("__vs__"))
    where = (f"{row.gene_name}, {cell_types}, the junction of the I-beta first exon ({EXAMPLE_BETA}), a read-supported "
             "DS junction of the transfer model with fine-tuned decoders (DM posterior sample)")
    return [
        Number("PrkgOneDPSIBeta", float(row.dpsi), decimal(row.dpsi), "dPSI", f"{where}: SpliceVI's dPSI",
               "easysci.ds_junctions"),
        Number("PrkgOneRawDPSIBetaUnseen", float(row.raw_dpsi), decimal(row.raw_dpsi), "dPSI",
               f"{where}: the raw dPSI of the unseen nuclei, pooled per cell type", "easysci.ds_junctions"),
        Number("PrkgOneMaxReadsPerMouse", most, count(most), "reads",
               f"{row.gene_name}, {cell_types}, training nuclei: the most ATSE reads of any mouse in either cell type",
               "easysci.example_trace"),
    ]


def numbers(sources) -> list:
    """Every number of the Figure 4 tables."""
    return (cell_type_numbers(sources) + pair_numbers(sources) + sparsity_numbers(sources)
            + leafcutter_all_introns(sources) + leafcutter_posterior_mean(sources)
            + leafcutter_posterior_sample(sources) + example_numbers(sources))

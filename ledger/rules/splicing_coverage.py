"""Ledger numbers of the splicing coverage evaluation (evaluate/splicing_coverage/): how many ATSEs an EasySci nucleus
and metacell observe, the size of the EasySci metacell build, and how many independent counts the reads on an observed
ATSE are worth in the TMS and AB TEST cells (effective counts M_eff, from SpliceVI's fitted concentration and from the
reads themselves)."""
import numpy as np

from evaluate.splicing_coverage.coverage_tables import ALL, MEASURED, MODEL
from ledger.ledger_rows import Number, count, decimal, one_row, rounded_count

ATLASES = {"TMS": "TMS", "Allen": "Allen"}        # dataset name in the tables -> the macros' atlas name
LABELS = {"TMS": "TMS", "Allen": "AB"}            # dataset name in the tables -> the atlas name in the text

# Column names of the observed-ATSE tables (the original names): a nucleus's metacell, and the size of each level
METACELL, SIZE = "unit", "units"

# The two estimates of M_eff (macro part, estimate label in the table, how rho is obtained). Rows are found by the
# label's first word (model-implied, data-measured), as the figure finds them
ESTIMATES = [("Model", MODEL, "rho = 1 / (1 + phi) from SpliceVI's fitted concentration phi of the ATSE (replicate 1)"),
             ("Data", MEASURED, "rho fitted per read bin from the reads themselves, against the leave-one-cell-out PSI "
                                "of the cell's tissue-cell type")]


def easysci_numbers(sources) -> list:
    """EasySci: the metacells and their nuclei, and the median ATSEs observed per nucleus and per metacell."""
    summary = sources.table("splicing_coverage.easysci_summary").set_index("level")
    nuclei = sources.table("splicing_coverage.easysci_nuclei", usecols=[METACELL, "events_observed"])
    metacells = sources.table("splicing_coverage.easysci_metacells", usecols=[METACELL, "events_observed"])

    assert summary.loc["metacell", SIZE] == len(metacells) == nuclei[METACELL].nunique(), summary
    assert summary.loc["nucleus", SIZE] == len(nuclei), summary

    # The medians, each over every nucleus or metacell
    per_nucleus = float(np.median(nuclei.events_observed))
    per_metacell = float(np.median(metacells.events_observed))
    nuclei_per_metacell = float(nuclei.groupby(METACELL).size().median())

    assert nuclei_per_metacell == summary.loc["metacell", "nuclei_per_unit_median"], nuclei_per_metacell

    # The metacells, nuclei and medians
    where = ("EasySci build with all nuclei (k-means clusters of one per 1,000 nuclei, split by cell type, condition, "
             "sex and mouse into metacells)")
    return [
        Number("MetacellsEasySci", len(metacells), count(len(metacells)), "metacells",
               f"{where}: the number of metacells (each from one mouse)", "splicing_coverage.easysci_metacells"),
        Number("NucleiEasySci", len(nuclei), count(len(nuclei)), "nuclei",
               f"{where}: the number of nuclei in the metacells", "splicing_coverage.easysci_nuclei"),
        Number("NucleiPerMetacellEasySci", nuclei_per_metacell, rounded_count(nuclei_per_metacell), "nuclei",
               f"{where}: the median number of nuclei per metacell", "splicing_coverage.easysci_nuclei"),
        Number("EventsPerNucleusEasySci", per_nucleus, rounded_count(per_nucleus), "ATSEs",
               f"{where}: the median number of ATSEs a nucleus observes (at least one read on the ATSE's junctions), "
               "over the nuclei in the metacells", "splicing_coverage.easysci_nuclei"),
        Number("EventsPerMetacellEasySci", per_metacell, rounded_count(per_metacell), "ATSEs",
               f"{where}: the median number of ATSEs a metacell observes (at least one read on the ATSE's junctions)",
               "splicing_coverage.easysci_metacells"),
    ]


def effective_count_numbers(sources) -> list:
    """TMS and AB TEST cells: the median M_eff over every observed (cell, ATSE), both estimates of rho."""
    table = sources.table("splicing_coverage.effective_counts")
    found = []
    for dataset, name in ATLASES.items():
        for part, estimate, how in ESTIMATES:
            rows = table[table.estimate.str.startswith(estimate.split(" ")[0])]
            value = float(one_row(rows, dataset=dataset, bin=ALL).meff_median)
            found.append(Number(f"MeffEvent{part}{name}", value, decimal(value, 2), "molecules",
                                f"{LABELS[dataset]} TEST cells: the median over every observed (cell, ATSE) of the "
                                "effective count M_eff = n / (1 + (n - 1) rho) of its n reads, with " + how,
                                "splicing_coverage.effective_counts"))
    return found


def numbers(sources) -> list:
    """The splicing coverage numbers."""
    return easysci_numbers(sources) + effective_count_numbers(sources)

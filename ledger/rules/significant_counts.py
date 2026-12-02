"""Ledger numbers of the counts of significant results per method (evaluate/significant_counts/): the DE genes and DS
junctions of DESeq2, LeafCutter, SpliceVI and the count test, summed over the cell-type pairs, their median per pair,
and the unique genes and ATSEs they fall in, on the downsampled AB data (at full and downsampled depth) and on EasySci
(the training nuclei)."""
from common.config import setting
from ledger.ledger_rows import Number, count, fdr, one_row

FDR = fdr()
DELTA_PSI = setting("differential_testing.delta_psi")
MIN_SUPPORT = setting("evaluation.significant_counts.min_support")

# Data set and depth of the counting tables -> the macros' data name and how the descriptions name it
DATA = {
    ("Allen", "full depth"): ("AllenFull", "AB metacells of the downsampling test at full depth"),
    ("Allen", "downsampled"): ("AllenDown", "AB metacells downsampled to EasySci depth"),
    ("EasySci", "training nuclei"): ("EasySci", "EasySci metacells (training nuclei)"),
}

# What each method's set holds: method label of the tables, kind -> (macro part, description)
SUPPORT = "SpliceVI, read support >= 3"
COUNT_TEST = "count test (k = SpliceVI's calls), read support >= 3"
METHODS = {
    ("DESeq2", "DE"): ("DESeq", f"DESeq2 DE genes (adjusted p < {FDR})"),
    ("LeafCutter", "DS"): ("LeafCutter",
                           f"LeafCutter DS junctions (cluster adjusted p < {FDR}, |dPSI| >= {DELTA_PSI})"),
    ("SpliceVI", "DE"): ("SpliceVIDE", f"SpliceVI DE genes (posterior expected FDR {FDR}, ZINB expected expression)"),
    ("SpliceVI", "DS"): ("SpliceVIDS", f"SpliceVI DS junctions (posterior expected FDR {FDR})"),
    (SUPPORT, "DS"): ("SpliceVIDSSupport",
                      f"SpliceVI DS junctions with read support (posterior expected FDR {FDR}, at least {MIN_SUPPORT} "
                      "metacells with reads on the ATSE in each cell type)"),
    (COUNT_TEST, "DS"): ("CountTest",
                         "count test DS junctions (in each pair its top junctions, as many as SpliceVI's DS junctions "
                         "with read support, kept with the same read support)"),
}

# The sets the paper cites: (table, data set, depth, method label, kind). SpliceVI on the full-depth AB data is in the
# extension table, every other set in the main table.
SETS = [
    ("significant_counts.counts", "Allen", "full depth", "DESeq2", "DE"),
    ("significant_counts.counts", "Allen", "full depth", "LeafCutter", "DS"),
    ("significant_counts.extensions", "Allen", "full depth", "SpliceVI", "DE"),
    ("significant_counts.extensions", "Allen", "full depth", "SpliceVI", "DS"),
    ("significant_counts.extensions", "Allen", "full depth", SUPPORT, "DS"),
    ("significant_counts.counts", "Allen", "downsampled", "DESeq2", "DE"),
    ("significant_counts.counts", "Allen", "downsampled", "LeafCutter", "DS"),
    ("significant_counts.counts", "Allen", "downsampled", "SpliceVI", "DE"),
    ("significant_counts.counts", "Allen", "downsampled", "SpliceVI", "DS"),
    ("significant_counts.counts", "Allen", "downsampled", SUPPORT, "DS"),
    ("significant_counts.counts", "EasySci", "training nuclei", "DESeq2", "DE"),
    ("significant_counts.counts", "EasySci", "training nuclei", "LeafCutter", "DS"),
    ("significant_counts.counts", "EasySci", "training nuclei", "SpliceVI", "DE"),
    ("significant_counts.counts", "EasySci", "training nuclei", SUPPORT, "DS"),
    ("significant_counts.counts", "EasySci", "training nuclei", COUNT_TEST, "DS"),
]

# Columns of the tables -> (macro suffix, what the number is)
STATISTICS = {
    "calls": ("Calls", "the number per cell-type pair, summed over the {pairs} pairs"),
    "median_calls_per_pair": ("MedianPerPair", "the median number per cell-type pair over the {pairs} pairs"),
    "unique_genes": ("Genes", "the distinct genes over the {pairs} pairs"),
    "unique_atses": ("ATSEs", "the distinct ATSEs over the {pairs} pairs"),
}


def unit_of(column: str, kind: str) -> str:
    """What a number counts: genes, ATSEs, or the features of the set (DE genes or DS junctions)."""
    if column == "unique_genes":
        return "genes"
    if column == "unique_atses":
        return "ATSEs"
    return "genes" if kind == "DE" else "junctions"


def set_numbers(row, table_name: str, method: str, kind: str) -> list:
    """The totals, median per pair, unique genes and (for DS junctions) unique ATSEs of one set."""
    data_name, data_text = DATA[(row.dataset, row.depth)]
    method_name, method_text = METHODS[(method, kind)]
    columns = ["calls", "median_calls_per_pair", "unique_genes"] + (["unique_atses"] if kind == "DS" else [])

    found = []
    for column in columns:
        suffix, what = STATISTICS[column]
        value = float(row[column])
        description = f"{data_text}, {method_text}: {what.format(pairs=int(row.pairs))}"
        found.append(Number(f"Counts{data_name}{method_name}{suffix}", value, count(value), unit_of(column, kind),
                            description, table_name))
    return found


def pair_numbers(counts) -> list:
    """The number of cell-type pairs tested on the downsampled AB data and on EasySci."""
    found = []
    for dataset, macro, what in (("Allen", "CountsAllenPairs", "AB metacells of the downsampling test"),
                                 ("EasySci", "CountsEasySciPairs", "EasySci metacells")):
        pairs = counts[counts.dataset == dataset].pairs.unique()

        assert len(pairs) == 1, (dataset, pairs)

        found.append(Number(macro, int(pairs[0]), count(pairs[0]), "pairs",
                            f"{what}: cell-type pairs tested by every method", "significant_counts.counts"))
    return found


def untestable_number(counts) -> Number:
    """The ATSEs with SpliceVI DS junctions with read support on EasySci that LeafCutter could not test in any pair
    where they are significant."""
    row = one_row(counts, dataset="EasySci", depth="training nuclei", method=SUPPORT, kind="DS")
    value = float(row.atses_untestable_every_pair)
    description = (f"{DATA[('EasySci', 'training nuclei')][1]}, {METHODS[(SUPPORT, 'DS')][1]}: ATSEs whose DS "
                   "junctions LeafCutter could not test on the training nuclei in every pair where they are "
                   f"significant ({int(row.pairs)} pairs)")
    return Number("CountsEasySciSpliceVIDSSupportATSEsUntestableEvery", value, count(value), "ATSEs", description,
                  "significant_counts.counts")


def numbers(sources) -> list:
    """The counts of significant results of every method, data set and depth."""
    tables = {name: sources.table(name) for name in ("significant_counts.counts", "significant_counts.extensions")}

    # Each set's totals, median per pair and unique genes and ATSEs
    found = []
    for table_name, dataset, depth, method, kind in SETS:
        row = one_row(tables[table_name], dataset=dataset, depth=depth, method=method, kind=kind)
        found += set_numbers(row, table_name, method, kind)

    # The pairs, and the ATSEs LeafCutter could not test
    counts = tables["significant_counts.counts"]
    found += pair_numbers(counts)
    found.append(untestable_number(counts))
    return found

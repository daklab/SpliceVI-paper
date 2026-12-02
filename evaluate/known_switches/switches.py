"""Shared helper functions for the known-switch evaluations: the ATSE list, cell groups, the random halves of the
TEST animals, the single-cell departures of Figure 2b and the SD bins of the genome-wide test (also read by the figures
and the ledger). The decoding with an ATSE's fold hidden is in common/splicevi_models.py.

Settings: evaluation.known_switches of config/settings.yaml.
"""
import numpy as np
import pandas as pd

# Settings that can be changed on the command line: option -> path in evaluation.known_switches
OPTIONS = {"fold_seed": ("atse_folds", "seed"),
           "n_splits": ("donor_halves", "n_splits"),
           "donor_seed": ("donor_halves", "seed"),
           "min_cells_per_half": ("min_cells_per_half",),
           "min_reads_per_cell": ("min_reads_per_cell",)}


def atse_table(settings) -> pd.DataFrame:
    """The known-switch ATSEs in the order of the settings: set (primary / secondary), name and scored junction."""
    return pd.DataFrame(settings["atses"])


def cell_groups(obs) -> np.ndarray:
    """The cell group of each cell: its cell_ontology_class without the leading cluster number."""
    classes = obs["cell_ontology_class"].astype(str).values
    return np.array([name.split("_", 1)[1] if "_" in name else name for name in classes])


def donor_halves(mice, settings) -> list:
    """Random halves of the animals, one set of animal ids (half A) per split."""
    halves = settings["donor_halves"]
    rng = np.random.default_rng(halves["seed"])
    animals = np.unique(mice)
    return [set(rng.permutation(animals)[: len(animals) // 2]) for _ in range(halves["n_splits"])]


def qualifying_groups(groups, in_half_a, observed, min_cells: int):
    """For each cell group with at least min_cells observing cells in both halves: (group, half-A cells, half-B cells),
    with the cells as boolean masks over all cells."""
    for group in np.unique(groups):
        half_a = (groups == group) & in_half_a & observed
        half_b = (groups == group) & ~in_half_a & observed
        if half_a.sum() < min_cells or half_b.sum() < min_cells:
            continue
        yield group, half_a, half_b


def single_cell_departures(cells, atse: str, min_reads: int) -> pd.DataFrame:
    """Per cell with at least min_reads reads on the ATSE whose cell group has other such reads (cells = one replicate's
    cells file, written by score_switches.py): the observed departure from the leave-one-out read-pooled PSI of its
    group, and SpliceVI's departure from the mean prediction of its group."""
    # The cells with at least min_reads reads on the ATSE: their reads, observed PSI and decoded PSI
    e = list(cells["events"]).index(atse)
    atse_reads, junction_reads = cells["N"][:, e], cells["K"][:, e]
    enough = atse_reads >= min_reads
    table = pd.DataFrame({"cell": cells["cells"][enough],
                          "group": cells["sub"][enough],
                          "k": junction_reads[enough],
                          "n": atse_reads[enough],
                          "observed": junction_reads[enough] / atse_reads[enough],
                          "decoder": cells["DEC"][enough, e]})

    # The leave-one-out read-pooled PSI of the cell's group, for cells whose group has other reads
    group_k, group_n = table.groupby("group").k.transform("sum"), table.groupby("group").n.transform("sum")
    table = table[(group_n - table.n) > 0].copy()
    table["group_mean_loo"] = (group_k - table.k)[table.index] / (group_n - table.n)[table.index]

    # The observed and the predicted departures
    table["observed_departure"] = table.observed - table.group_mean_loo
    table["predicted_departure"] = table.decoder - table.groupby("group").decoder.transform("mean")
    return table


def sd_bins(junctions: pd.DataFrame, min_sd: float, edges: dict) -> list:
    """The junctions in each bin of the SD of their observed PSI across cell groups (column sd_observed_median of
    score_every_atse.py's per_junction table), as (bin name, lower edge, upper edge, junctions). edges maps each bin's
    name to its upper edge (evaluation.known_switches.every_atse.sd_bin_edges, the last None for no upper edge), and
    the first bin starts at min_sd."""
    bins, lower = [], min_sd
    for name, upper in edges.items():
        in_bin = (junctions.sd_observed_median >= lower) & ((junctions.sd_observed_median < upper) if upper else True)
        bins.append((name, lower, upper, junctions[in_bin]))
        lower = upper
    return bins

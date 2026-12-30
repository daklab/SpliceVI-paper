"""Ledger numbers of the known-switch evaluation (evaluate/known_switches/): how well SpliceVI's prediction follows
known neuronal splicing switches across AB cell groups (Figure 2a), in single cells (Figure 2b) and between excitatory
and inhibitory neurons of each mouse (switch classes supplementary figure), and the same test on every junction of
every ATSE (genome-wide imputation supplementary figure). All on the AB TEST cells, with each ATSE hidden from the
encoder."""
import numpy as np
import pandas as pd

from common.config import setting
from evaluate.known_switches.switches import sd_bins, single_cell_departures
from ledger.ledger_rows import Number, count, decimal, percent, word

# The seven positive-control ATSEs, four of them drawn in Figure 2a (names in the tables) -> the macros' ATSE name
SWITCHES = {
    "Nrxn1 SS4": "NrxnOne",
    "Nrxn2 SS4": "NrxnTwo",
    "Nrxn3 SS4": "NrxnThree",
    "Gria2 flip/flop": "Gria",
    "Grin1 exon 5": "Grin",
    "Agrn z site": "AgrnZ",
    "Agrn y site": "AgrnY",
}

# Which results the paper reports (config/settings.yaml, ledger.known_switches): the two Agrn sites, which vary little
# across cell groups, and the neuron class with the higher PSI in most mice per ATSE of the class tests
AGRN_SITES = tuple(setting("ledger.known_switches.agrn_sites"))
HIGHER_CLASS = setting("ledger.known_switches.higher_class")

# The method labels of the scoring tables
DECODER = "decoder"
RAW = "raw half-A pseudobulk"


def split_text(settings) -> str:
    """How the across-group measures are summarized, in words."""
    return (f"median over {settings['donor_halves']['n_splits']} random halves of the TEST mice x "
            f"{len(settings['replicates'])} replicates")


def switch_names(settings) -> list:
    """The positive-control ATSEs, which must be the primary set of the settings."""
    primary = [atse["name"] for atse in settings["atses"] if atse["set"] == "primary"]

    assert sorted(primary) == sorted(SWITCHES), primary

    return list(SWITCHES)


def controls_without_agrn() -> list:
    """The positive controls other than the Agrn sites."""
    return [name for name in SWITCHES if name not in AGRN_SITES]


# How the descriptions name the positive controls other than the Agrn sites, and the Agrn sites
OTHER_CONTROLS = word(len(controls_without_agrn()))
AGRN_TEXT = f"{word(len(AGRN_SITES))} Agrn sites"


# ----------------------------------------------------------------------------------------------------------------------
# Figure 2a: r across cell groups
# ----------------------------------------------------------------------------------------------------------------------

def median_r(sources, settings) -> pd.DataFrame:
    """Per positive-control ATSE and method, the median r across cell groups over the splits of all replicates."""
    tables = [sources.table("known_switches.subclass", {"rep": rep}) for rep in settings["replicates"]]
    scores = pd.concat(tables)
    scores = scores[scores.set == "primary"]
    return scores.groupby(["event", "method"]).r_across_subclasses.median().unstack()


def r_numbers(sources, settings) -> list:
    """r across cell groups of the decoder and of raw half A, per ATSE, and the decoder's lowest over the controls
    other than the Agrn sites."""
    medians = median_r(sources, settings)
    against = "and the read-pooled PSI observed in the other half"
    found = []

    # The decoder and raw half A per ATSE
    for name in switch_names(settings):
        r = medians.loc[name, DECODER]
        found.append(Number(f"SwitchR{SWITCHES[name]}", r, decimal(r), "r",
                            f"{name}: r across cell groups between SpliceVI's read-weighted mean prediction in one "
                            f"half of the AB TEST mice {against}, {split_text(settings)}",
                            "known_switches.subclass"))
        r = medians.loc[name, RAW]
        found.append(Number(f"SwitchRawR{SWITCHES[name]}", r, decimal(r), "r",
                            f"{name}: r across cell groups between the read-pooled PSI of one half of the AB TEST mice "
                            f"{against}, {split_text(settings)}",
                            "known_switches.subclass"))

    # The decoder's lowest r over the positive controls other than the Agrn sites
    lowest = medians.loc[controls_without_agrn(), DECODER].min()
    found.append(Number("SwitchRMin", lowest, decimal(lowest), "r",
                        "The lowest r across cell groups of SpliceVI's prediction (SwitchR) over the "
                        f"{OTHER_CONTROLS} positive-control ATSEs other than the {AGRN_TEXT}",
                        "known_switches.subclass"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Figure 2a: rank correlation, error, read coverage and spread
# ----------------------------------------------------------------------------------------------------------------------

def extra_numbers(sources, settings) -> list:
    """Spearman rho and mean absolute error across cell groups, of the decoder and of raw half A, per ATSE."""
    extra = sources.table("known_switches.switch_extra").set_index("event")
    measures = [
        ("SwitchRho", "rho_decoder", 2, "rho", "Spearman rho across cell groups, SpliceVI's prediction"),
        ("SwitchRawRho", "rho_raw", 2, "rho", "Spearman rho across cell groups, the read-pooled PSI"),
        ("SwitchMAE", "mae_decoder", 3, "PSI", "mean absolute error across cell groups, SpliceVI's prediction"),
        ("SwitchRawMAE", "mae_raw", 3, "PSI", "mean absolute error across cell groups, the read-pooled PSI"),
    ]

    found = []
    for name in switch_names(settings):
        for prefix, column, places, measured_in, what in measures:
            value = extra.loc[name, column]
            found.append(Number(f"{prefix}{SWITCHES[name]}", value, decimal(value, places), measured_in,
                                f"{name}: {what} in one half of the AB TEST mice against the read-pooled PSI observed "
                                f"in the other half, {split_text(settings)}",
                                "known_switches.switch_extra"))
    return found


def coverage_numbers(sources, settings) -> list:
    """The share of AB TEST cells with reads on each ATSE, and the spread of the observed PSI across cell groups."""
    coverage = sources.table("known_switches.event_coverage").set_index("event")

    found = []
    for name in switch_names(settings):
        share = coverage.loc[name, "observing_share"]
        found.append(Number(f"SwitchObsPct{SWITCHES[name]}", share, percent(share), "share",
                            f"{name}: share of the AB TEST cells with at least one read on the ATSE",
                            "known_switches.event_coverage"))
        spread = coverage.loc[name, "halfB_truth_sd_across_scored_groups_median"]
        found.append(Number(f"SwitchSpread{SWITCHES[name]}", spread, decimal(spread), "PSI SD",
                            f"{name}: SD across the scored cell groups of the read-pooled PSI observed in one half of "
                            f"the AB TEST mice, {split_text(settings)}",
                            "known_switches.event_coverage"))
    return found


def weighting_number(sources) -> Number:
    """The largest change of SwitchR over the positive controls other than the Agrn sites when the half-A prediction
    is not read-weighted."""
    check = sources.table("known_switches.weighting_check")
    medians = check.groupby(["event", "method"]).r.median().unstack().loc[controls_without_agrn()]

    # Unweighted over the same cells, or over all half-A cells of the group, against read-weighted
    unweighted = (medians.unweighted - medians.weighted).abs().max()
    all_cells = (medians.all_cells - medians.weighted).abs().max()
    largest = max(unweighted, all_cells)

    return Number("SwitchWeightingMaxDiff", largest, decimal(largest), "r",
                  f"The largest change of SwitchR over the {OTHER_CONTROLS} positive-control ATSEs other than the "
                  f"{AGRN_TEXT} when SpliceVI's mean prediction of a cell group is unweighted over the same cells or "
                  "taken over all its cells in the half, instead of weighted by the cells' reads on the ATSE",
                  "known_switches.weighting_check")


# ----------------------------------------------------------------------------------------------------------------------
# Switch classes: excitatory against inhibitory neurons per mouse
# ----------------------------------------------------------------------------------------------------------------------

def mice_higher(values: pd.DataFrame, name: str, kind: str, higher: str) -> int:
    """Mice whose PSI (imputed or observed) of one ATSE is higher in the given neuron class than in the other."""
    lower = "inhibitory" if higher == "excitatory" else "excitatory"
    by_mouse = values[values.event == name].pivot(index="mouse", columns="cls", values=kind).dropna()
    return int((by_mouse[higher] > by_mouse[lower]).sum())


def class_numbers(sources, settings) -> list:
    """Per ATSE of the class tests: the mice tested, and the mice with the higher PSI in the expected class."""
    tests = sources.table("known_switches.class_tests").set_index("event")
    values = sources.table("known_switches.class_mouse_values")
    min_cells = settings["class_tests"]["min_cells"]

    found = []
    for name in settings["class_tests"]["atses"]:
        part, mice_tested = SWITCHES[name], int(tests.loc[name, "n_mice"])
        found.append(Number(f"SwitchClassMice{part}", mice_tested, count(mice_tested), "mice",
                            f"{name}: AB TEST mice with at least {min_cells} cells with reads on the ATSE among both "
                            "their excitatory and their inhibitory neurons",
                            "known_switches.class_tests"))

        # Mice with the higher PSI in the expected class, imputed (read-weighted prediction) and observed (read-pooled)
        higher = HIGHER_CLASS[name]
        for kind in ("imputed", "observed"):
            mice = mice_higher(values, name, kind, higher)
            found.append(Number(f"SwitchClassMice{higher[:3].capitalize()}Higher{kind.capitalize()}{part}", mice,
                                count(mice), "mice",
                                f"{name}: mice of SwitchClassMice{part} whose {kind} PSI is higher in their {higher} "
                                "neurons than in their neurons of the other class",
                                "known_switches.class_mouse_values"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Figure 2b: Gria2 flip in single cells
# ----------------------------------------------------------------------------------------------------------------------

def single_cell_numbers(sources, settings) -> list:
    """The cells of the Gria2 flip single-cell calibration and their within-group r (replicate 1)."""
    replicate, atse = settings["replicates"][0], settings["single_cell_atse"]
    min_reads = settings["min_reads_per_cell"]
    cells = np.load(sources.path("known_switches.cells", rep=replicate), allow_pickle=True)
    table = single_cell_departures(cells, atse, min_reads)
    r = float(np.corrcoef(table.predicted_departure, table.observed_departure)[0, 1])
    where = f"{atse}, AB TEST cells with at least {min_reads} reads on the ATSE, replicate {replicate}"

    return [Number("GriaCalibCells", len(table), count(len(table)), "cells",
                   f"{where}: the cells whose cell group has reads in other such cells",
                   "known_switches.cells"),
            Number("GriaCalibWithinR", r, decimal(r), "r",
                   f"{where}: r across cells between the observed departure from the leave-one-out read-pooled PSI of "
                   "the cell's group and SpliceVI's departure from the mean prediction of the group",
                   "known_switches.cells")]


# ----------------------------------------------------------------------------------------------------------------------
# Every junction of every ATSE
# ----------------------------------------------------------------------------------------------------------------------

def junction_set_numbers(junctions: pd.DataFrame, min_sd: float) -> list:
    """The junctions whose observed PSI varies across cell groups: how many, their ATSEs, the median r of SpliceVI and
    of the split-half reference, and the share where SpliceVI's r reaches the reference's."""
    varying = junctions[junctions.scored & junctions.varies]
    which = (f"scored junctions whose observed PSI varies across cell groups (median over the splits of its SD across "
             f"groups at least {min_sd})")
    imputed, ceiling = varying.r_imputed.median(), varying.r_ceiling.median()
    share = (varying.r_imputed >= varying.r_ceiling).mean()
    source = "known_switches.per_junction"

    return [Number("ImputeVaryJunctions", len(varying), count(len(varying)), "junctions", f"The {which}", source),
            Number("ImputeVaryATSEs", varying.event_id.nunique(), count(varying.event_id.nunique()), "ATSEs",
                   f"The ATSEs of the {which}", source),
            Number("ImputeVaryRMedian", imputed, decimal(imputed), "r",
                   f"Median over the {which} of r across cell groups between SpliceVI's read-weighted mean prediction "
                   "in one half of the AB TEST mice and the read-pooled PSI observed in the other half (median over "
                   "the splits and replicates)", source),
            Number("ImputeVaryCeilMedian", ceiling, decimal(ceiling), "r",
                   f"Median over the {which} of the split-half reference: r across cell groups between the read-pooled "
                   "PSI of the two halves (median over the splits)", source),
            Number("ImputeVaryShareAboveCeil", share, percent(share), "share",
                   f"Share of the {which} where SpliceVI's r is at least the split-half reference's", source)]


def sd_bin_numbers(junctions: pd.DataFrame, every_atse: dict) -> list:
    """The scored junctions in each bin of the SD of their observed PSI across cell groups."""
    found = []
    for name, lower, upper, in_bin in sd_bins(junctions[junctions.scored], every_atse["min_sd_observed"],
                                              every_atse["sd_bin_edges"]):
        limits = f"from {lower:.2f} to below {upper:.2f}" if upper else f"at least {lower:.2f}"
        found.append(Number(f"ImputeBin{name}Junctions", len(in_bin), count(len(in_bin)), "junctions",
                            "Scored junctions whose median over the splits of the SD of their observed PSI across cell "
                            f"groups is {limits}",
                            "known_switches.per_junction"))
    return found


def control_numbers(sources) -> list:
    """The percentiles of the positive-control junctions among the varying junctions."""
    controls = sources.table("known_switches.controls").set_index("event")
    percentiles = controls.loc[controls_without_agrn(), "percentile_among_varying"]
    agrn_z = controls.loc[AGRN_SITES[0], "percentile_among_varying"]
    what = "percentile of SpliceVI's r among the varying junctions (ImputeVaryJunctions)"
    source = "known_switches.controls"

    return [Number("ImputeControlPctMin", percentiles.min(), decimal(percentiles.min(), 0), "percentile",
                   f"The lowest {what} over the {OTHER_CONTROLS} positive-control ATSEs other than the {AGRN_TEXT}",
                   source),
            Number("ImputeControlPctMax", percentiles.max(), decimal(percentiles.max(), 0), "percentile",
                   f"The highest {what} over the same {OTHER_CONTROLS} ATSEs", source),
            Number("ImputeControlAgrnZPct", agrn_z, decimal(agrn_z, 0), "percentile",
                   f"{AGRN_SITES[0]}: the {what}", source)]


def every_atse_numbers(sources, settings) -> list:
    """The genome-wide test: the junctions and ATSEs of the model, the varying junctions and the positive controls."""
    junctions = sources.table("known_switches.per_junction")
    min_sd = settings["every_atse"]["min_sd_observed"]
    atses = junctions.event_id.nunique()

    found = [Number("ImputeAllJunctionsTotal", len(junctions), count(len(junctions)), "junctions",
                    "The junctions of the AB SpliceVI model (every junction of every ATSE)",
                    "known_switches.per_junction"),
             Number("ImputeAllATSEsTotal", atses, count(atses), "ATSEs", "The ATSEs of the AB SpliceVI model",
                    "known_switches.per_junction")]
    found += junction_set_numbers(junctions, min_sd)
    found += sd_bin_numbers(junctions, settings["every_atse"])
    found += control_numbers(sources)
    return found


def numbers(sources) -> list:
    """The known-switch numbers."""
    settings = setting("evaluation.known_switches")
    return (r_numbers(sources, settings)
            + extra_numbers(sources, settings)
            + coverage_numbers(sources, settings)
            + [weighting_number(sources)]
            + class_numbers(sources, settings)
            + single_cell_numbers(sources, settings)
            + every_atse_numbers(sources, settings))

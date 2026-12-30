"""Ledger numbers of the downsampled AB evaluation (data/downsample_allen.py, evaluate/downsampled_allen/): the AB
metacells downsampled to EasySci depth, the model trained on them, and the DE genes and DS junctions found on the
downsampled data scored against the same metacells at full depth (Figure 3 and its supplementary panels)."""
import numpy as np

from common.celltypes import neuron_glia_pair_group
from common.config import setting
from ledger.ledger_rows import (Number, count, decimal, fdr_label, model_records, nearest_hundred, one_row, percent,
                                percent_rounded_up)

FDR_TEXT = fdr_label()                     # the FDR level the text quotes, as the tables and descriptions name it
SUPPORTED_BINS = ["3-9", "10-49", "50+"]   # the read-support bins of at least 3 metacells
EXAMPLE = setting("evaluation.downsampled_allen.figure3_example")   # the example of Figure 3 (pair and junction)
CELLS_PER_METACELL = setting("downsampling.cells_per_metacell")

# The two cell types of the Figure 3 example (macro part, cell type, how the text names it)
EXAMPLE_TYPES = list(zip(("Exc", "Inh"), EXAMPLE["pair"].split("__vs__"), ("excitatory", "inhibitory")))

# The precision at which the real DS junctions found are counted, and its suffix in the tables' column names
PRECISION = setting("evaluation.downsampled_allen.count_test_followups.overlap_precision")
AT_PRECISION = f"{PRECISION:g}"

# The PSI prior strength of the model trained with the prior, and the scoring run of its DM posterior sample DS
# junctions (evaluation.downsampled_allen.figure_tables.ds_by_read_support)
KAPPA = setting("training.splicevi.downsampled_allen_psi_prior.init.psi_prior_pseudocount")
PRIOR_SAMPLE_RUN = next(run for run, folder in
                        setting("evaluation.downsampled_allen.figure_tables.ds_by_read_support").items()
                        if folder == "downsampled_allen_psi_prior/zinb_mean_and_posterior_sample")

# The SpliceVI DE settings of the scoring tables (macro part, method label, what the setting is)
DE_SETTINGS = [("Decoder", "SpliceVI thinned_default", "the decoder's expression scale"),
               ("ZINBExpected", "SpliceVI thinned_zinbexpected", "the ZINB expected expression"),
               ("ZINBSample", "SpliceVI thinned_zinbsample", "ZINB posterior samples")]
SLOPE_METHODS = [("Decoder", "SpliceVI decoder", "SpliceVI with the decoder's expression scale"),
                 ("ZINBExpected", "SpliceVI zinb_expected", "SpliceVI with the ZINB expected expression"),
                 ("DESeqThinned", "DESeq2 thinned", "DESeq2 on the downsampled pseudobulk")]

DOWNSAMPLED = "Downsampled AB data"
SCORED = "scored against the same metacells at full depth"


# ----------------------------------------------------------------------------------------------------------------------
# The downsampled data
# ----------------------------------------------------------------------------------------------------------------------

def downsampled_obs(sources, depth: str):
    """The metacells of the downsampled (depth "thinned") or full-depth ("full") AB splicing data: cells, cell type
    and donor group (summaries.downsampled_obs, from downsampled_allen.thinned_splicing / full_splicing)."""
    return sources.table("summaries.downsampled_obs", {"depth": depth}, keep_default_na=False,
                         dtype={"metacell": str, "broad_cell_type": str, "animal": str})


def metacell_numbers(sources) -> list:
    """The downsampled metacells: how many, of which cell types and donor groups, and cells per metacell."""
    obs = downsampled_obs(sources, "thinned")
    quality = sources.table("downsampled_allen.sim_qc").set_index("data")
    cells = obs.n_cells.astype(float)
    types = obs.broad_cell_type.astype(str).value_counts()
    source = "downsampled_allen.thinned_splicing"

    # The metacells, from the depth summary
    metacells = int(quality.loc["Allen thinned", "units"])   # column name of the original table
    found = [Number("ThinMetacells", metacells, count(metacells), "metacells",
                    f"{DOWNSAMPLED}: the number of metacells (AB cells pooled within donor group and cell type)",
                    "downsampled_allen.sim_qc")]

    # Per metacell and per cell type, from the downsampled data's obs
    found += [
        Number("ThinCellsPerMetacellMedian", cells.median(), count(cells.median()), "cells",
               f"{DOWNSAMPLED}: the median number of AB cells per metacell", source),
        Number("ThinCellsPerMetacellMean", cells.mean(), decimal(cells.mean(), 1), "cells",
               f"{DOWNSAMPLED}: the mean number of AB cells per metacell", source),
        Number("ThinCellTypes", len(types), count(len(types)), "cell types",
               f"{DOWNSAMPLED}: the number of cell types", source),
        Number("ThinDonorGroups", obs.animal.nunique(), count(obs.animal.nunique()), "donor groups",
               f"{DOWNSAMPLED}: the number of donor groups (groups of mice, each playing one EasySci animal)", source),
    ]

    # The metacells of the two cell types of the Figure 3 example
    for part, cell_type, name in EXAMPLE_TYPES:
        found.append(Number(f"ThinMetacells{part}", int(types[cell_type]), count(types[cell_type]), "metacells",
                            f"{DOWNSAMPLED}: the metacells of {name} neurons", source))
    return found


def donor_group_numbers(sources) -> list:
    """The AB mice and the donor groups they are placed in."""
    groups = sources.table("downsampled_allen.donor_groups")
    mice_per_group = groups.groupby("group").size()
    obs = downsampled_obs(sources, "full")
    cells_per_mouse = obs.n_cells.astype(float).sum() / len(groups)
    source = "downsampled_allen.donor_groups"

    # The mice
    found = [Number("ThinAllenMice", len(groups), count(len(groups)), "mice",
                    "Downsampling of the AB data: the AB mice placed in donor groups", source),
             Number("ThinCellsPerMouseApprox", cells_per_mouse, nearest_hundred(cells_per_mouse), "cells",
                    "Downsampling of the AB data: the AB cells in all metacells divided by the number of mice, rounded "
                    "to the nearest hundred", (source, "downsampled_allen.full_splicing"))]

    # The male and female groups and their mice
    for part, sex in (("Male", "male"), ("Female", "female")):
        sizes = mice_per_group[mice_per_group.index.str.startswith(f"{sex}_")]
        found += [
            Number(f"Thin{part}Groups", len(sizes), count(len(sizes)), "donor groups",
                   f"Downsampling of the AB data: the donor groups of {sex} mice", source),
            Number(f"Thin{part}GroupMiceMin", int(sizes.min()), count(sizes.min()), "mice",
                   f"Downsampling of the AB data: the fewest mice in a donor group of {sex} mice", source),
            Number(f"Thin{part}GroupMiceMax", int(sizes.max()), count(sizes.max()), "mice",
                   f"Downsampling of the AB data: the most mice in a donor group of {sex} mice", source),
        ]
    return found


def groups_per_cell_type_numbers(sources) -> list:
    """The donor groups with metacells of each cell type."""
    # The donor groups per cell type, and the fewest of the cell types other than the DG and CA / SUB neurons
    obs = downsampled_obs(sources, "full")
    groups = obs.groupby(obs.broad_cell_type.astype(str)).animal.nunique()
    others = groups.drop(["DG_neurons", "CA_SUB_neurons"]).min()

    # The DG and CA / SUB neurons, and the other cell types
    source = "downsampled_allen.full_splicing"
    where = "Downsampling of the AB data: the donor groups with metacells of"
    return [
        Number("ThinGroupsDG", int(groups["DG_neurons"]), count(groups["DG_neurons"]), "donor groups",
               f"{where} DG neurons", source),
        Number("ThinGroupsCASUB", int(groups["CA_SUB_neurons"]), count(groups["CA_SUB_neurons"]), "donor groups",
               f"{where} CA / SUB neurons", source),
        Number("ThinGroupsOtherMin", int(others), count(others), "donor groups",
               f"{where} each other cell type, the fewest over those cell types", source),
    ]


def lift(rates, kind: str, target_nuclei: float) -> float:
    """The factor the keep rates of one kind of feature were raised by, recovered from the rate table: each rate below
    the cap of 1 is the factor times the feature's profile T * m_EasySci / (k * m_AB)."""
    rows = rates[(rates.kind == kind)
                 & (rates.rate > 0)
                 & (rates.rate < 1)]
    profile = target_nuclei * rows.m_easysci / (CELLS_PER_METACELL * rows.m_allen)
    factors = rows.rate / profile

    assert np.allclose(factors, factors.median(), rtol=1e-6), (kind, factors.min(), factors.max())

    return float(factors.median())


def keep_rate_numbers(sources) -> list:
    """The keep rates of the downsampling: junctions EasySci never reads and the lift of the rates."""
    rates = sources.table("downsampled_allen.feature_rates")
    quality = sources.table("downsampled_allen.sim_qc").set_index("data")
    target_nuclei = float(quality.loc["EasySci", "median_cells_per_unit"])   # T, EasySci's median nuclei per metacell

    # The junctions EasySci never reads
    zero = float((rates[rates.kind == "junction"].rate == 0).mean())
    found = [Number("ThinZeroRateJunctionPct", zero, percent(zero), "share",
                    "Downsampling of the AB data: the share of junctions with keep rate 0 (no EasySci reads)",
                    "downsampled_allen.feature_rates")]

    # The lift of the rates, for genes and junctions
    for part, kind in (("Genes", "gene"), ("Junctions", "junction")):
        value = lift(rates, kind, target_nuclei)
        found.append(Number(f"ThinLift{part}", value, decimal(value), "factor",
                            f"Downsampling of the AB data: the factor by which the {kind} keep rates were raised so "
                            "the most limited cell type can reach its EasySci depth, recovered from the keep rates "
                            "below the cap of 1",
                            ("downsampled_allen.feature_rates", "downsampled_allen.sim_qc")))
    return found


def depth_match_numbers(sources) -> list:
    """How closely the downsampled data follow EasySci's depth and coverage pattern."""
    by_type = sources.table("downsampled_allen.sim_qc_by_type", index_col=0)
    quality = sources.table("downsampled_allen.sim_qc").set_index("data")
    column = "junction_observed_share_spearman_vs_easysci"

    # The largest relative difference of the junction reads per metacell from EasySci's
    deviation = float((by_type["Allen thinned junction reads"] / by_type["EasySci junction reads"] - 1).abs().max())
    found = [Number("ThinDepthMatchPct", deviation, percent_rounded_up(deviation), "share",
                    f"{DOWNSAMPLED}: the largest relative difference, over the cell types shared with EasySci, between "
                    "the junction reads per metacell of the downsampled data and of EasySci, rounded up to a whole "
                    "percent (an upper bound)",
                    "downsampled_allen.sim_qc_by_type")]

    # Spearman correlation of the per-junction share of metacells with reads with EasySci's
    for part, row, what in (("Thinned", "Allen thinned", "the downsampled data"),
                            ("Full", "Allen full", "the same metacells at full depth")):
        value = float(quality.loc[row, column])
        found.append(Number(f"ThinSpearman{part}", value, decimal(value), "Spearman rho",
                            f"Spearman correlation over junctions between the share of metacells with reads on the "
                            f"junction's ATSE in {what} and in EasySci",
                            "downsampled_allen.sim_qc"))
    return found


def training_numbers(sources) -> list:
    """The training of the model on the downsampled data."""
    # The epochs in the saved model's training history
    epochs = int(model_records(sources, "downsampled_allen")["downsampled_epochs"])

    # The epochs trained
    return [Number("ThinTrainEpochs", epochs, count(epochs), "epochs",
                   "SpliceVI trained on the downsampled AB data: the epochs in the model's training history",
                   "downsampled_allen.model")]


# ----------------------------------------------------------------------------------------------------------------------
# The cell-type pairs and the full-depth truth
# ----------------------------------------------------------------------------------------------------------------------

def pair_numbers(sources) -> list:
    """The cell-type pairs, by kind, and the donor groups each pair's full-depth tests have."""
    pairs = sorted(sources.table("downsampled_allen.scores").pair.unique())
    kinds = [neuron_glia_pair_group(pair) for pair in pairs]

    # The pairs
    found = [Number("ThinPairs", len(pairs), count(len(pairs)), "pairs",
                    f"{DOWNSAMPLED}: the cell-type pairs {SCORED}", "downsampled_allen.scores")]

    # Pairs by kind
    for part, kind, what in (("NeuronNeuron", "neuron-neuron", "two neuron types"),
                             ("NeuronGlia", "neuron-glia", "a neuron type and a glial type"),
                             ("GliaGlia", "glia-glia", "two glial types")):
        found.append(Number(f"ThinPairs{part}", kinds.count(kind), count(kinds.count(kind)), "pairs",
                            f"{DOWNSAMPLED}: the scored cell-type pairs of {what}", "downsampled_allen.scores"))

    # Donor groups with full-depth samples of both cell types of a pair
    groups = []
    for pair in pairs:
        samples = sources.table("downsampled_allen.full_depth_samples", {"pair": pair})
        groups.append(int(samples.groupby("mouse").cell_type.nunique().eq(2).sum()))
    for part, value, which in (("Min", min(groups), "fewest"), ("Max", max(groups), "most")):
        found.append(Number(f"ThinPairGroups{part}", value, count(value), "donor groups",
                            f"Full-depth pseudobulk of the downsampled AB metacells: the {which} donor groups with "
                            "samples of both cell types, over the cell-type pairs",
                            ("downsampled_allen.full_depth_samples", "downsampled_allen.scores")))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# DE genes and DS junctions scored against full depth
# ----------------------------------------------------------------------------------------------------------------------

def pooled_recall(rows) -> float:
    """The recall pooled over pairs: full-depth findings recovered over all full-depth findings."""
    return float((rows.recall * rows.n_truth).sum() / rows.n_truth.sum())


def de_numbers(sources) -> list:
    """DE genes on the downsampled data against full-depth DESeq2: SpliceVI's settings, DESeq2's pooled recall, and
    the scale of the fold changes."""
    scores = sources.table("downsampled_allen.scores")
    de = scores[(scores.kind == "DE") & (scores.threshold == FDR_TEXT)]
    where = f"DE genes at {FDR_TEXT} on the downsampled AB data, {SCORED} (full-depth DESeq2)"
    found = []

    # SpliceVI's precision and recall with each expression setting, the median over pairs
    for part, method, what in DE_SETTINGS:
        rows = de[de.method == method]
        for metric in ("precision", "recall"):
            value = float(rows[metric].median())
            found.append(Number(f"SettingsDE{metric.capitalize()}{part}", value, decimal(value), metric,
                                f"{where}: the median over pairs of the {metric} of SpliceVI with {what}",
                                "downsampled_allen.scores"))

    # DESeq2 on the downsampled pseudobulk, pooled over pairs
    value = pooled_recall(de[de.method == "DESeq2 thinned"])
    found.append(Number("ThinDESeqRecallPooled", value, percent(value), "recall",
                        f"{where}: the share of all full-depth DE genes that DESeq2 on the downsampled pseudobulk "
                        "finds, pooled over pairs", "downsampled_allen.scores"))

    # The slope of each method's log2 fold changes on the full-depth ones, the median over pairs
    slopes = sources.table("downsampled_allen.de_fold_changes")
    for part, method, what in SLOPE_METHODS:
        value = float(slopes[slopes.method == method].slope.median())
        found.append(Number(f"SettingsDESlope{part}", value, decimal(value), "slope",
                            f"{DOWNSAMPLED}: the median over pairs of the slope of the log2 fold changes of {what} on "
                            "the full-depth pooled log2 fold changes (1 = the full-depth scale)",
                            "downsampled_allen.de_fold_changes"))
    return found


def leafcutter_numbers(sources) -> list:
    """LeafCutter on the downsampled pseudobulk against full-depth LeafCutter."""
    scores = sources.table("downsampled_allen.scores")
    rows = scores[(scores.kind == "DS")
                  & (scores.threshold == FDR_TEXT)
                  & (scores.method == "LeafCutter thinned")]
    found_by_pair = sources.table("downsampled_allen.ds_real_by_pair")
    found_by_pair = found_by_pair[found_by_pair.run == "LeafCutter thinned"]
    real, tested = int(found_by_pair.real.sum()), int(found_by_pair.tested.sum())
    where = f"LeafCutter on the downsampled AB pseudobulk at {FDR_TEXT}"

    # Recall: the full-depth LeafCutter junctions and the share recovered
    truth, recall = int(rows.n_truth.sum()), pooled_recall(rows)
    found = [Number("ThinLeafCutterTruth", truth, count(truth), "junctions",
                    "Full-depth LeafCutter on the pseudobulk of the downsampled AB metacells: the significant "
                    f"junctions ({FDR_TEXT}, |dPSI| at least 0.1), summed over pairs", "downsampled_allen.scores"),
             Number("ThinLeafCutterRecallPooled", recall, percent(recall, 1), "recall",
                    f"{where}: the share of the full-depth LeafCutter junctions it finds, pooled over pairs",
                    "downsampled_allen.scores")]

    # Precision: its junctions in introns full-depth LeafCutter tested, and those full-depth LeafCutter finds
    found += [
        Number("ThinLeafCutterTestedCalls", tested, count(tested), "junctions",
               f"{where}: its significant junctions in introns full-depth LeafCutter tested, summed over pairs",
               "downsampled_allen.ds_real_by_pair"),
        Number("ThinLeafCutterReal", real, count(real), "junctions",
               f"{where}: those of its significant junctions that full-depth LeafCutter also finds, summed over pairs",
               "downsampled_allen.ds_real_by_pair"),
        Number("ThinLeafCutterPrecision", real / tested, decimal(real / tested), "precision",
               f"{where}: its precision against full-depth LeafCutter, pooled over pairs",
               "downsampled_allen.ds_real_by_pair"),
    ]
    return found


def supported_bins(by_support, run: str):
    """The read-support bins of at least 3 metacells of one scored run that has DS junctions in them."""
    rows = by_support[by_support.run == run]
    return rows[rows.bin.isin(SUPPORTED_BINS)]


def read_support_numbers(sources) -> list:
    """SpliceVI's DS junctions on the downsampled data by read support (metacells with reads on the junction's ATSE in
    the less-observed cell type), scored against full-depth LeafCutter."""
    by_support = sources.table("downsampled_allen.ds_by_read_support", dtype={"bin": str})
    sample = by_support[by_support.run == "baseline_sample"].set_index("bin")
    mean = by_support[by_support.run == "baseline_mean"].set_index("bin")
    where = f"SpliceVI's DS junctions at {FDR_TEXT} on the downsampled AB data"
    source = "downsampled_allen.ds_by_read_support"

    # All DS junctions with each PSI setting
    found = [Number("SettingsDSCallsPostSample", int(sample.calls.sum()), count(sample.calls.sum()), "DS junctions",
                    f"{where} (DM posterior sample): their number, summed over pairs", source),
             Number("SettingsDSCallsPostMean", int(mean.calls.sum()), count(mean.calls.sum()), "DS junctions",
                    f"{where} (DM posterior mean): their number, summed over pairs", source)]

    # Bins of read support: the share without reads, and the precision against full-depth LeafCutter
    found += [
        Number("ThinDSShareNoReads", float(sample.loc["0", "share"]), percent(sample.loc["0", "share"]), "share",
               f"{where} (DM posterior sample): the share with no metacell with reads", source),
        Number("ThinDSPrecisionNoReads", float(sample.loc["0", "precision"]), decimal(sample.loc["0", "precision"]),
               "precision", f"{where} (DM posterior sample) with no metacell with reads: their precision against "
               "full-depth LeafCutter, among those in introns it tested", source),
        Number("ThinDSPrecisionTenToFortyNine", float(sample.loc["10-49", "precision"]),
               decimal(sample.loc["10-49", "precision"]), "precision",
               f"{where} (DM posterior sample) with read support of 10 to 49 metacells: their precision against "
               "full-depth LeafCutter", source),
        Number("SettingsDSPrecisionTenToFortyNinePostMean", float(mean.loc["10-49", "precision"]),
               decimal(mean.loc["10-49", "precision"]), "precision",
               f"{where} (DM posterior mean) with read support of 10 to 49 metacells: their precision against "
               "full-depth LeafCutter", source),
    ]

    # Read support of 3 to 9, from the per-pair table: real over tested, pooled over pairs
    by_pair = sources.table("downsampled_allen.ds_by_read_support_by_pair", dtype={"bin": str})
    rows = by_pair[(by_pair.run == "baseline_sample") & (by_pair.bin == "3-9")]
    value = float((rows.precision * rows.tested).sum() / rows.tested.sum())
    found.append(Number("ThinDSPrecisionThreeToNine", value, decimal(value), "precision",
                        f"{where} (DM posterior sample) with read support of 3 to 9 metacells: their precision "
                        "against full-depth LeafCutter, pooled over pairs",
                        "downsampled_allen.ds_by_read_support_by_pair"))
    return found


def psi_prior_numbers(sources) -> list:
    """SpliceVI's read-supported DS junctions on the downsampled data without and with the PSI prior (strength
    KAPPA)."""
    by_support = sources.table("downsampled_allen.ds_by_read_support", dtype={"bin": str})
    equal = sources.table("downsampled_allen.ds_equal_precision").set_index("run")
    found = []
    for part, run, what in (("KappaZero", "baseline_sample", "without the PSI prior"),
                            ("KappaPointOne", PRIOR_SAMPLE_RUN, f"with the PSI prior kappa {KAPPA:g}")):
        rows = supported_bins(by_support, run)
        significant = int(rows.calls.sum())
        precision = float((rows.calls * rows.precision).sum() / significant)
        real = int(equal.loc[f"{run}_obs3", f"real_at_prec_{AT_PRECISION}"])
        where = (f"SpliceVI {what} on the downsampled AB data (DM posterior sample), DS junctions with read support "
                 "of at least 3 metacells")
        found += [
            Number(f"PriorInEightyCallsSupport{part}", significant, count(significant), "DS junctions",
                   f"{where}: those significant at {FDR_TEXT}, summed over pairs",
                   "downsampled_allen.ds_by_read_support"),
            Number(f"PriorInEightyPrecisionSupport{part}", precision, decimal(precision), "precision",
                   f"{where}: the precision of those significant at {FDR_TEXT} against full-depth LeafCutter, the mean "
                   "over read-support bins weighted by their DS junctions", "downsampled_allen.ds_by_read_support"),
            Number(f"PriorInEightyRealSevenSupport{part}", real, count(real), "junctions",
                   f"{where}: the full-depth LeafCutter junctions found at precision {AT_PRECISION}, ranked by "
                   "proba_ds without an FDR cutoff", "downsampled_allen.ds_equal_precision"),
        ]
    return found


def equal_precision_numbers(sources) -> list:
    """Real DS junctions found at precision PRECISION by SpliceVI's ranking, with a read-support minimum."""
    equal = sources.table("downsampled_allen.ds_equal_precision").set_index("run")
    where = "SpliceVI on the downsampled AB data, junctions ranked by proba_ds without an FDR cutoff"
    found = []
    for macro, run, what in (("ThinRealAtSevenSupportThree", "baseline_sample_obs3",
                              "DM posterior sample, read support of at least 3 metacells"),
                             ("SettingsDSRealAtSevenPostMeanTen", "baseline_mean_obs10",
                              "DM posterior mean, read support of at least 10 metacells")):
        value = int(equal.loc[run, f"real_at_prec_{AT_PRECISION}"])
        found.append(Number(macro, value, count(value), "junctions",
                            f"{where} ({what}): the full-depth LeafCutter junctions found at precision "
                            f"{AT_PRECISION}",
                            "downsampled_allen.ds_equal_precision"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The pseudobulk count test, and the example of Figure 3
# ----------------------------------------------------------------------------------------------------------------------

def count_test_numbers(sources) -> list:
    """The pseudobulk count test on the downsampled data against full-depth LeafCutter, overall and within strata of
    SpliceVI's read support, with SpliceVI beside it."""
    # The real DS junctions the count test finds, all strata together
    summary = sources.table("downsampled_allen.count_test_summary")
    curve = one_row(summary, curve="Pseudobulk test, downsampled (|dPSI| >= 0.1)")
    real = int(curve[f"real_at_prec_{AT_PRECISION.replace('.', '_')}"])
    found = [Number("ThinCountTestRealAtSeven", real, count(real), "junctions",
                    "Quasi-binomial pseudobulk count test on the downsampled AB data (donor groups as samples, F "
                    "test), introns full-depth LeafCutter tested with a downsampled |dPSI| of at least 0.1, ranked by "
                    f"p: the full-depth LeafCutter junctions found at precision {AT_PRECISION}, summed over pairs",
                    "downsampled_allen.count_test_summary")]

    # Within a stratum of read support, each method ranked by its own score
    strata = sources.table("downsampled_allen.count_test_strata", dtype={"bin": str})
    for part, bin_label, support in (("HighSupport", "50+", "at least 50"), ("LowSupport", "3-9", "3 to 9")):
        for method, prefix, ranking in (("Test", "ThinCountTest", "the count test's p"),
                                        ("SpliceVI", "ThinSpliceVI", "SpliceVI's proba_ds")):
            value = int(one_row(strata, stratum="sup_bin", bin=bin_label, method=method)[f"real_at_{AT_PRECISION}"])
            found.append(Number(f"{prefix}RealSeven{part}", value, count(value), "junctions",
                                f"Downsampled AB data, junctions with SpliceVI read support of {support} metacells, "
                                f"ranked by {ranking}: the full-depth LeafCutter junctions found at precision "
                                f"{AT_PRECISION}",
                                "downsampled_allen.count_test_strata"))
    return found


def example_numbers(sources) -> list:
    """The example of Figure 3 (Cacna1d): the PSI of its junction at full depth and decoded by SpliceVI, and the
    inhibitory-neuron metacells with downsampled reads on its ATSE."""
    junction = EXAMPLE["junction"]
    per_metacell = sources.table("downsampled_allen.example_metacells")
    per_metacell = per_metacell[per_metacell.junction_id == junction]
    statistics = sources.table("downsampled_allen.example_statistics", header=None, index_col=0).iloc[:, 0]
    where = f"Example of Figure 3, junction {junction} of Cacna1d (upstream exon to exon 31b)"

    found = []
    for part, cell_type, name in EXAMPLE_TYPES:
        # The pooled full-depth PSI of the cell type's metacells, and SpliceVI's estimate
        cells = per_metacell[per_metacell.cell_type == cell_type]
        full = float(cells.K_full.sum() / cells.N_full.sum())
        decoded = float(statistics[f"est_prob_{part.lower()}"])

        # Both PSI values
        found += [
            Number(f"CacnaFullPsi{part}", full, decimal(full), "PSI",
                   f"{where}: its full-depth PSI in the {name}-neuron metacells, junction reads over ATSE reads pooled "
                   f"over the metacells ({int(cells.K_full.sum()):,} / {int(cells.N_full.sum()):,})",
                   "downsampled_allen.example_metacells"),
            Number(f"CacnaSpliceVIPsi{part}", decoded, decimal(decoded), "PSI",
                   f"{where}: SpliceVI's estimated PSI in {name} neurons on the downsampled AB data (DM posterior "
                   "sample)", "downsampled_allen.example_statistics"),
        ]

        # The inhibitory-neuron metacells with downsampled reads
        if part == "Inh":
            with_reads = int((cells.N_thin > 0).sum())
            found.append(Number("CacnaThinMetacellsInh", with_reads, count(with_reads), "metacells",
                                f"{where}: the {name}-neuron metacells with at least one downsampled read on its ATSE "
                                f"(of {len(cells):,})", "downsampled_allen.example_metacells"))
    return found


def numbers(sources) -> list:
    """The downsampled AB numbers."""
    return (metacell_numbers(sources)
            + donor_group_numbers(sources)
            + groups_per_cell_type_numbers(sources)
            + keep_rate_numbers(sources)
            + depth_match_numbers(sources)
            + training_numbers(sources)
            + pair_numbers(sources)
            + de_numbers(sources)
            + leafcutter_numbers(sources)
            + read_support_numbers(sources)
            + psi_prior_numbers(sources)
            + equal_precision_numbers(sources)
            + count_test_numbers(sources)
            + example_numbers(sources))

"""Ledger numbers of the PSI prior evaluation (evaluate/psi_prior/): the null test between random halves of one cell
type, where every DS junction is a false one, and whether the prior (strength kappa) reduces real differences between
cell types (between-type r), for SpliceVI models trained with and without the prior on TMS and AB at full depth."""
from common.config import setting
from ledger.ledger_rows import Number, count, decimal, one_row, signed

SETTINGS = setting("evaluation.psi_prior")
NO_PRIOR = SETTINGS["between_type_differences"]["kappas"][0]    # the reference of the paired differences
TOP_SHARE = 1 - SETTINGS["between_type_differences"]["high_variance_quantile"]   # the primary subset's share
SUBSET = "high_between_type_variance"                            # its label in the summary tables

ATLASES = {"TMS": "TMS", "AB": "Allen"}                          # setting -> the macros' atlas name
KAPPAS = {"Zero": 0.0, "PointOne": 0.1}                          # macro part -> PSI prior strength kappa

# The paired differences are against no prior
assert NO_PRIOR == KAPPAS["Zero"], NO_PRIOR


def null_numbers(sources) -> list:
    """The null test: the runs with any DS junction over every setting, kappa, delta and nominal FDR, and the upper
    Clopper-Pearson limit of that share."""
    summary = sources.table("psi_prior.null_summary")
    runs = summary.runs.unique()

    assert len(runs) == 1, runs

    with_any = int(summary.runs_with_call.sum())
    upper = float(summary.ci_hi.max())
    cells = (f"{len(summary)} combinations ({summary.setting.nunique()} settings, {summary.kappa.nunique()} values of "
             f"kappa, {summary.delta.nunique()} of delta and {summary.nominal_fdr.nunique()} nominal FDRs), "
             f"{int(runs[0])} runs each")

    return [
        Number("PriorNullRunsWithCall", with_any, count(with_any), "runs",
               f"Null test between random halves of one cell type: the runs with at least one DS junction, summed over "
               f"{cells}", "psi_prior.null_summary"),
        Number("PriorNullCPHi", upper, decimal(upper, 2), "rate",
               f"Null test between random halves of one cell type: the largest upper Clopper-Pearson 95% limit of the "
               f"share of runs with at least one DS junction, over {cells}", "psi_prior.null_summary"),
    ]


def between_type_r(table, kappa: float):
    """The row of the summary table for the between-type r on the primary junction subset at one kappa."""
    return one_row(table, subset=SUBSET, metric="between_type_r", kappa=kappa)


def between_type_numbers(sources) -> list:
    """Between-type r of the cell-type PSI SpliceVI predicts in cells without reads, at kappa 0 and 0.1, and the paired
    difference."""
    found = []
    for setting_name, name in ATLASES.items():
        table = sources.table("psi_prior.between_type_summary", {"ds": setting_name})
        where = ("Between-type r of the mean PSI SpliceVI predicts over a cell type's cells without reads on the ATSE "
                 "against the read-weighted PSI of the type's other cells, both centered per junction over types, "
                 f"{setting_name} TEST cells at full depth, junctions in the top {TOP_SHARE:.0%} of between-type "
                 "variance, one model per kappa")

        # The value at each kappa
        for part, kappa in KAPPAS.items():
            row = between_type_r(table, kappa)
            found.append(Number(f"BetweenTypeR{name}Kappa{part}", float(row.value), decimal(row.value, 2), "r",
                                f"{where}, at kappa {kappa:g}", "psi_prior.between_type_summary"))

        # The paired difference against no prior (the same animal resamples)
        row = between_type_r(table, KAPPAS["PointOne"])
        found.append(Number(f"BetweenTypeRDiff{name}KappaPointOne", float(row.diff_vs_k0), signed(row.diff_vs_k0, 2),
                            "r difference",
                            f"{where}: kappa {KAPPAS['PointOne']:g} minus kappa {NO_PRIOR:g}",
                            "psi_prior.between_type_summary"))
    return found


def numbers(sources) -> list:
    """The PSI prior numbers."""
    return null_numbers(sources) + between_type_numbers(sources)

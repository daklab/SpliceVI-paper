"""Ledger numbers of the within-type prediction evaluation (evaluate/within_type/): how well each predictor follows
junction usage within a cell type, as r at the cell-type level on the TEST cells, partial on the cells' quality
covariates, for TMS and AB."""
from common.config import setting
from ledger.ledger_rows import Number, decimal, signed

ATLASES = {"TMS": "TMS", "AB": "Allen"}   # file prefix -> the macros' atlas name
REFERENCE = setting("evaluation.within_type.neighbors.reference")   # the fixed neighbor setting scored beside the CV

# Predictors of the scoring table (macro part, pattern their label starts with, what it is). The neighbor count chosen
# by cross-validation differs between the atlases, so it is matched by any number.
PREDICTORS = [
    ("SpliceVI", r"SpliceVI \(i'\): joint",
     "SpliceVI's joint decoder with the scored ATSE hidden from the encoder"),
    ("RidgeScVI", r"ridge on matched scVI latent",
     "a ridge regression on the matched scVI latent space, its penalty chosen by cross-validation over TRAIN mice"),
    ("NeighborsCV", r"expression neighbours \(scVI, k=\d+,kappa=\d+, CV on TRAIN donors\)",
     "expression neighbors in the scVI latent space, the number of neighbors and the shrinkage chosen by "
     "cross-validation over TRAIN mice"),
    ("Neighbors", rf"expression neighbours \(scVI, k={REFERENCE['k']},kappa={REFERENCE['kappa']}, fixed\)",
     f"expression neighbors in the scVI latent space ({REFERENCE['k']} neighbors, shrinkage {REFERENCE['kappa']})"),
]

# The label start of SpliceVI's paired difference to the scVI ridge, both partial on QC
DIFFERENCE_TO_RIDGE = "DIFF SpliceVI (i'): joint, partial on QC minus ridge on matched scVI"


def predictor_r(table, label_pattern: str, partial: bool = True):
    """The r of one predictor at the cell-type level over all entries (not shuffled), as is or partial on QC."""
    rows = table[(table.level == "type")
                 & (table.subset == "all")
                 & table.predictor.str.match(label_pattern)
                 & ~table.predictor.str.endswith("[shuffled]")
                 & (table.predictor.str.endswith(", partial on QC") == partial)]

    assert len(rows) == 1, (label_pattern, partial, rows.predictor.tolist())

    return float(rows.r.iloc[0])


def gain_over_ridge(table):
    """SpliceVI's r minus the scVI ridge's r, both partial on QC (the paired difference of the scoring table)."""
    rows = table[(table.level == "type")
                 & table.predictor.str.startswith(DIFFERENCE_TO_RIDGE)]

    assert len(rows) == 1, rows.predictor.tolist()

    return float(rows.r.iloc[0])


def numbers(sources) -> list:
    """The within-type numbers of both atlases."""
    found = []
    for prefix, name in ATLASES.items():
        scores = sources.table("within_type.scores", {"ds": prefix})
        quality = sources.table("within_type.quality_only", {"ds": prefix})
        where = f"{prefix} TEST cells, r at the cell-type level"

        # Each predictor, partial on QC
        for part, label, what in PREDICTORS:
            r = predictor_r(scores, label)
            found.append(Number(f"WithinTypeR{part}{name}", r, decimal(r, 3), "r",
                                f"{where}, partial on the cells' quality covariates: {what}",
                                "within_type.scores"))

        # The quality covariates alone
        r = predictor_r(quality, r"QC-only predictor", partial=False)
        found.append(Number(f"WithinTypeRQCOnly{name}", r, decimal(r, 3), "r",
                            f"{where}: a ridge regression on the four quality covariates alone",
                            "within_type.quality_only"))

        # SpliceVI's gain over the scVI ridge
        gain = gain_over_ridge(scores)
        found.append(Number(f"WithinTypeGainRidge{name}", gain, signed(gain, 3), "r",
                            f"{where}: SpliceVI's r minus the scVI ridge regression's r, both partial on the quality "
                            "covariates (paired mouse bootstrap)",
                            "within_type.scores"))
    return found

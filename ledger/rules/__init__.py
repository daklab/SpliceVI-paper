"""The rule modules of the ledger, one per evaluation area. Each has a function numbers(sources) that returns the
area's Number records (ledger/ledger_rows.py)."""

AREAS = [
    "data",
    "splicing_coverage",
    "latents",
    "known_switches",
    "held_out_populations",
    "within_type",
    "psi_prior",
    "downsampled_allen",
    "significant_counts",
    "easysci",
    "fdr_calibration",
]

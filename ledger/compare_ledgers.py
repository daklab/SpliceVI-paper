"""Compares a run's ledger with the expected ledger (ledger/results_ledger.tsv in the repository), number by number.

A number matches when its printed text (display) is the same and its value is the same: equal as text, equal as
numbers within a relative difference of 1e-9, or equal when the run's value is rounded to the precision the expected
value is written with. The rounding applies only when the expected value has at least one decimal place (or, in
scientific notation, to its significant digits), so an expected value recorded rounded still matches (for example
0.0777 for 0.077689, or 4.818e-06 for 4.8175e-06). An expected value written as a whole number must be met exactly.
Numbers missing from either ledger are listed too.

Usage:
    export PYTHONPATH=$PWD
    python ledger/compare_ledgers.py --run_ledger <run>/ledger/results_ledger.tsv [--expected <ledger.tsv>]
        [--only_built] [--out <differences.tsv>]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import pandas as pd

from common.config import REPOSITORY_ROOT
from common.messages import log

TAG = "COMPARE LEDGERS"
PAPER_LEDGER = os.path.join(REPOSITORY_ROOT, "ledger", "results_ledger.tsv")


def read_ledger(path: str) -> pd.DataFrame:
    """A ledger's macro, value and display columns, indexed by macro, every entry as text."""
    ledger = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return ledger.set_index("macro")[["value", "display"]]


def decimal_places(text: str) -> int | None:
    """The number of decimal places a value is written with (None for scientific notation)."""
    if "e" in text.lower():
        return None
    return len(text.split(".")[1]) if "." in text else 0


def significant_digits(text: str) -> int:
    """The number of significant digits of a value written in scientific notation, e.g. 4 for "4.818e-06"."""
    mantissa = text.lower().split("e")[0].lstrip("+-")
    return len(mantissa.replace(".", "").lstrip("0")) or 1


def rounded_to_significant(value: float, digits: int) -> float:
    """A value rounded to a number of significant digits."""
    return float(f"{value:.{digits - 1}e}")


def same_value(run_value: str, expected: str) -> bool:
    """Whether a run's value is the expected one: equal as text, as numbers, or rounded to the precision of the expected
    value when that is written with decimal places or in scientific notation."""
    if run_value == expected:
        return True
    try:
        mine, theirs = float(run_value), float(expected)
    except ValueError:
        return False
    if math.isclose(mine, theirs, rel_tol=1e-9, abs_tol=1e-12):
        return True

    # An expected value in scientific notation: the run's value rounded to its significant digits
    if decimal_places(expected) is None:
        digits = significant_digits(expected)
        return math.isclose(rounded_to_significant(mine, digits), rounded_to_significant(theirs, digits),
                            rel_tol=1e-12)

    # An expected value with decimal places: the run's value rounded to them (a whole number must match exactly)
    places = decimal_places(expected)
    if places == 0:
        return False
    return math.isclose(round(mine, places), round(theirs, places), rel_tol=1e-12, abs_tol=1e-12)


def differences(run: pd.DataFrame, expected: pd.DataFrame, only_built: bool) -> pd.DataFrame:
    """One row per number that does not match: what differs, and both entries."""
    macros = run.index if only_built else expected.index.union(run.index)
    rows = []
    for macro in macros:
        in_run, in_expected = macro in run.index, macro in expected.index

        # Numbers in one ledger only
        if not (in_run and in_expected):
            rows.append(dict(macro=macro, difference="only in the run" if in_run else "missing from the run"))
            continue

        # Numbers in both: the printed text and the value
        mine, theirs = run.loc[macro], expected.loc[macro]
        problems = []
        if mine.display != theirs.display:
            problems.append("display")
        if not same_value(mine.value, theirs.value):
            problems.append("value")
        if problems:
            rows.append(dict(macro=macro,
                             difference=" and ".join(problems),
                             run_value=mine.value,
                             expected_value=theirs.value,
                             run_display=mine.display,
                             expected_display=theirs.display))
    return pd.DataFrame(rows, columns=["macro", "difference", "run_value", "expected_value", "run_display",
                                       "expected_display"])


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run_ledger", required=True, help="the run's results_ledger.tsv (from build_ledger.py)")
    parser.add_argument("--expected", default=PAPER_LEDGER, help="default: the ledger in the repository")
    parser.add_argument("--only_built", action="store_true",
                        help="compare only the numbers in the run's ledger (for a run of some rule modules)")
    parser.add_argument("--out", help="also write the differences to this file")
    return parser.parse_args()


def main():
    """Prints the comparison and exits with status 1 when any number differs."""
    arguments = parse_arguments()
    run, expected = read_ledger(arguments.run_ledger), read_ledger(arguments.expected)
    found = differences(run, expected, arguments.only_built)
    if arguments.out:
        found.to_csv(arguments.out, sep="\t", index=False)

    # The report
    compared = len(run.index) if arguments.only_built else len(expected.index.union(run.index))
    if len(found):
        print(found.to_string(index=False))
    log(TAG, f"{compared} numbers compared, {compared - len(found)} identical, {len(found)} different")
    sys.exit(1 if len(found) else 0)


if __name__ == "__main__":
    main()

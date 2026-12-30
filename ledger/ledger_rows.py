"""Shared helper functions for the ledger: the Number record of one ledger row, the formats numbers are printed in
the paper, the FDR level the text quotes, the selection of one row of a table, the row count of an .h5ad or .h5mu
file, Sources, which finds and reads a run's tables by their names in config/ledger_inputs.yaml, and the readers of
the summary tables of the large input files (ledger/summarize_inputs.py).

Each rule module in ledger/rules/ has a function numbers(sources) that returns its Number records. build_ledger.py
collects them into the ledger and numbers.tex.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import h5py
import pandas as pd

from common.config import setting

NUMBER_WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
                9: "nine", 10: "ten"}


# ----------------------------------------------------------------------------------------------------------------------
# One ledger row
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class Number:
    """One number of the paper.

    macro        the LaTeX command the text uses (letters only), e.g. "ThinMetacellsExc" for \\ThinMetacellsExc
    value        the number at full precision (a count, a share, a correlation, ...)
    display      the text printed in the paper, e.g. "7,899", "0.63", "54\\%"
    unit         what the number counts or measures, e.g. "metacells", "share", "AUROC"
    description  how the number is computed, in one or two plain sentences
    sources      the names (keys of config/ledger_inputs.yaml) of the tables it is computed from
    """
    macro: str
    value: float | int | str
    display: str
    unit: str
    description: str
    sources: tuple

    def __post_init__(self):
        """Checks the macro name and stores a single source name as a one-element tuple."""
        if not self.macro.isalpha() or not self.macro.isascii():
            raise ValueError(f"a macro name has letters only: {self.macro!r}")
        if isinstance(self.sources, str):
            self.sources = (self.sources,)


# ----------------------------------------------------------------------------------------------------------------------
# Formats of printed numbers
# ----------------------------------------------------------------------------------------------------------------------

def count(value) -> str:
    """A whole number with thousands separators: 45026 -> "45,026"."""
    rounded = round(float(value))
    if not math.isclose(rounded, float(value), abs_tol=1e-9):
        raise ValueError(f"not a whole number: {value}")
    return f"{int(rounded):,}"


def rounded_count(value) -> str:
    """A number rounded to a whole number, with thousands separators: 2657.5 -> "2,658" (Python rounding)."""
    return f"{float(value):,.0f}"


def decimal(value, places: int = 2) -> str:
    """A number with a fixed number of decimal places: 0.6273 -> "0.63"."""
    return f"{float(value):.{places}f}"


def signed(value, places: int = 2) -> str:
    """A number with its sign always shown: 0.015 -> "+0.015"."""
    return f"{float(value):+.{places}f}"


def percent(share, places: int = 0, sign: bool = True) -> str:
    """A share as a percentage for LaTeX: 0.543 -> "54\\%". With sign=False the percent sign is left out, for text
    that adds it: 0.1667 -> "17"."""
    number = f"{100 * float(share):.{places}f}"
    return f"{number}\\%" if sign else number


def percent_rounded_up(share) -> str:
    """A share as a whole percentage rounded up, for an upper bound ("within 6%"): 0.0526 -> "6\\%"."""
    return f"{math.ceil(round(100 * float(share), 9))}\\%"


def nearest_hundred(value) -> str:
    """A number rounded to the nearest hundred, for an approximate count ("about 100"): 105.1 -> "100"."""
    return f"{round(float(value), -2):,.0f}"


def word(value) -> str:
    """A small whole number as a word for running text: 9 -> "nine"."""
    rounded = round(float(value))
    if not math.isclose(rounded, float(value), abs_tol=1e-9):
        raise ValueError(f"not a whole number: {value}")
    return NUMBER_WORDS[int(rounded)]


def with_interval(value, low, high, places: int = 2) -> str:
    """A number with its interval: "0.13 (0.11–0.14)"."""
    return f"{float(value):.{places}f} ({float(low):.{places}f}–{float(high):.{places}f})"


def scientific(value, places: int = 1) -> str:
    """A small number in LaTeX scientific notation: 4.8e-06 -> "\\ensuremath{4.8 \\times 10^{-6}}"."""
    mantissa, exponent = f"{float(value):.{places}e}".split("e")
    return f"\\ensuremath{{{mantissa} \\times 10^{{{int(exponent)}}}}}"


def p_value(value) -> str:
    """A p-value as printed: three decimal places from 0.001 up, LaTeX scientific notation below."""
    return decimal(value, 3) if value >= 0.001 else scientific(value, 1)


# ----------------------------------------------------------------------------------------------------------------------
# The FDR level the text quotes
# ----------------------------------------------------------------------------------------------------------------------

def fdr() -> float:
    """The expected FDR level of DS junctions and DE genes (differential_testing.fdr)."""
    return setting("differential_testing.fdr")


def fdr_label(level: float | None = None) -> str:
    """How the evaluation tables label an FDR level (default: the FDR of the settings): "FDR 0.05"."""
    return f"FDR {fdr() if level is None else level:g}"


# ----------------------------------------------------------------------------------------------------------------------
# Rows of a table and of an .h5ad or .h5mu file
# ----------------------------------------------------------------------------------------------------------------------

def one_row(table: pd.DataFrame, **columns) -> pd.Series:
    """The single row of a table where every given column has the given value (stops if there is not exactly one)."""
    selected = table
    for column, value in columns.items():
        selected = selected[selected[column] == value]

    assert len(selected) == 1, (columns, len(selected))

    return selected.iloc[0]


def n_rows(path: str, group: str = "obs") -> int:
    """The number of rows of a table (obs or var) of an .h5ad or .h5mu file, read from its index only."""
    with h5py.File(path, "r") as handle:
        table = handle[group]
        return int(table[table.attrs["_index"]].shape[0])


# ----------------------------------------------------------------------------------------------------------------------
# The tables a rule reads
# ----------------------------------------------------------------------------------------------------------------------

class Sources:
    """The tables of one run, found by their names in config/ledger_inputs.yaml.

    A name is a dotted key below "sources", e.g. "downsampled_allen.scores". A relative path is inside the run folder,
    an absolute path (from an overlay that points at the files of the original runs) is used as it is. A path may
    hold placeholders such as {ds}, filled in from the keyword arguments of path() and table(), and may be a file of
    config/paths.yaml, written as {paths[data][easysci_metacell_membership]}.

    Where files of the same source do not share one path pattern (an overlay pointing at files that were written to
    different folders), the entry may instead name a placeholder and give one path per value of it:
        scores: {placeholder: seed, paths: {1: /a/loco_{key}.tsv, 2: /b/rep2/loco_{key}.tsv}}
    """

    def __init__(self, ledger_inputs: dict, run_folder: str | None, paths: dict | None = None):
        """The sources of config/ledger_inputs.yaml, the run folder relative paths are in, and config/paths.yaml."""
        self.entries = ledger_inputs.get("sources", {})
        self.run_folder = run_folder
        self.paths = paths or {}

    def path(self, name: str, **placeholders) -> str:
        """The file of a named source."""
        entry = self.entries
        for part in name.split("."):
            if not isinstance(entry, dict) or part not in entry:
                raise KeyError(f"no source {name!r} in config/ledger_inputs.yaml")
            entry = entry[part]

        # One path per value of a placeholder, or one path pattern
        if isinstance(entry, dict) and "placeholder" in entry:
            entry = entry["paths"][placeholders[entry["placeholder"]]]
        path = entry.format(paths=self.paths, **placeholders)

        if os.path.isabs(path):
            return path
        if self.run_folder is None:
            raise ValueError(f"source {name!r} is relative to a run folder, but no run was given")
        return os.path.join(self.run_folder, path)

    def table(self, name: str, placeholders: dict | None = None, **read_options) -> pd.DataFrame:
        """A named tab-separated table (gzip-compressed or not). read_options are passed to pandas.read_csv."""
        return pd.read_csv(self.path(name, **(placeholders or {})), sep=read_options.pop("sep", "\t"), **read_options)


# ----------------------------------------------------------------------------------------------------------------------
# The summary tables of the large input files (ledger/summarize_inputs.py, config/ledger_inputs.yaml group summaries)
# ----------------------------------------------------------------------------------------------------------------------

def summary_rows(sources: Sources, source: str, element: str = "obs", split: str = "") -> int:
    """The number of rows of a large file (source: its name in config/ledger_inputs.yaml, whose group is the part of
    summaries.row_counts that holds it); element is obs, var, or rows for a table."""
    counts = sources.table("summaries.row_counts", {"part": source.split(".")[0]}, dtype={"split": str},
                           keep_default_na=False)
    return int(one_row(counts, source=source, split=split, element=element)["rows"])


def model_records(sources: Sources, part: str) -> dict:
    """The values taken from the saved models for one ledger area (summaries.model_records of that part): pool
    divisors and the transfer model's fine-tuning record (data), the downsampled model's epochs (downsampled_allen),
    the fine-tuning records of both transfer models (easysci)."""
    with open(sources.path("summaries.model_records", part=part)) as handle:
        return json.load(handle)

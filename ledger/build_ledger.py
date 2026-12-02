"""Builds the ledger of a run: every number the paper cites, computed from the run's output tables by the rule modules
of ledger/rules/, and numbers.tex, the LaTeX commands the paper's text uses.

Outputs, in --out_dir (default <run>/ledger):
    results_ledger.tsv   one row per number: macro, value, display, unit, description, sources, area
    numbers.tex          one \\newcommand per number, holding the text printed in the paper

The tables each rule reads are named in config/ledger_inputs.yaml, relative to the run folder. An overlay
(--config_overlay) can point them at other files, for example the files the paper was made from.

Usage:
    export PYTHONPATH=$PWD
    python ledger/build_ledger.py --run_id <run> [--areas easysci latents ...]
    python ledger/build_ledger.py --config_overlay <overlay.yaml> --out_dir <folder>
"""
import argparse
import importlib
import os

import pandas as pd

from common.config import OVERLAY_VARIABLE, load_config
from common.messages import log
from common.run_records import write_run_record
from ledger.ledger_rows import Number, Sources
from ledger.rules import AREAS

TAG = "LEDGER"
COLUMNS = ["macro", "value", "display", "unit", "description", "sources", "area"]


def collect_numbers(sources: Sources, areas: list) -> list:
    """The Number records of the given areas, in the order of AREAS and, within an area, of its rule module."""
    numbers = []
    for area in areas:
        module = importlib.import_module(f"ledger.rules.{area}")
        area_numbers = module.numbers(sources)

        assert all(isinstance(number, Number) for number in area_numbers), area

        numbers += [(area, number) for number in area_numbers]
        log(TAG, f"{area}: {len(area_numbers)} numbers")
    return numbers


def check_unique(numbers: list) -> None:
    """Stops if a macro name is used twice."""
    names = pd.Series([number.macro for _, number in numbers])
    repeated = sorted(names[names.duplicated()].unique())
    if repeated:
        raise SystemExit(f"[{TAG}] macro names used more than once: {', '.join(repeated)}")


def value_text(value) -> str:
    """A value as it is written in the ledger: whole numbers without a decimal point, other numbers at full
    precision."""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    return repr(float(value)) if isinstance(value, float) else str(value)


def ledger_table(numbers: list) -> pd.DataFrame:
    """The ledger as a table."""
    rows = [dict(macro=number.macro,
                 value=value_text(number.value),
                 display=number.display,
                 unit=number.unit,
                 description=number.description,
                 sources=", ".join(number.sources),
                 area=area)
            for area, number in numbers]
    return pd.DataFrame(rows, columns=COLUMNS)


def numbers_tex(ledger: pd.DataFrame) -> str:
    """numbers.tex: one \\newcommand per number. En dashes are written as "--" for the journal's LaTeX font."""
    lines = ["% numbers.tex: written by ledger/build_ledger.py from the results ledger. Do not edit by hand."]
    for row in ledger.itertuples():
        display = row.display.replace("–", "--")
        lines.append(f"\\newcommand{{\\{row.macro}}}{{{display}}}  % {row.description}")
    return "\n".join(lines) + "\n"


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run_id", help="the run whose outputs the ledger reads")
    parser.add_argument("--config_overlay", help="a YAML file merged over the configuration")
    parser.add_argument("--out_dir", help="where the ledger is written (default <run>/ledger)")
    parser.add_argument("--areas", nargs="*", default=AREAS, choices=AREAS, help="only these rule modules")
    arguments = parser.parse_args()
    if not (arguments.out_dir or arguments.run_id):
        parser.error("give --run_id or --out_dir")
    return arguments


def main():
    """Computes every number and writes the ledger and numbers.tex."""
    arguments = parse_arguments()

    # The overlay also reaches the rules' setting() lookups, which read it from the environment when a rule module is
    # first imported (collect_numbers), so it is set before any setting is read
    if arguments.config_overlay:
        os.environ[OVERLAY_VARIABLE] = os.path.abspath(arguments.config_overlay)
    config = load_config(overlay=arguments.config_overlay)
    run_folder = os.path.join(config["paths"]["output_root"], arguments.run_id) if arguments.run_id else None
    out_dir = arguments.out_dir or os.path.join(run_folder, "ledger")
    os.makedirs(out_dir, exist_ok=True)
    write_run_record(out_dir, vars(arguments), file_name="run_info_build_ledger.json")

    # Every number, computed by the rule modules
    numbers = collect_numbers(Sources(config["ledger_inputs"], run_folder, config["paths"]), arguments.areas)
    check_unique(numbers)

    # The ledger and numbers.tex
    ledger = ledger_table(numbers)
    ledger.to_csv(os.path.join(out_dir, "results_ledger.tsv"), sep="\t", index=False)
    with open(os.path.join(out_dir, "numbers.tex"), "w") as handle:
        handle.write(numbers_tex(ledger))
    log(TAG, f"{len(ledger)} numbers -> {out_dir}")


if __name__ == "__main__":
    main()

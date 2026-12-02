"""Load the pipeline's settings from config/.

load_config() returns one dictionary:
    config["paths"]           config/paths.yaml (this machine's copy of config/paths.template.yaml, not tracked by
                              Git), with config/paths.local.yaml (if present) merged over it
    config["settings"]        config/settings.yaml
    config["figure_inputs"]   config/figure_inputs.yaml
    config["ledger_inputs"]   config/ledger_inputs.yaml
    every top-level key of config/figure_style.yaml ("style", "palette", "methods", "figures", ...), as the figure code
    reads them

An overlay file (a YAML file with the same layout, passed as `overlay` or in the environment variable
SPLICEVI_PAPER_CONFIG_OVERLAY) is merged over everything last. It is used to point a step at files that exist outside
a run, for example to check a step against the outputs the paper was made from.

Scripts take their default values from the settings with setting("<dotted key>") (for example
setting("evaluation.easysci_validation.min_reads")), so config/settings.yaml is the one place each value is set and a
command-line argument can still override it for a single run.

From the shell, one value at a time:
    python -m common.config get paths.output_root
    python -m common.config get settings.differential_testing.fdr
"""
from __future__ import annotations   # the type hints also parse on Python 3.7 (the scQuint environment)

import argparse
import copy
import functools
import json
import os

import yaml

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIRECTORY = os.path.join(REPOSITORY_ROOT, "config")
OVERLAY_VARIABLE = "SPLICEVI_PAPER_CONFIG_OVERLAY"


def _read_yaml(path):
    """The contents of a YAML file, or an empty dictionary for an empty file."""
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def merge(base: dict, update: dict) -> dict:
    """A copy of base with update merged in: nested dictionaries are merged key by key, other values replaced."""
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_directory: str = CONFIG_DIRECTORY, overlay: str | None = None) -> dict:
    """All settings of the pipeline as one dictionary (see the module docstring for its layout)."""
    paths_file = os.path.join(config_directory, "paths.yaml")
    if not os.path.exists(paths_file):
        raise SystemExit(f"{paths_file} is missing: copy config/paths.template.yaml to config/paths.yaml and fill in "
                         "this machine's paths (config/README.md)")
    paths = _read_yaml(paths_file)
    local_paths = os.path.join(config_directory, "paths.local.yaml")
    if os.path.exists(local_paths):
        paths = merge(paths, _read_yaml(local_paths))

    config = _read_yaml(os.path.join(config_directory, "figure_style.yaml"))
    for reserved in ("paths", "settings", "figure_inputs", "ledger_inputs"):
        if reserved in config:
            raise ValueError(f"figure_style.yaml may not have a top-level key named {reserved!r}")
    config["paths"] = paths
    config["settings"] = _read_yaml(os.path.join(config_directory, "settings.yaml"))
    config["figure_inputs"] = _read_yaml(os.path.join(config_directory, "figure_inputs.yaml"))
    config["ledger_inputs"] = _read_yaml(os.path.join(config_directory, "ledger_inputs.yaml"))

    overlay = overlay or os.environ.get(OVERLAY_VARIABLE)
    if overlay:
        config = merge(config, _read_yaml(overlay))
    return config


def get(config: dict, dotted_key: str):
    """The value at a dotted key such as "settings.differential_testing.fdr". A missing key raises a KeyError that
    names the missing part."""
    value = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"{dotted_key!r}: no key {part!r}")
        value = value[part]
    return value


@functools.lru_cache(maxsize=1)
def _cached_config() -> dict:
    """load_config() read once per process, for setting()."""
    return load_config()


def setting(dotted_key: str):
    """One value of config/settings.yaml (with any overlay) by its dotted key below "settings", for example
    setting("downsampling.seed"). Used for the default values of the scripts' arguments."""
    return copy.deepcopy(get(_cached_config(), "settings." + dotted_key))


def add_setting_options(parser, section: dict, options: dict, section_key: str) -> None:
    """Command-line options for settings of one section (options: option name -> key path inside the section), each
    an integer defaulting to its value in the settings. section_key (e.g. "evaluation.known_switches") is named in
    the help text."""
    for option, path in options.items():
        default = section
        for key in path:
            default = default[key]
        parser.add_argument(f"--{option}", type=int, default=default,
                            help=f"default {default} ({section_key}.{'.'.join(path)})")


def settings_with_options(section: dict, options: dict, arguments) -> dict:
    """A copy of one section of the settings with the values given on the command line."""
    updated = copy.deepcopy(section)
    for option, path in options.items():
        target = updated
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = getattr(arguments, option)
    return updated


def run_directory(config: dict, run_id: str, *parts: str) -> str:
    """The folder of a run, or a path inside it: <output_root>/<run id>/<parts...>."""
    return os.path.join(config["paths"]["output_root"], run_id, *parts)


def main():
    """Command line: print the value at a dotted key, for shell scripts."""
    parser = argparse.ArgumentParser(description="Print one value of the pipeline settings.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    get_parser = subcommands.add_parser("get", help="print the value at a dotted key")
    get_parser.add_argument("key", help='dotted key, for example "paths.output_root"')
    get_parser.add_argument("--overlay", help="YAML file merged over the settings")
    arguments = parser.parse_args()

    value = get(load_config(overlay=arguments.overlay), arguments.key)
    # Plain values print as they are, so a shell script can use them directly, and lists and dictionaries print as JSON
    print(json.dumps(value) if isinstance(value, (dict, list)) else value)


if __name__ == "__main__":
    main()

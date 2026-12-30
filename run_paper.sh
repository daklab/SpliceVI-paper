#!/usr/bin/env bash
# Runs the reproduction pipeline, or some of its run groups: a thin wrapper around pipeline/run_paper.py.
#
# Usage (from the repository root):
#   bash run_paper.sh --list                                   # the run groups
#   bash run_paper.sh --run_id <run> --groups main_figures --dry_run
#   bash run_paper.sh --run_id <run> --groups atlas_latents easysci
#   bash run_paper.sh --run_id <run> --targets figure_3 ledger:downsampled_allen
# The jobs are submitted to SLURM, or run one after another with scheduler mode local (config/paths.yaml scheduler).
# The script reads config/paths.yaml with the python3 on the PATH, which needs PyYAML.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f config/paths.yaml ]; then
  echo "config/paths.yaml is missing: copy config/paths.template.yaml to config/paths.yaml and fill in this machine's paths" >&2
  exit 1
fi
# The Python environment of config/paths.yaml (or of config/paths.local.yaml, which replaces its values)
eval "$(python3 - <<'PYTHON'
import os
import yaml
setup = yaml.safe_load(open("config/paths.yaml"))["environments"]["python"]
if os.path.exists("config/paths.local.yaml"):
    setup = (yaml.safe_load(open("config/paths.local.yaml")) or {}).get("environments", {}).get("python", setup)
print(setup)
PYTHON
)"
export PYTHONPATH="$PWD"
exec python pipeline/run_paper.py "$@"

#!/usr/bin/env bash
# Pseudobulk differential splicing between two cell types with LeafCutter, for the pair folders of
# build_cell_type_pairs.py.
#
# Groups are the two cell types and the animal is a confounder (paired design). The second cell type of the folder
# name is listed first, so LeafCutter's deltapsi = A - B, the direction of SpliceVI's est_prob1 - est_prob2. LeafCutter's
# default filters are kept (an intron in >= 5 samples, >= 3 samples per group with >= 20 cluster reads).
# Writes <pair>/leafcutter_groups.txt and <pair>/leafcutter_{cluster_significance,effect_sizes}.txt. When no cluster of
# a pair passes the filters, leafcutter_ds.R stops with an error and writes no effect sizes. That pair is reported as
# "FAILED" and the loop goes on: the scoring treats a pair without effect sizes as one where LeafCutter tested nothing.
# The full-depth results of about half of the pairs differ on another CPU type, by up to about 40 significant clusters
# in a pair, so the pipeline runs each pair on the CPU type of its original task (README.md of this folder).
#
# Usage: bash evaluate/pseudobulk/run_leafcutter.sh <pairs_dir> [<pair folder pattern, default *__vs__*>]
#        Run from the repository root with the Python environment active (for the settings). The pattern lets one job
#        run one pair, and folders that do not exist are skipped. Threads: SLURM_CPUS_PER_TASK (default 4).
set -euo pipefail
PAIRS="$1"
PATTERN="${2:-*__vs__*}"
export PYTHONPATH="${PYTHONPATH:-$PWD}"

# LeafCutter and its R environment, from config/paths.yaml.
LEAFCUTTER_DS=$(python -m common.config get paths.tools.leafcutter_ds)
R_SETUP=$(python -m common.config get paths.environments.r_leafcutter)
set +u
eval "${R_SETUP}"
set -u

for pair_dir in "${PAIRS}"/${PATTERN}/; do
  [[ -d "${pair_dir}" ]] || continue
  pair_dir="${pair_dir%/}"
  pair=$(basename "${pair_dir}")
  type_a="${pair%%__vs__*}"
  type_b="${pair##*__vs__}"

  # Groups file: sample, cell type, animal (the confounder), with the reference cell type (B) first.
  groups="${pair_dir}/leafcutter_groups.txt"
  awk -F'\t' -v B="${type_b}" 'NR > 1 && $3 == B { print $1, $3, "m_" $2 }' "${pair_dir}/samples.tsv" > "${groups}"
  awk -F'\t' -v A="${type_a}" 'NR > 1 && $3 == A { print $1, $3, "m_" $2 }' "${pair_dir}/samples.tsv" >> "${groups}"

  echo "[LEAFCUTTER] ${pair}"
  Rscript "${LEAFCUTTER_DS}" --num_threads "${SLURM_CPUS_PER_TASK:-4}" -o "${pair_dir}/leafcutter" \
    "${pair_dir}/leafcutter_counts.txt.gz" "${groups}" || echo "[LEAFCUTTER] FAILED ${pair} (no testable cluster)"
done

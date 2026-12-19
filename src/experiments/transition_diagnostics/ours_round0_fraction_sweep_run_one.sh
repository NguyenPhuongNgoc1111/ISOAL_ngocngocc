#!/bin/bash
set -eo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"
DATASET="${1:?Supply mammal or insect_mini}"
PERCENT="${2:?Supply 3 or 5}"
VARIANT="${3:?Supply w_T or w_o_T}"
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai
if type module >/dev/null 2>&1; then
  module load cuda
fi
export PYTHONUNBUFFERED=1
python experiments/transition_diagnostics/ours_round0_fraction_sweep.py run \
  --dataset "$DATASET" --percent "$PERCENT" --variant "$VARIANT"

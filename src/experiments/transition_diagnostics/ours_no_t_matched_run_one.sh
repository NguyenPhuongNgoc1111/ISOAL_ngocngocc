#!/bin/bash
# Bootstrap the same genkai environment as the completed Oracle-T pilots.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"
DATASET="${1:?Usage: ours_no_t_matched_run_one.sh <mammal|insect_mini> <preflight|run|audit>}"
PHASE="${2:-preflight}"
RSC_RESULT_ROOT="${RSC_RESULT_ROOT:-$SRC_DIR/result/B_100}"
export PYTHONUNBUFFERED=1

# CPU-only metadata checks do not need a CUDA module or shell activation.
# Use the same conda interpreter directly; compute jobs retain the full setup.
PREFLIGHT_PYTHON="$HOME/miniconda3/envs/genkai/bin/python"
if [[ "$PHASE" == preflight && -x "$PREFLIGHT_PYTHON" ]]; then
  exec "$PREFLIGHT_PYTHON" experiments/transition_diagnostics/ours_no_t_matched.py \
    "$DATASET" "$PHASE" --result-root "$RSC_RESULT_ROOT"
fi

set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi
conda activate genkai
if type module >/dev/null 2>&1; then
  module load cuda
fi
set +u
python experiments/transition_diagnostics/ours_no_t_matched.py \
  "$DATASET" "$PHASE" --result-root "$RSC_RESULT_ROOT"

#!/bin/bash
# Prepare eight paired jobs; SUBMIT=1 submits after all fraction preflights pass.
set -eo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"
SUBMIT="${SUBMIT:-0}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"
if [[ "$SUBMIT" != 0 && "$SUBMIT" != 1 ]] || [[ "$RSCGRP" != b-batch ]]; then
  echo "Use SUBMIT=0/1 and RSCGRP=b-batch." >&2
  exit 2
fi
PREFLIGHT_PYTHON="$HOME/miniconda3/envs/genkai/bin/python"
[[ -x "$PREFLIGHT_PYTHON" ]] || PREFLIGHT_PYTHON=python
export PYTHONUNBUFFERED=1
"$PREFLIGHT_PYTHON" experiments/transition_diagnostics/ours_round0_fraction_sweep.py prepare \
  --elapse "$ELAPSE"
echo "R0=ceil(3% or 5% of each full class), selection seed 17; training seed 0."
echo "Ours w_T and w_o_T; B=100, VLM cost=1/50, alpha=0.0, R0-R5, 50 epochs/phase."
echo "queue=b-batch; elapse=$ELAPSE/job; eight jobs."
if [[ "$SUBMIT" == 1 ]]; then
  "$PREFLIGHT_PYTHON" experiments/transition_diagnostics/ours_round0_fraction_sweep.py submit
else
  echo "Dry run only; no job was submitted."
fi

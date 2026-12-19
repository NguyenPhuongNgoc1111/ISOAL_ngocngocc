#!/bin/bash
# Run one Human-only ISOAL Mammal experiment.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

SEED="${1:?Usage: bash experiments/mammal/isoal_run_one.sh <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" && "$BUDGET" != "500" && "$BUDGET" != "1000" ]]; then
  echo "Mammal ISOAL supports BUDGET=100, 500, or 1000; got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_HUMAN_WEAK" != "0.1" ]]; then
  echo "Mammal ISOAL requires COST_HUMAN_WEAK=0.1, got $COST_HUMAN_WEAK" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" ]]; then
  echo "Mammal ISOAL requires NUM_ROUNDS=6, got $NUM_ROUNDS" >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1: $RESUME" >&2
  exit 2
fi
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "PREFLIGHT_ONLY must be 0 or 1: $PREFLIGHT_ONLY" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/mammal/seed$SEED"
ROUND0_FULL_PATH="$OUTPUT_DIR/round0_full_mammal.npy"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

if [[ ! -f "$INAT21_MAMMAL_ROOT/PREPARED.ok" ]]; then
  echo "Prepared Mammal dataset marker is missing: $INAT21_MAMMAL_ROOT/PREPARED.ok" >&2
  exit 1
fi
if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  exit 1
fi

# PJM jobs do not inherit the interactive conda activation.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - <<'PY'
from mammal import load_mammal_metadata

(
    _data_root,
    train_df,
    test_df,
    train_full,
    train_weak_gt,
    train_weak_pred,
    train_full_pred,
    _test_full,
    _test_weak,
) = load_mammal_metadata(use_vlm_labels=False)

assert len(train_df) == 68_917
assert len(test_df) == 2_460
assert len(train_full) == len(train_weak_gt) == 68_917
assert (train_weak_pred == train_weak_gt).all()
assert (train_full_pred == -1).all()
print("ISOAL Mammal Human-only metadata preflight: PASS")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "ISOAL Mammal preflight completed for seed $SEED."
  exit 0
fi

python - <<'PY'
import numpy as np
import torch

print(f"Python: {__import__('sys').executable}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for this ISOAL Mammal job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "ISOAL Mammal protocol"
echo "  dataset: mammal"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  VLM-Weak: disabled"
echo "  VLM-Full: disabled"
echo "  transition matrices: disabled"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 3 Human-Full images/species, selection seed 17"
echo "  Round-0 file: $ROUND0_FULL_PATH (created by run.py inside seed output)"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset mammal \
  --budget "$BUDGET" \
  --cost_weak "$COST_HUMAN_WEAK" \
  --cost_human_weak "$COST_HUMAN_WEAK" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_FULL_PATH" \
  --no_vlm_labels \
  --no_ai_full \
  --no_transition_matrix \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" <<'PY'
import csv
from pathlib import Path
import sys

output_dir = Path(sys.argv[1])
metrics_path = output_dir / "round_metrics.csv"
with metrics_path.open(newline="") as handle:
    rounds = sorted({int(row["round"]) for row in csv.DictReader(handle)})
if rounds != list(range(6)):
    raise ValueError(f"Incomplete Mammal ISOAL metrics: rounds={rounds}")
latest = output_dir / "checkpoints" / "latest.pt"
if not latest.is_file() or latest.stat().st_size == 0:
    raise FileNotFoundError(f"Missing final checkpoint: {latest}")
print("ISOAL Mammal completion audit: PASS")
PY

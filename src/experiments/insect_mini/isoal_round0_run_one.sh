#!/bin/bash
# Run one isolated Round-0-only Human-only ISOAL Insect-mini pilot.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

SEED="${1:?Usage: bash experiments/insect_mini/isoal_round0_run_one.sh <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL/insect_mini/pilot_round0}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

if [[ "$SEED" != "0" ]]; then
  echo "The isolated Insect-mini Round-0 pilot requires seed 0, got $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "The Insect-mini pilot requires BUDGET=100, got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_HUMAN_WEAK" != "0.1" ]]; then
  echo "The Insect-mini pilot requires COST_HUMAN_WEAK=0.1, got $COST_HUMAN_WEAK" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "1" ]]; then
  echo "The Round-0-only pilot requires NUM_ROUNDS=1, got $NUM_ROUNDS" >&2
  exit 2
fi
if [[ "$NUM_EPOCHS" != "50" ]]; then
  echo "The Insect-mini protocol requires NUM_EPOCHS=50, got $NUM_EPOCHS" >&2
  exit 2
fi
if [[ "$MODEL_BACKBONE" != "vit_b_16" ]]; then
  echo "The Insect-mini protocol requires MODEL_BACKBONE=vit_b_16" >&2
  exit 2
fi
if [[ "$OPTIMIZER" != "adam" ]]; then
  echo "The Insect-mini protocol requires OPTIMIZER=adam" >&2
  exit 2
fi
if [[ "$LR" != "3e-05" ]]; then
  echo "The Insect-mini protocol requires LR=3e-05, got $LR" >&2
  exit 2
fi
if [[ "$BATCH_SIZE" != "32" ]]; then
  echo "The Insect-mini protocol requires BATCH_SIZE=32" >&2
  exit 2
fi
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "PREFLIGHT_ONLY must be 0 or 1: $PREFLIGHT_ONLY" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/seed$SEED"
ROUND0_FULL_PATH="$OUTPUT_DIR/round0_full_insect_mini.npy"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

if [[ ! -f "$INAT21_INSECT_MINI_ROOT/PREPARED.ok" ]]; then
  echo "Prepared Insect-mini marker is missing: $INAT21_INSECT_MINI_ROOT/PREPARED.ok" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty pilot output: $OUTPUT_DIR" >&2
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
import numpy as np

from insect_mini import load_insect_mini_metadata
from loader import split_val_per_class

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
) = load_insect_mini_metadata(use_vlm_labels=False)

idx_train, idx_val = split_val_per_class(
    train_full,
    n_val_per_class=2,
    seed=42,
)
assert len(train_df) == 126_300
assert len(test_df) == 25_260
assert len(idx_train) == 125_920
assert len(idx_val) == 380
assert len(np.unique(train_full[idx_train])) == 190
assert np.min(np.unique(train_full[idx_train], return_counts=True)[1]) >= 3
assert np.array_equal(train_weak_pred, train_weak_gt)
assert np.all(train_full_pred == -1)
print("ISOAL Insect-mini Human-only Round-0 metadata preflight: PASS")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "ISOAL Insect-mini Round-0 pilot preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Insect-mini pilot.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

echo "ISOAL Insect-mini isolated Round-0 pilot"
echo "  dataset: insect_mini"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  VLM labels: disabled"
echo "  transition matrices: disabled"
echo "  budget: $BUDGET (unused during Round 0)"
echo "  Round 0: 570 Human-Full images (3/family), selection seed 17"
echo "  model: $MODEL_BACKBONE, $OPTIMIZER, lr=$LR"
echo "  batch size: $BATCH_SIZE, epochs: $NUM_EPOCHS"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset insect_mini \
  --budget "$BUDGET" \
  --cost_weak "$COST_HUMAN_WEAK" \
  --cost_human_weak "$COST_HUMAN_WEAK" \
  --model_backbone "$MODEL_BACKBONE" \
  --optimizer "$OPTIMIZER" \
  --lr "$LR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_FULL_PATH" \
  --no_vlm_labels \
  --no_ai_full \
  --no_transition_matrix

python - "$OUTPUT_DIR" <<'PY'
import csv
import json
from pathlib import Path
import sys

import numpy as np

output_dir = Path(sys.argv[1])
metrics_path = output_dir / "round_metrics.csv"
with metrics_path.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if len(rows) != 1 or int(rows[0]["round"]) != 0:
    raise ValueError(f"Expected only Round 0 metrics, got: {rows}")
if int(rows[0]["weak_count"]) != 0:
    raise ValueError(f"Round 0 unexpectedly contains weak labels: {rows[0]}")
if int(rows[0]["vlm_full_count"]) != 0:
    raise ValueError(f"Round 0 unexpectedly contains VLM-Full labels: {rows[0]}")
if int(rows[0]["human_full_count"]) != 570:
    raise ValueError(f"Round 0 must contain 570 Human-Full labels: {rows[0]}")

round0_path = output_dir / "round0_full_insect_mini.npy"
indices = np.load(round0_path, allow_pickle=False)
if len(indices) != 570 or len(np.unique(indices)) != 570:
    raise ValueError("Round-0 index file must contain 570 unique indices.")

manifest = json.loads((output_dir / "run_manifest.json").read_text())
args = manifest["args"]
required = {
    "dataset": "insect_mini",
    "seed": 0,
    "num_rounds": 1,
    "num_epochs": 50,
    "budget": 100,
    "no_vlm_labels": True,
    "no_ai_full": True,
    "no_transition_matrix": True,
}
for key, expected in required.items():
    if args.get(key) != expected:
        raise ValueError(
            f"Unexpected run_manifest value {key}={args.get(key)!r}; "
            f"expected {expected!r}."
        )

checkpoint_dir = output_dir / "checkpoints"
for name in ("round_1_best.pt", "latest.pt"):
    path = checkpoint_dir / name
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing Round-0 checkpoint: {path}")

transition_files = list(output_dir.glob("transition_matrix*.npy"))
if transition_files:
    raise ValueError(f"Transition matrices must be absent: {transition_files}")

print("ISOAL Insect-mini isolated Round-0 completion audit: PASS")
print(f"Round-0 validation accuracy: {float(rows[0]['val_accuracy']):.2f}%")
print(f"Round-0 test accuracy: {float(rows[0]['test_accuracy']):.2f}%")
PY

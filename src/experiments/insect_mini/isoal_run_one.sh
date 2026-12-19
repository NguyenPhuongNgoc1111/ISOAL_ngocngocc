#!/bin/bash
# Run one official Human-only ISOAL Insect-mini experiment.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

SEED="${1:?Usage: bash experiments/insect_mini/isoal_run_one.sh <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

if [[ ! "$SEED" =~ ^[012]$ ]]; then
  echo "Official Insect-mini ISOAL seed must be 0, 1, or 2: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "Insect-mini ISOAL requires BUDGET=100, got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_HUMAN_WEAK" != "0.1" ]]; then
  echo "Insect-mini ISOAL requires COST_HUMAN_WEAK=0.1, got $COST_HUMAN_WEAK" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" ]]; then
  echo "Official Insect-mini ISOAL requires NUM_ROUNDS=6, got $NUM_ROUNDS" >&2
  exit 2
fi
if [[ "$NUM_EPOCHS" != "50" ]]; then
  echo "Official Insect-mini ISOAL requires NUM_EPOCHS=50, got $NUM_EPOCHS" >&2
  exit 2
fi
if [[ "$MODEL_BACKBONE" != "vit_b_16" ]]; then
  echo "Official Insect-mini ISOAL requires MODEL_BACKBONE=vit_b_16" >&2
  exit 2
fi
if [[ "$OPTIMIZER" != "adam" ]]; then
  echo "Official Insect-mini ISOAL requires OPTIMIZER=adam" >&2
  exit 2
fi
if [[ "$LR" != "3e-05" ]]; then
  echo "Official Insect-mini ISOAL requires LR=3e-05, got $LR" >&2
  exit 2
fi
if [[ "$BATCH_SIZE" != "32" ]]; then
  echo "Official Insect-mini ISOAL requires BATCH_SIZE=32" >&2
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
OUTPUT_DIR="$RESULT_ROOT/insect_mini/seed$SEED"
ROUND0_FULL_PATH="$OUTPUT_DIR/round0_full_insect_mini.npy"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

if [[ ! -f "$INAT21_INSECT_MINI_ROOT/PREPARED.ok" ]]; then
  echo "Prepared Insect-mini marker is missing: $INAT21_INSECT_MINI_ROOT/PREPARED.ok" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" && "$RESUME" != "1" ]] && \
   [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" && "$RESUME" == "1" ]]; then
  if [[ ! -s "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
    echo "Resume requested but latest checkpoint is missing: $OUTPUT_DIR/checkpoints/latest.pt" >&2
    exit 1
  fi
  if [[ ! -s "$OUTPUT_DIR/round_metrics.csv" ]]; then
    echo "Resume requested but round_metrics.csv is missing: $OUTPUT_DIR" >&2
    exit 1
  fi
  if [[ ! -s "$ROUND0_FULL_PATH" ]]; then
    echo "Resume requested but Round-0 indices are missing: $ROUND0_FULL_PATH" >&2
    exit 1
  fi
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
print("ISOAL Insect-mini Human-only metadata preflight: PASS")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "ISOAL Insect-mini preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Insect-mini ISOAL job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "Official ISOAL Insect-mini protocol"
echo "  dataset: insect_mini"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  VLM-Weak: disabled"
echo "  VLM-Full: disabled"
echo "  transition matrices: disabled"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 570 Human-Full images (3/family), selection seed 17"
echo "  model: $MODEL_BACKBONE, $OPTIMIZER, lr=$LR"
echo "  batch size: $BATCH_SIZE, epochs: $NUM_EPOCHS"
echo "  resume: $RESUME"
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
  --no_transition_matrix \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" "$SEED" <<'PY'
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

output_dir = Path(sys.argv[1])
expected_seed = int(sys.argv[2])

with (output_dir / "round_metrics.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
rounds = [int(row["round"]) for row in rows]
if rounds != list(range(6)):
    raise ValueError(f"Incomplete Insect-mini ISOAL metrics: rounds={rounds}")
if int(rows[0]["weak_count"]) != 0:
    raise ValueError(f"Round 0 unexpectedly contains Human-Weak labels: {rows[0]}")
if any(int(row["vlm_full_count"]) != 0 for row in rows):
    raise ValueError("VLM-Full acquisition occurred in Human-only ISOAL.")
if int(rows[0]["human_full_count"]) != 570:
    raise ValueError(f"Round 0 must contain 570 Human-Full labels: {rows[0]}")
if any(int(row["human_full_count"]) < 570 for row in rows):
    raise ValueError("Human-Full count fell below the fixed Round-0 set.")

round0_path = output_dir / "round0_full_insect_mini.npy"
round0_indices = np.load(round0_path, allow_pickle=False)
if len(round0_indices) != 570 or len(np.unique(round0_indices)) != 570:
    raise ValueError("Round-0 file must contain 570 unique indices.")

manifest = json.loads((output_dir / "run_manifest.json").read_text())
args = manifest["args"]
required = {
    "dataset": "insect_mini",
    "seed": expected_seed,
    "num_rounds": 6,
    "num_epochs": 50,
    "budget": 100,
    "model_backbone": "vit_b_16",
    "optimizer": "adam",
    "batch_size": 32,
    "no_vlm_labels": True,
    "no_ai_full": True,
    "no_transition_matrix": True,
    "ai_full_to_weak_mode": "none",
}
for key, expected in required.items():
    if args.get(key) != expected:
        raise ValueError(
            f"Unexpected manifest value {key}={args.get(key)!r}; "
            f"expected {expected!r}."
        )
if float(args["lr"]) != 3e-5:
    raise ValueError(f"Unexpected learning rate: {args['lr']}")
if float(args["cost_human_weak"]) != 0.1:
    raise ValueError(f"Unexpected Human-Weak cost: {args['cost_human_weak']}")

transition_files = list(output_dir.glob("transition_matrix*.npy"))
if transition_files:
    raise ValueError(f"Transition matrices must be absent: {transition_files}")

checkpoint_dir = output_dir / "checkpoints"
history_dir = output_dir / "history"
for round_id in range(1, 7):
    checkpoint_path = checkpoint_dir / f"round_{round_id}_best.pt"
    history_path = history_dir / f"round_{round_id}_history.npz"
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    if not history_path.is_file() or history_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing history: {history_path}")

for name in ("latest.pt", "best_overall.pt"):
    path = checkpoint_dir / name
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing final checkpoint record: {path}")

try:
    checkpoint = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    checkpoint = torch.load(checkpoint_dir / "latest.pt", map_location="cpu")
if int(checkpoint["round"]) != 6:
    raise ValueError(f"Latest checkpoint is not Round 6: {checkpoint['round']}")
annotation = np.asarray(checkpoint["annotation_type"])
expected_counts = {
    1: int(rows[-1]["weak_count"]),
    2: int(rows[-1]["vlm_full_count"]),
    3: int(rows[-1]["human_full_count"]),
}
for annotation_type, expected_count in expected_counts.items():
    actual = int(np.sum(annotation == annotation_type))
    if actual != expected_count:
        raise ValueError(
            f"Final annotation count mismatch for type {annotation_type}: "
            f"checkpoint={actual}, metrics={expected_count}."
        )

print("ISOAL Insect-mini completion audit: PASS")
print(f"Round-0 SHA-256 recorded in manifest: {manifest['round0_selection']['sha256']}")
print(f"Final test accuracy: {float(rows[-1]['test_accuracy']):.2f}%")
PY

#!/bin/bash
# Run original Ours with T_weak/T_full for one Mammal VLM cost.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

COST_VLM="${1:?Usage: bash experiments/mammal/ours_cost_run_one.sh <0.05|0.01> <seed>}"
SEED="${2:?Usage: bash experiments/mammal/ours_cost_run_one.sh <0.05|0.01> <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours}"
BUDGET="${BUDGET:-100}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$COST_VLM" in
  0.05) COST_TAG="cost_1_20"; COST_FRACTION="1/20" ;;
  0.01) COST_TAG="cost_1_100"; COST_FRACTION="1/100" ;;
  *)
    echo "COST_VLM must be 0.05 (1/20) or 0.01 (1/100), got $COST_VLM" >&2
    exit 2
    ;;
esac
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" && "$BUDGET" != "500" && "$BUDGET" != "1000" ]]; then
  echo "Mammal Ours cost sweep supports BUDGET=100, 500, or 1000." >&2
  exit 2
fi
if [[ "$TRANSITION_ALPHA" != "0.0" && "$TRANSITION_ALPHA" != "0.1" ]]; then
  echo "TRANSITION_ALPHA must be 0.0 or 0.1." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "This protocol requires NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi
for flag in RESUME PREFLIGHT_ONLY; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/mammal/$COST_TAG/seed$SEED"
ROUND0_PATH="$OUTPUT_DIR/round0_full_mammal.npy"
T_WEAK_PATH="$OUTPUT_DIR/transition_matrix_round0_mammal.npy"
T_FULL_PATH="$OUTPUT_DIR/transition_matrix_full_round0_mammal.npy"
T_FULL_TO_WEAK_PATH="$OUTPUT_DIR/transition_matrix_full_to_weak_round0_mammal.npy"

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

python - <<'PY'
import hashlib
import os
from pathlib import Path

import numpy as np

from loader import split_val_per_class
from mammal import load_mammal_metadata


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


(
    _data_root,
    train_df,
    test_df,
    train_full,
    _train_weak_gt,
    train_weak_pred,
    train_full_pred,
    _test_full,
    _test_weak,
) = load_mammal_metadata(use_vlm_labels=True)
idx_train, idx_val = split_val_per_class(
    train_full, n_val_per_class=2, seed=42
)
assert len(train_df) == 68_917
assert len(test_df) == 2_460
assert len(idx_train) == 68_425
assert len(idx_val) == 492
assert int(np.sum(train_weak_pred[idx_train] != -1)) == 68_130
assert int(np.sum(train_full_pred[idx_train] != -1)) == 68_261

label_root = Path(os.environ["MAMMAL_LABEL_ROOT"])
for name in (
    "predict_weak_labels_family.npy",
    "predict_full_label_species.npy",
):
    print(f"sha256 {name}: {sha256(label_root / name)}")
print("Mammal Ours cost-sweep metadata preflight: PASS")
print("AI-Full-to-weak mode required by this protocol: none")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Ours Mammal/$COST_TAG preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Mammal Ours job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "Original Ours Mammal VLM-cost sweep"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  VLM-Weak cost: $COST_VLM ($COST_FRACTION)"
echo "  VLM-Full cost: $COST_VLM ($COST_FRACTION)"
echo "  VLM-Full-to-weak: disabled"
echo "  T_weak: enabled, alpha=$TRANSITION_ALPHA"
echo "  T_full: enabled, alpha=$TRANSITION_ALPHA"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 738 Human-Full, selection seed 17, created inside seed output"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset mammal \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --transition_matrix_smoothing_alpha "$TRANSITION_ALPHA" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --ai_full_to_weak_mode none \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" "$COST_VLM" "$TRANSITION_ALPHA" "$BUDGET" <<'PY'
import csv
import json
from pathlib import Path
import sys

import numpy as np


output = Path(sys.argv[1])
expected_cost = float(sys.argv[2])
expected_alpha = float(sys.argv[3])
expected_budget = int(sys.argv[4])
with (output / "round_metrics.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if [int(row["round"]) for row in rows] != list(range(6)):
    raise ValueError("Incomplete Mammal Ours cost-sweep metrics.")

with (output / "run_manifest.json").open(encoding="utf-8") as handle:
    manifest = json.load(handle)
args = manifest["args"]
if args["ai_full_to_weak_mode"] != "none":
    raise ValueError("AI-Full-to-weak must remain disabled.")
if args["no_vlm_labels"] or args["no_ai_full"] or args["no_transition_matrix"]:
    raise ValueError("Both VLM actions and both transition matrices are required.")
if not np.isclose(float(args["transition_matrix_smoothing_alpha"]), expected_alpha):
    raise ValueError(
        "Unexpected transition alpha: "
        f"{args['transition_matrix_smoothing_alpha']} != {expected_alpha}"
    )
if int(args["budget"]) != expected_budget:
    raise ValueError(f"Unexpected budget: {args['budget']} != {expected_budget}")
if not np.isclose(float(args["cost_weak"]), expected_cost):
    raise ValueError(f"Unexpected VLM cost: {args['cost_weak']}")

for name, path, shape in (
    ("T_weak", output / "transition_matrix_round0_mammal.npy", (64, 64)),
    ("T_full", output / "transition_matrix_full_round0_mammal.npy", (246, 246)),
):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing/empty {name}: {path}")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid {name}: shape={matrix.shape}, path={path}")

forbidden = output / "transition_matrix_full_to_weak_round0_mammal.npy"
if forbidden.exists():
    raise RuntimeError(f"Forbidden AI-Full-to-weak matrix exists: {forbidden}")
latest = output / "checkpoints" / "latest.pt"
if not latest.is_file() or latest.stat().st_size == 0:
    raise FileNotFoundError(f"Missing final latest checkpoint: {latest}")
print("Ours Mammal cost-sweep completion audit: PASS")
PY

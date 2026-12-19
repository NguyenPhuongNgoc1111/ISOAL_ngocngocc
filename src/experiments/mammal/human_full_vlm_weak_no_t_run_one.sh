#!/bin/bash
# Run Human-Full + VLM-Weak without transition matrices on Mammal.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

SEED="${1:?Usage: bash experiments/mammal/human_full_vlm_weak_no_t_run_one.sh <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Human_full_VLM_weak_w_o_T}"
BUDGET="${BUDGET:-100}"
COST_VLM_WEAK="${COST_VLM_WEAK:-0.02}"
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
  echo "Mammal Human-Full+VLM-Weak/no-T supports BUDGET=100, 500, or 1000." >&2
  exit 2
fi
if [[ "$COST_VLM_WEAK" != "0.02" ]]; then
  echo "Required protocol: COST_VLM_WEAK=0.02 (1/50)." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Required protocol: NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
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
OUTPUT_DIR="$RESULT_ROOT/mammal/cost_1_50/seed$SEED"
ROUND0_PATH="$OUTPUT_DIR/round0_full_mammal.npy"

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
    _train_full_pred,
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

weak_path = (
    Path(os.environ["MAMMAL_LABEL_ROOT"])
    / "predict_weak_labels_family.npy"
)
print(f"VLM-Weak sha256: {sha256(weak_path)}")
print("Mammal Human-Full+VLM-Weak/no-T metadata preflight: PASS")
print("VLM-Full acquisition required by this protocol: disabled")
print("All transition matrices required by this protocol: disabled")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Human-Full+VLM-Weak/no-T Mammal preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Mammal job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "Human-Full + VLM-Weak without T on Mammal"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  VLM-Weak cost: $COST_VLM_WEAK"
echo "  VLM-Full: disabled"
echo "  AI-Full-to-weak: disabled"
echo "  transition matrices: disabled"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 738 Human-Full, selection seed 17, created inside seed output"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset mammal \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM_WEAK" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --no_transition_matrix \
  --no_ai_full \
  --ai_full_to_weak_mode none \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" <<'PY'
import csv
import json
from pathlib import Path
import sys


output = Path(sys.argv[1])
with (output / "round_metrics.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if [int(row["round"]) for row in rows] != list(range(6)):
    raise ValueError("Incomplete Mammal Human-Full+VLM-Weak/no-T metrics.")
if any(int(row["vlm_full_count"]) != 0 for row in rows):
    raise ValueError("VLM-Full acquisition occurred although --no_ai_full was set.")

with (output / "run_manifest.json").open(encoding="utf-8") as handle:
    manifest = json.load(handle)
args = manifest["args"]
if not args["no_ai_full"]:
    raise ValueError("run_manifest does not record --no_ai_full.")
if args["no_vlm_labels"]:
    raise ValueError("VLM-Weak must remain enabled.")
if not args["no_transition_matrix"]:
    raise ValueError("All transition matrices must be disabled.")
if args["ai_full_to_weak_mode"] != "none":
    raise ValueError("AI-Full-to-weak must remain disabled.")
if float(args["cost_weak"]) != 0.02:
    raise ValueError("VLM-Weak cost must be 0.02.")

for forbidden in output.glob("transition_matrix*.npy"):
    raise RuntimeError(f"Forbidden transition matrix exists: {forbidden}")

latest = output / "checkpoints" / "latest.pt"
if not latest.is_file() or latest.stat().st_size == 0:
    raise FileNotFoundError(f"Missing final latest checkpoint: {latest}")
print("Human-Full+VLM-Weak/no-T Mammal completion audit: PASS")
PY

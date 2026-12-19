#!/bin/bash
# Run one original-Uchida Ours Mammal experiment (without AI-Full-to-weak).
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

VARIANT="${1:?Usage: bash experiments/mammal/ours_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
SEED="${2:?Usage: bash experiments/mammal/ours_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$VARIANT" in
  no_t)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours_w_o_T}"
    USE_TRANSITION=0
    TRANSITION_ALPHA="disabled"
    ;;
  alpha0p0)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours}"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.0"
    ;;
  alpha0p1)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours}"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.1"
    ;;
  *)
    echo "VARIANT must be no_t, alpha0p0, or alpha0p1, got $VARIANT" >&2
    exit 2
    ;;
esac

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" && "$BUDGET" != "500" && "$BUDGET" != "1000" ]]; then
  echo "Mammal Ours supports BUDGET=100, 500, or 1000; got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_VLM" != "0.02" ]]; then
  echo "Mammal Ours requires COST_VLM=0.02 (1/50), got $COST_VLM" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" ]]; then
  echo "Mammal Ours requires NUM_ROUNDS=6, got $NUM_ROUNDS" >&2
  exit 2
fi
if [[ "$NUM_EPOCHS" != "50" ]]; then
  echo "Mammal Ours requires NUM_EPOCHS=50, got $NUM_EPOCHS" >&2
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

# PJM jobs do not inherit the interactive conda activation.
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

label_root = Path(__import__("os").environ["MAMMAL_LABEL_ROOT"])
for name in (
    "predict_weak_labels_family.npy",
    "predict_full_label_species.npy",
):
    path = label_root / name
    print(f"sha256 {name}: {sha256(path)}")

print("Mammal Ours VLM metadata preflight: PASS")
print("AI-Full-to-weak mode required by this protocol: none")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Ours Mammal/$VARIANT preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Ours Mammal job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi
TRANSITION_ARGS=()
if [[ "$USE_TRANSITION" == "1" ]]; then
  TRANSITION_ARGS+=(--transition_matrix_smoothing_alpha "$TRANSITION_ALPHA")
else
  TRANSITION_ARGS+=(--no_transition_matrix)
fi

echo "Original-Uchida Ours Mammal protocol"
echo "  variant: $VARIANT"
echo "  dataset: mammal"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  VLM-Weak cost: $COST_VLM"
echo "  VLM-Full cost: $COST_VLM"
echo "  VLM-Full-to-weak: disabled"
echo "  weak head: VLM-Weak + Human-Full mapped to weak"
echo "  full head: VLM-Full + Human-Full"
echo "  transition correction: $USE_TRANSITION"
echo "  transition alpha: $TRANSITION_ALPHA"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 738 Human-Full, selection seed 17, created inside seed output"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset mammal \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --ai_full_to_weak_mode none \
  "${TRANSITION_ARGS[@]}" \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" "$VARIANT" <<'PY'
import csv
import json
from pathlib import Path
import sys

import numpy as np


output = Path(sys.argv[1])
variant = sys.argv[2]
with (output / "round_metrics.csv").open(newline="") as handle:
    rounds = sorted({int(row["round"]) for row in csv.DictReader(handle)})
if rounds != list(range(6)):
    raise ValueError(f"Incomplete Mammal Ours metrics: rounds={rounds}")

with (output / "run_manifest.json").open(encoding="utf-8") as handle:
    manifest = json.load(handle)
args = manifest["args"]
if args["ai_full_to_weak_mode"] != "none":
    raise ValueError("AI-Full-to-weak must remain disabled.")
if args["no_vlm_labels"] or args["no_ai_full"]:
    raise ValueError("Both VLM-Weak and VLM-Full must remain enabled.")
if float(args["cost_weak"]) != 0.02:
    raise ValueError(f"Unexpected VLM cost: {args['cost_weak']}")

t_weak = output / "transition_matrix_round0_mammal.npy"
t_full = output / "transition_matrix_full_round0_mammal.npy"
t_full_to_weak = output / "transition_matrix_full_to_weak_round0_mammal.npy"
if t_full_to_weak.exists():
    raise RuntimeError(f"Forbidden AI-Full-to-weak matrix exists: {t_full_to_weak}")

if variant in {"alpha0p0", "alpha0p1"}:
    expected_alpha = {"alpha0p0": 0.0, "alpha0p1": 0.1}[variant]
    if not np.isclose(
        float(args["transition_matrix_smoothing_alpha"]), expected_alpha
    ):
        raise ValueError(
            "Unexpected transition alpha: "
            f"{args['transition_matrix_smoothing_alpha']} != {expected_alpha}"
        )
    for name, path, shape in (
        ("T_weak", t_weak, (64, 64)),
        ("T_full", t_full, (246, 246)),
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/empty {name}: {path}")
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape != shape or not np.all(np.isfinite(matrix)):
            raise ValueError(f"Invalid {name}: shape={matrix.shape}, path={path}")
else:
    unexpected = [path for path in (t_weak, t_full) if path.exists()]
    if unexpected:
        raise RuntimeError(f"No-T run created transition matrices: {unexpected}")

latest = output / "checkpoints" / "latest.pt"
if not latest.is_file() or latest.stat().st_size == 0:
    raise FileNotFoundError(f"Missing final latest checkpoint: {latest}")
print(f"Ours Mammal/{variant} completion audit: PASS")
PY

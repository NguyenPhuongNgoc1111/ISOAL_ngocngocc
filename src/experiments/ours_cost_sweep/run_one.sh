#!/bin/bash
# Run one Ours transition-alpha and VLM-cost sweep experiment.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

DATASET="${1:?Usage: bash experiments/ours_cost_sweep/run_one.sh <cub200|aircraft> <seed>}"
SEED="${2:?Usage: bash experiments/ours_cost_sweep/run_one.sh <cub200|aircraft> <seed>}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:?Set COST_VLM to 0.05 (1/20) or 0.01 (1/100)}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$TRANSITION_ALPHA" in
  0.0) ALPHA_TAG="alpha0p0" ;;
  0.1) ALPHA_TAG="alpha0p1" ;;
  *)
    echo "TRANSITION_ALPHA must be exactly 0.0 or 0.1, got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac

case "$COST_VLM" in
  0.05)
    COST_TAG="cost1over20"
    COST_FRACTION="1/20"
    ;;
  0.01)
    COST_TAG="cost1over100"
    COST_FRACTION="1/100"
    ;;
  *)
    echo "COST_VLM must be exactly 0.05 (1/20) or 0.01 (1/100), got $COST_VLM" >&2
    exit 2
    ;;
esac

RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours_${ALPHA_TAG}_${COST_TAG}}"

case "$DATASET" in
  cub200)
    ARTIFACT_SUFFIX="cub"
    EXPECTED_VLM_LABELS=5994
    EXPECTED_WEAK_CLASSES=70
    EXPECTED_FULL_CLASSES=200
    ;;
  aircraft)
    ARTIFACT_SUFFIX="air"
    EXPECTED_VLM_LABELS=6667
    EXPECTED_WEAK_CLASSES=30
    EXPECTED_FULL_CLASSES=100
    ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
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

OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
VLM_WEAK_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_weak_labels.npy"
VLM_FULL_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_full_labels.npy"
T_WEAK_PATH="$OUTPUT_DIR/transition_matrix_round0_${ARTIFACT_SUFFIX}.npy"
T_FULL_PATH="$OUTPUT_DIR/transition_matrix_full_round0_${ARTIFACT_SUFFIX}.npy"

# Inputs are read-only. Round 0 and both T matrices are created by run.py
# inside this seed's isolated output directory after the PJM job starts.
for LABEL_PATH in "$VLM_WEAK_PATH" "$VLM_FULL_PATH"; do
  if [[ ! -s "$LABEL_PATH" ]]; then
    echo "Required VLM label file is missing or empty: $LABEL_PATH" >&2
    exit 1
  fi
done

if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  echo "Use RESUME=1 only when retrying this exact dataset, seed, and cost." >&2
  exit 1
fi

# PJM compute jobs do not inherit the interactive shell's active conda env.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - "$VLM_WEAK_PATH" "$VLM_FULL_PATH" "$EXPECTED_VLM_LABELS" "$TRANSITION_ALPHA" <<'PY'
import hashlib
import sys

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


weak_path, full_path = sys.argv[1:3]
expected = int(sys.argv[3])
alpha = float(sys.argv[4])
if alpha not in (0.0, 0.1):
    raise ValueError(f"This experiment requires alpha=0.0 or 0.1, got {alpha}")

for label_name, path in (("VLM-Weak", weak_path), ("VLM-Full", full_path)):
    labels = np.load(path, allow_pickle=True)
    if labels.ndim != 1 or len(labels) != expected:
        raise ValueError(
            f"Invalid {label_name} labels: shape={labels.shape}; expected ({expected},)"
        )
    print(f"{label_name} input: {path}")
    print(f"{label_name} count: {len(labels)}")
    print(f"{label_name} sha256: {sha256(path)}")
print(f"Weak and full transition-matrix smoothing alpha: {alpha}")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight completed successfully for $DATASET seed $SEED, VLM cost $COST_VLM."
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
    raise SystemExit("A CUDA GPU is required for this job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "Ours alpha/cost sweep: VLM-Weak + VLM-Full + Human-Full with both T matrices"
echo "  dataset: $DATASET"
echo "  seed: $SEED"
echo "  VLM-Weak cost: $COST_VLM ($COST_FRACTION)"
echo "  VLM-Full cost: $COST_VLM ($COST_FRACTION)"
echo "  Human-Full cost: 1"
echo "  weak transition matrix: enabled"
echo "  full transition matrix: enabled"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA"
echo "  transition variant: $ALPHA_TAG"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  output directory: $OUTPUT_DIR"
echo "  Round 0: 3 Human-Full images/class, selection seed 17, created by run.py"

python run.py \
  --dataset "$DATASET" \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --transition_matrix_smoothing_alpha "$TRANSITION_ALPHA" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  "${RESUME_ARGS[@]}"

# Both T matrices are mandatory for Ours. Validate them after completion so a
# silent fallback to plain cross-entropy cannot be mistaken for this method.
python - "$T_WEAK_PATH" "$T_FULL_PATH" "$EXPECTED_WEAK_CLASSES" "$EXPECTED_FULL_CLASSES" <<'PY'
import os
import sys

import numpy as np


weak_path, full_path = sys.argv[1:3]
expected_weak, expected_full = map(int, sys.argv[3:5])
for name, path, size in (
    ("T_weak", weak_path, expected_weak),
    ("T_full", full_path, expected_full),
):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Required {name} was not created: {path}")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (size, size):
        raise ValueError(
            f"Invalid {name} shape {matrix.shape}; expected {(size, size)}: {path}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values: {path}")
    print(f"Validated {name}: {path}, shape={matrix.shape}")
PY

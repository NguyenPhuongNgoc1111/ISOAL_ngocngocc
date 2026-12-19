#!/bin/bash
# Run one ISOAL_VLM seed with VLM-only acquisition after fixed Human-Full R0.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

VARIANT="${1:?Usage: bash experiments/isoal_vlm/run_one.sh <no_t|alpha0p0|alpha0p1> <cub200|aircraft> <seed>}"
DATASET="${2:?Usage: bash experiments/isoal_vlm/run_one.sh <no_t|alpha0p0|alpha0p1> <cub200|aircraft> <seed>}"
SEED="${3:?Usage: bash experiments/isoal_vlm/run_one.sh <no_t|alpha0p0|alpha0p1> <cub200|aircraft> <seed>}"

BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
ROUND0_REFERENCE_ROOT="${ROUND0_REFERENCE_ROOT:-$SRC_DIR/result/Ours_alpha0p0}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-genkai}"

case "$VARIANT" in
  no_t)
    RESULT_NAME="ISOAL_VLM_NoT"
    USE_T=0
    TRANSITION_ALPHA="N/A"
    ;;
  alpha0p0)
    RESULT_NAME="ISOAL_VLM_T_alpha0p0"
    USE_T=1
    TRANSITION_ALPHA="0.0"
    ;;
  alpha0p1)
    RESULT_NAME="ISOAL_VLM_T_alpha0p1"
    USE_T=1
    TRANSITION_ALPHA="0.1"
    ;;
  *)
    echo "Unsupported variant: $VARIANT" >&2
    exit 2
    ;;
esac

RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/$RESULT_NAME}"
if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
if [[ "$ROUND0_REFERENCE_ROOT" != /* ]]; then
  ROUND0_REFERENCE_ROOT="$SRC_DIR/$ROUND0_REFERENCE_ROOT"
fi

case "$DATASET" in
  cub200)
    ARTIFACT_SUFFIX="cub"
    EXPECTED_VLM_LABELS=5994
    EXPECTED_ROUND0_COUNT=600
    EXPECTED_ROUND0_SHA256="fb09139283838269ab52de3329401b1aacee593fbdd2d980e2dcb118b31c948d"
    EXPECTED_WEAK_SHA256="c703d41c0e5e0a4323994a5ea8df1fcee3e6af90e2afa37ad6134f476486bd5f"
    EXPECTED_FULL_SHA256="493d51eb72ef819e41f4a87d028a2a373f26fe90b54a837f4a62a7c831ae3a68"
    ;;
  aircraft)
    ARTIFACT_SUFFIX="air"
    EXPECTED_VLM_LABELS=6667
    EXPECTED_ROUND0_COUNT=300
    EXPECTED_ROUND0_SHA256="21c0f0a36b3daa8c42d3a3fdfe9118035fbbc4f8de04be8e8c83191018c1e414"
    EXPECTED_WEAK_SHA256="5b72b293f265c1faba55b40c2b6c14d30d03581aa8c2528c6830df10c5142a45"
    EXPECTED_FULL_SHA256="656f003ff459b7907e1814855d88bd797447232824c8992bf1770d6a795ddaaf"
    ;;
  *)
    echo "Unsupported dataset: $DATASET" >&2
    exit 2
    ;;
esac

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "ISOAL_VLM requires BUDGET=100, got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_VLM" != "0.02" ]]; then
  echo "ISOAL_VLM requires COST_VLM=0.02 (1/50), got $COST_VLM" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" ]]; then
  echo "ISOAL_VLM requires NUM_ROUNDS=6, got $NUM_ROUNDS" >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1, got $RESUME" >&2
  exit 2
fi
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "PREFLIGHT_ONLY must be 0 or 1, got $PREFLIGHT_ONLY" >&2
  exit 2
fi

OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
ROUND0_REFERENCE_PATH="$ROUND0_REFERENCE_ROOT/$DATASET/seed$SEED/round0_full_${ARTIFACT_SUFFIX}.npy"
ROUND0_OUTPUT_PATH="$OUTPUT_DIR/round0_full_${ARTIFACT_SUFFIX}.npy"
VLM_WEAK_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_weak_labels.npy"
VLM_FULL_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_full_labels.npy"

for REQUIRED_PATH in "$VLM_WEAK_PATH" "$VLM_FULL_PATH" "$ROUND0_REFERENCE_PATH"; do
  if [[ ! -s "$REQUIRED_PATH" ]]; then
    echo "Required read-only input is missing or empty: $REQUIRED_PATH" >&2
    exit 1
  fi
done

# Compute jobs do not inherit the interactive conda environment.  Activate it
# before every Python/NumPy preflight as well as before training.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
CONDA_BASE_PATH="$(conda info --base)"
source "$CONDA_BASE_PATH/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"
set +u

python - \
  "$VLM_WEAK_PATH" "$VLM_FULL_PATH" "$ROUND0_REFERENCE_PATH" \
  "$EXPECTED_VLM_LABELS" "$EXPECTED_ROUND0_COUNT" \
  "$EXPECTED_WEAK_SHA256" "$EXPECTED_FULL_SHA256" \
  "$EXPECTED_ROUND0_SHA256" <<'PY'
import hashlib
import sys

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


weak_path, full_path, round0_path = sys.argv[1:4]
expected_labels = int(sys.argv[4])
expected_round0 = int(sys.argv[5])
expected_hashes = sys.argv[6:9]

for name, path, expected_hash in (
    ("VLM-Weak", weak_path, expected_hashes[0]),
    ("VLM-Full", full_path, expected_hashes[1]),
):
    values = np.load(path, allow_pickle=True)
    actual_hash = sha256(path)
    if values.ndim != 1 or len(values) != expected_labels:
        raise ValueError(
            f"Invalid {name}: shape={values.shape}; expected ({expected_labels},)"
        )
    if actual_hash != expected_hash:
        raise ValueError(
            f"Unexpected {name} SHA256: {actual_hash}; expected {expected_hash}"
        )
    print(f"{name} input: {path}")
    print(f"{name} count: {len(values)}")
    print(f"{name} sha256: {actual_hash}")

round0 = np.load(round0_path, allow_pickle=False)
round0_hash = sha256(round0_path)
if round0.ndim != 1 or not np.issubdtype(round0.dtype, np.integer):
    raise ValueError("Round-0 reference must be a one-dimensional integer array.")
if len(round0) != expected_round0 or len(np.unique(round0)) != expected_round0:
    raise ValueError(
        f"Invalid Round-0 reference count/uniqueness: {len(round0)}; "
        f"expected {expected_round0}"
    )
if round0_hash != expected_hashes[2]:
    raise ValueError(
        f"Unexpected Round-0 SHA256: {round0_hash}; expected {expected_hashes[2]}"
    )
print(f"Round-0 reference: {round0_path}")
print(f"Round-0 count: {len(round0)}")
print(f"Round-0 sha256: {round0_hash}")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight PASS: ISOAL_VLM/$VARIANT/$DATASET/seed$SEED"
  echo "  Human-Full acquisition after Round 0: disabled"
  echo "  VLM-Weak cost: 0.02"
  echo "  VLM-Full cost: 0.02"
  echo "  transition matrices enabled: $USE_T"
  echo "  transition alpha: $TRANSITION_ALPHA"
  exit 0
fi

module load cuda

if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output: $OUTPUT_DIR" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
if [[ "$RESUME" == "1" && -s "$ROUND0_OUTPUT_PATH" ]]; then
  echo "Resume: keeping existing per-seed Round 0: $ROUND0_OUTPUT_PATH"
else
  TEMP_ROUND0="$(mktemp "$OUTPUT_DIR/.round0_full_${ARTIFACT_SUFFIX}.XXXXXX")"
  cp -- "$ROUND0_REFERENCE_PATH" "$TEMP_ROUND0"
  chmod 444 "$TEMP_ROUND0"
  mv -- "$TEMP_ROUND0" "$ROUND0_OUTPUT_PATH"
  echo "Copied fixed Round 0 into this seed output: $ROUND0_OUTPUT_PATH"
fi

ACTUAL_ROUND0_SHA256="$(sha256sum "$ROUND0_OUTPUT_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_ROUND0_SHA256" != "$EXPECTED_ROUND0_SHA256" ]]; then
  echo "Copied Round-0 hash mismatch: $ACTUAL_ROUND0_SHA256" >&2
  exit 1
fi

python - <<'PY'
import numpy as np
import torch
import sys

print(f"Python: {sys.executable}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for ISOAL_VLM.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "ISOAL_VLM protocol"
echo "  variant: $VARIANT"
echo "  dataset: $DATASET"
echo "  seed: $SEED"
echo "  Round 0: fixed Human-Full, 3 images/full class, no budget charged"
echo "  Round-0 weak head: ground-truth weak + Cross-Entropy"
echo "  Round-0 full head: ground-truth full + Cross-Entropy"
echo "  acquisition after Round 0: VLM-Weak and VLM-Full only"
echo "  Human-Full acquisition after Round 0: disabled"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  budget per acquisition round: $BUDGET"
echo "  transition matrices enabled: $USE_T"
echo "  transition alpha: $TRANSITION_ALPHA"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  output directory: $OUTPUT_DIR"

export ROUND0_REFERENCE_PATH
python experiments/isoal_vlm/run_isoal_vlm.py \
  --variant "$VARIANT" \
  --dataset "$DATASET" \
  --seed "$SEED" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_OUTPUT_PATH" \
  --budget "$BUDGET" \
  --cost_vlm "$COST_VLM" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  "${RESUME_ARGS[@]}"

python experiments/isoal_vlm/audit_run.py \
  --output_dir "$OUTPUT_DIR" \
  --dataset "$DATASET" \
  --variant "$VARIANT" \
  --num_rounds "$NUM_ROUNDS"

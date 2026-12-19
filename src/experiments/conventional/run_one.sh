#!/bin/bash
# Run one conventional active-learning strategy, dataset, and seed.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

STRATEGY="${1:?Usage: run_one.sh <strategy> <cub200|aircraft|mammal> <seed>}"
DATASET="${2:?Usage: run_one.sh <strategy> <cub200|aircraft|mammal> <seed>}"
SEED="${3:?Usage: run_one.sh <strategy> <cub200|aircraft|mammal> <seed>}"

RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Conventional}"
RSC_CONDA_ENV="${CONDA_ENV:-genkai}"
BUDGET="${BUDGET:-100}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$STRATEGY" in
  random|least_confidence|margin|entropy|coreset|badge|albl) ;;
  maxconf|max_conf|lc) STRATEGY="least_confidence" ;;
  *) echo "Unsupported strategy: $STRATEGY" >&2; exit 2 ;;
esac
case "$DATASET" in
  cub200|aircraft|mammal) ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
for value_name in RESUME PREFLIGHT_ONLY; do
  value="${!value_name}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$value_name must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/$STRATEGY/$DATASET/seed$SEED"

set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi
conda activate "$RSC_CONDA_ENV"
if type module >/dev/null 2>&1; then
  module load cuda
fi
set +u

python -m experiments.conventional.preflight \
  --strategy "$STRATEGY" \
  --dataset "$DATASET" \
  --seed "$SEED" \
  --model_backbone "$MODEL_BACKBONE" \
  --budget "$BUDGET" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR"

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  exit 0
fi

if [[ "$RESUME" == "0" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$RESUME" == "1" ]] && \
   [[ ! -s "$OUTPUT_DIR/checkpoints/latest.pt" ]] && \
   [[ ! -s "$OUTPUT_DIR/checkpoints/final_best.pt" ]]; then
  echo "Resume requested but no resumable/final checkpoint exists: $OUTPUT_DIR" >&2
  exit 1
fi

python - <<'PY'
import sys
import numpy
import torch
import torchvision
import timm

print("Python executable:", sys.executable)
print("Python:", sys.version)
print("NumPy:", numpy.__version__)
print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("timm:", timm.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required.")
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "===== Conventional AL: $STRATEGY / $DATASET / seed $SEED ====="
echo "  output: $OUTPUT_DIR"
echo "  single full head; Human-Full CE only"
echo "  B=$BUDGET, Adam lr=$LR, batch=$BATCH_SIZE, epochs=$NUM_EPOCHS"
echo "  checkpoint policy: latest.pt while running; final_best.pt after completion"

python -m experiments.conventional.run \
  --strategy "$STRATEGY" \
  --dataset "$DATASET" \
  --seed "$SEED" \
  --output_dir "$OUTPUT_DIR" \
  --model_backbone "$MODEL_BACKBONE" \
  --optimizer adam \
  --lr "$LR" \
  --weight_decay "$WEIGHT_DECAY" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --num_epochs "$NUM_EPOCHS" \
  --num_rounds "$NUM_ROUNDS" \
  --budget "$BUDGET" \
  --image_size 224 \
  --round0_samples_per_class 3 \
  --round0_selection_seed 17 \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" "$NUM_ROUNDS" "$BUDGET" <<'PY'
import csv
import sys
from pathlib import Path

import torch

output = Path(sys.argv[1])
num_rounds = int(sys.argv[2])
budget = int(sys.argv[3])
metrics = output / "round_metrics.csv"
with metrics.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if [int(row["round"]) for row in rows] != list(range(num_rounds)):
    raise ValueError(f"Incomplete round metrics: {metrics}")
round0_count = int(rows[0]["human_full_count"])
for round_id, row in enumerate(rows):
    expected = round0_count + round_id * budget
    observed = int(row["human_full_count"])
    if observed != expected:
        raise ValueError(
            f"Round {round_id}: expected {expected} Human-Full, got {observed}."
        )
    if round_id > 0 and not (output / "queries" / f"round_{round_id}.npy").is_file():
        raise FileNotFoundError(f"Missing query indices for Round {round_id}.")
final_checkpoint = output / "checkpoints" / "final_best.pt"
latest_checkpoint = output / "checkpoints" / "latest.pt"
if not final_checkpoint.is_file() or final_checkpoint.stat().st_size == 0:
    raise FileNotFoundError(f"Missing/empty final checkpoint: {final_checkpoint}")
if latest_checkpoint.exists():
    raise RuntimeError(
        f"Completed run must not retain the temporary resume checkpoint: {latest_checkpoint}"
    )
try:
    final_state = torch.load(
        final_checkpoint, map_location="cpu", weights_only=False
    )
except TypeError:
    final_state = torch.load(final_checkpoint, map_location="cpu")
if int(final_state["round"]) != num_rounds - 1:
    raise ValueError(
        f"Final checkpoint contains Round {final_state['round']}, "
        f"expected Round {num_rounds - 1}."
    )
print(f"FINAL AUDIT: PASS ({num_rounds}/{num_rounds} rounds): {output}")
PY

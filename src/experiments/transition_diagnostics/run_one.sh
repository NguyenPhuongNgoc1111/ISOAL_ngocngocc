#!/bin/bash
# Run one seed-0 transition-matrix diagnostic through recorded Round 4.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

DATASET="${1:?Usage: run_one.sh <mammal|insect_mini> <vfvw|ours> <round0|oracle_train>}"
METHOD="${2:?Usage: run_one.sh <mammal|insect_mini> <vfvw|ours> <round0|oracle_train>}"
T_SOURCE="${3:?Usage: run_one.sh <mammal|insect_mini> <vfvw|ours> <round0|oracle_train>}"

TRAIN_SEED="${TRAIN_SEED:-0}"
ROUND0_SEED="${ROUND0_SEED:-42}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-5}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
RSC_RESULT_ROOT="${RSC_RESULT_ROOT:-$SRC_DIR/result/B_100}"
CONDA_ENV="${CONDA_ENV:-genkai}"
RESUME="${RESUME:-0}"

case "$DATASET" in
  mammal)
    FULL_CLASSES=246
    WEAK_CLASSES=64
    ROUND0_COUNT=738
    ARTIFACT_SUFFIX=mammal
    export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
    export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"
    DATA_MARKER="$INAT21_MAMMAL_ROOT/PREPARED.ok"
    ;;
  insect_mini)
    FULL_CLASSES=190
    WEAK_CLASSES=17
    ROUND0_COUNT=570
    ARTIFACT_SUFFIX=insect_mini
    export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
    export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"
    DATA_MARKER="$INAT21_INSECT_MINI_ROOT/PREPARED.ok"
    ;;
  *)
    echo "DATASET must be mammal or insect_mini; got $DATASET" >&2
    exit 2
    ;;
esac

case "$METHOD" in
  vfvw) METHOD_DIR=VLM_full_VLM_weak ;;
  ours) METHOD_DIR=Ours ;;
  *)
    echo "METHOD must be vfvw or ours; got $METHOD" >&2
    exit 2
    ;;
esac

case "$T_SOURCE" in
  round0) SOURCE_TAG=round0_T_seed42 ;;
  oracle_train) SOURCE_TAG=oracle_T_round0_seed42 ;;
  *)
    echo "T_SOURCE must be round0 or oracle_train; got $T_SOURCE" >&2
    exit 2
    ;;
esac

if [[ "$TRAIN_SEED" != "0" || "$ROUND0_SEED" != "42" ]]; then
  echo "This diagnostic requires TRAIN_SEED=0 and ROUND0_SEED=42." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "This diagnostic requires BUDGET=100 and COST_VLM=0.02 (1/50)." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "5" || "$NUM_EPOCHS" != "50" ]]; then
  echo "This pilot requires NUM_ROUNDS=5 (R0-R4) and NUM_EPOCHS=50." >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1." >&2
  exit 2
fi
if [[ ! -f "$DATA_MARKER" ]]; then
  echo "Prepared dataset marker is missing: $DATA_MARKER" >&2
  exit 1
fi

OUTPUT_DIR="$RSC_RESULT_ROOT/$DATASET/$METHOD_DIR/diagnostics/$SOURCE_TAG/cost_1_50/seed0"
ROUND0_PATH="$OUTPUT_DIR/round0_full_${ARTIFACT_SUFFIX}.npy"
if [[ "$RESUME" == "0" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty diagnostic output: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$RESUME" == "1" && ! -s "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
  echo "Resume checkpoint is missing: $OUTPUT_DIR/checkpoints/latest.pt" >&2
  exit 1
fi

set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi
conda activate "$CONDA_ENV"
if type module >/dev/null 2>&1; then
  module load cuda
fi
set +u

mkdir -p "$OUTPUT_DIR"

# VF+VW needs its Round-0 file before entering the shared runner. Ours also
# receives the same pre-generated file, so both methods are bitwise aligned.
python - "$DATASET" "$ROUND0_PATH" "$ROUND0_SEED" <<'PY'
import os
import sys
from pathlib import Path

import numpy as np

from loader import split_val_per_class


dataset, output_name, seed_text = sys.argv[1:]
output = Path(output_name)
seed = int(seed_text)
if dataset == "mammal":
    from mammal import load_mammal_metadata
    metadata = load_mammal_metadata(use_vlm_labels=True)
elif dataset == "insect_mini":
    from insect_mini import load_insect_mini_metadata
    metadata = load_insect_mini_metadata(use_vlm_labels=True)
else:
    raise ValueError(dataset)

train_full = metadata[3]
idx_train, _ = split_val_per_class(train_full, n_val_per_class=2, seed=42)
al_full = train_full[idx_train]
rng = np.random.default_rng(seed)
expected = np.concatenate([
    rng.choice(np.flatnonzero(al_full == class_id), 3, replace=False)
    for class_id in np.unique(al_full)
]).astype(int, copy=False)

if output.exists():
    actual = np.load(output, allow_pickle=False)
    if not np.array_equal(actual, expected):
        raise ValueError(
            f"Existing Round-0 file is not the exact seed-{seed} selection: {output}"
        )
    print(f"Validated existing Round-0 seed {seed}: {output}")
else:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, expected)
    os.replace(temporary, output)
    print(f"Created Round-0 seed {seed}: {output}")
print(f"Round-0 samples: {len(expected)}; classes: {len(np.unique(al_full))}")
PY

RESUME_ARGS=()
[[ "$RESUME" == "1" ]] && RESUME_ARGS+=(--resume)

echo "===== TRANSITION DIAGNOSTIC ====="
echo "dataset: $DATASET"
echo "method: $METHOD_DIR"
echo "training seed: $TRAIN_SEED"
echo "Round-0 selection seed: $ROUND0_SEED"
echo "transition source: $T_SOURCE"
echo "transition alpha: 0.0"
echo "budget: $BUDGET; VLM cost: $COST_VLM"
echo "recorded rounds: $NUM_ROUNDS (R0-R4)"
echo "output: $OUTPUT_DIR"

if [[ "$METHOD" == "ours" ]]; then
  python run.py \
    --dataset "$DATASET" \
    --seed "$TRAIN_SEED" \
    --round0_selection_seed "$ROUND0_SEED" \
    --round0_full_path "$ROUND0_PATH" \
    --transition_matrix_source "$T_SOURCE" \
    --transition_matrix_smoothing_alpha 0.0 \
    --budget "$BUDGET" \
    --cost_weak "$COST_VLM" \
    --num_rounds "$NUM_ROUNDS" \
    --num_epochs "$NUM_EPOCHS" \
    --model_backbone vit_b_16 \
    --optimizer adam \
    --lr 3e-05 \
    --batch_size 32 \
    --num_workers 4 \
    --output_dir "$OUTPUT_DIR" \
    --ai_full_to_weak_mode none \
    "${RESUME_ARGS[@]}"
else
  VF_RUNNER=experiments/isoal_vlm/run_isoal_vlm.py
  [[ "$DATASET" == "insect_mini" ]] && \
    VF_RUNNER=experiments/isoal_vlm/run_isoal_vlm_insect.py
  python "$VF_RUNNER" \
    --variant alpha0p0 \
    --dataset "$DATASET" \
    --seed "$TRAIN_SEED" \
    --round0_selection_seed "$ROUND0_SEED" \
    --round0_full_path "$ROUND0_PATH" \
    --transition_matrix_source "$T_SOURCE" \
    --budget "$BUDGET" \
    --cost_vlm "$COST_VLM" \
    --num_rounds "$NUM_ROUNDS" \
    --num_epochs "$NUM_EPOCHS" \
    --model_backbone vit_b_16 \
    --optimizer adam \
    --lr 3e-05 \
    --batch_size 32 \
    --num_workers 4 \
    --output_dir "$OUTPUT_DIR" \
    "${RESUME_ARGS[@]}"
fi

python - \
  "$OUTPUT_DIR" "$METHOD" "$DATASET" "$T_SOURCE" \
  "$ROUND0_SEED" "$NUM_ROUNDS" "$ROUND0_COUNT" \
  "$WEAK_CLASSES" "$FULL_CLASSES" <<'PY'
import csv
import json
import sys
from pathlib import Path

import numpy as np


(
    output_text, method, dataset, source, round0_seed_text,
    num_rounds_text, round0_count_text, weak_classes_text, full_classes_text,
) = sys.argv[1:]
output = Path(output_text)
round0_seed = int(round0_seed_text)
num_rounds = int(num_rounds_text)
round0_count = int(round0_count_text)
weak_classes = int(weak_classes_text)
full_classes = int(full_classes_text)

with (output / "round_metrics.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
actual_rounds = [int(row["round"]) for row in rows]
if actual_rounds != list(range(num_rounds)):
    raise ValueError(
        f"Incomplete diagnostic metrics: {actual_rounds}; "
        f"expected {list(range(num_rounds))}."
    )
if int(rows[0]["human_full_count"]) != round0_count:
    raise ValueError(f"Unexpected Round-0 Human-Full count: {rows[0]}")
if int(rows[0]["weak_count"]) or int(rows[0]["vlm_full_count"]):
    raise ValueError(f"Round 0 unexpectedly contains VLM acquisitions: {rows[0]}")

manifest = json.loads((output / "run_manifest.json").read_text())
if method == "ours":
    args = manifest["args"]
    actual_source = args["transition_matrix_source"]
    actual_seed = int(args["round0_selection_seed"])
    actual_num_rounds = int(args["num_rounds"])
else:
    actual_source = manifest["transition_matrices"]["source"]
    actual_seed = int(manifest["round0"]["selection_seed"])
    actual_num_rounds = int(manifest["recorded_rounds"])
if actual_source != source or actual_seed != round0_seed:
    raise ValueError(
        f"Manifest protocol mismatch: source={actual_source}, seed={actual_seed}."
    )
if actual_num_rounds != num_rounds:
    raise ValueError(f"Manifest round count mismatch: {actual_num_rounds}")

suffix = "mammal" if dataset == "mammal" else "insect_mini"
for name, path, shape in (
    ("T_weak", output / f"transition_matrix_round0_{suffix}.npy",
     (weak_classes, weak_classes)),
    ("T_full", output / f"transition_matrix_full_round0_{suffix}.npy",
     (full_classes, full_classes)),
):
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid {name}: shape={matrix.shape}, path={path}")

print("TRANSITION DIAGNOSTIC AUDIT: PASS")
print(f"Final recorded round: R{num_rounds - 1}")
print(f"Final test accuracy: {float(rows[-1]['test_accuracy']):.2f}%")
PY

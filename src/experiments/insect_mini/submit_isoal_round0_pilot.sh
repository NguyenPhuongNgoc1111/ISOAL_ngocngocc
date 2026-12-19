#!/bin/bash
# Prepare or submit the isolated ISOAL Insect-mini seed-0 Round-0 pilot.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL/insect_mini/pilot_round0}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-c-batch}"
ELAPSE="${ELAPSE:-12:00:00}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS=1
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED=0

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "c-batch" ]]; then
  echo "The isolated Insect-mini pilot must use c-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "12:00:00" ]]; then
  echo "The isolated Insect-mini pilot requires ELAPSE=12:00:00" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/seed$SEED"
CONTROL_DIR="$RESULT_ROOT/control"
JOB_PATH="$CONTROL_DIR/isoal_insect_mini_seed0_round0_pilot.sh"
LOG_PATH="$CONTROL_DIR/isoal_insect_mini_seed0_round0_pilot.out"
TEMP_JOB="$JOB_PATH.tmp.$$"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" \
COST_HUMAN_WEAK="$COST_HUMAN_WEAK" \
NUM_ROUNDS="$NUM_ROUNDS" \
NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" \
OPTIMIZER="$OPTIMIZER" \
LR="$LR" \
BATCH_SIZE="$BATCH_SIZE" \
NUM_WORKERS="$NUM_WORKERS" \
PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/isoal_round0_run_one.sh" "$SEED"

if [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing fresh pilot because output exists: $OUTPUT_DIR" >&2
  exit 1
fi

mkdir -p "$CONTROL_DIR"
cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N isoal_ins_r0
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_HUMAN_WEAK="${COST_HUMAN_WEAK}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export OPTIMIZER="${OPTIMIZER}"
export LR="${LR}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export PREFLIGHT_ONLY=0
bash experiments/insect_mini/isoal_round0_run_one.sh "${SEED}"
EOF
chmod +x "$TEMP_JOB"

if [[ -e "$JOB_PATH" ]]; then
  if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
    rm -f "$TEMP_JOB"
    echo "Reusing unchanged job: $JOB_PATH"
  else
    rm -f "$TEMP_JOB"
    echo "Refusing to replace changed pilot job record: $JOB_PATH" >&2
    exit 1
  fi
else
  mv "$TEMP_JOB" "$JOB_PATH"
  echo "Created job: $JOB_PATH"
fi

echo "ISOAL Insect-mini isolated Round-0 pilot plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  dataset: insect_mini"
echo "  seed: $SEED"
echo "  recorded rounds: 1 (Round 0 only)"
echo "  Round 0: 570 Human-Full (3/family), selection seed 17"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  VLM labels: disabled"
echo "  transition matrices: disabled"
echo "  model: $MODEL_BACKBONE, $OPTIMIZER, lr=$LR"
echo "  batch size: $BATCH_SIZE, epochs: $NUM_EPOCHS"
echo "  isolated output: $OUTPUT_DIR"
echo "  PJM log: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting: $JOB_PATH"
  pjsub "$JOB_PATH"
else
  echo "Dry run only. Review the generated job; no job was submitted."
fi

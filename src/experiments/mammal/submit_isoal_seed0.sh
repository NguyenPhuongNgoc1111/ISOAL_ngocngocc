#!/bin/bash
# Prepare or submit the single Mammal ISOAL seed-0 PJM job.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
SEED=0

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" ]]; then
  echo "The official Mammal training job must use b-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "120:00:00" ]]; then
  echo "The official Mammal training job requires ELAPSE=120:00:00, got $ELAPSE" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/mammal/seed$SEED"
CONTROL_DIR="$RESULT_ROOT/mammal/control"
JOB_PATH="$CONTROL_DIR/isoal_mammal_seed0.sh"
LOG_PATH="$CONTROL_DIR/isoal_mammal_seed0.out"
TEMP_JOB="$JOB_PATH.tmp.$$"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" \
COST_HUMAN_WEAK="$COST_HUMAN_WEAK" \
NUM_ROUNDS="$NUM_ROUNDS" \
NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" \
LR="$LR" \
RESUME=0 \
PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/isoal_run_one.sh" "$SEED"

if [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing fresh submission because output exists: $OUTPUT_DIR" >&2
  exit 1
fi

mkdir -p "$CONTROL_DIR"
cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N isoal_mam0
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_HUMAN_WEAK="${COST_HUMAN_WEAK}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME=0
export PREFLIGHT_ONLY=0
bash experiments/mammal/isoal_run_one.sh "${SEED}"
EOF
chmod +x "$TEMP_JOB"

if [[ -e "$JOB_PATH" ]]; then
  if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
    rm -f "$TEMP_JOB"
    echo "Reusing unchanged job: $JOB_PATH"
  else
    rm -f "$TEMP_JOB"
    echo "Refusing to replace changed job record: $JOB_PATH" >&2
    exit 1
  fi
else
  mv "$TEMP_JOB" "$JOB_PATH"
  echo "Created job: $JOB_PATH"
fi

echo "ISOAL Mammal seed-0 plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  budget: $BUDGET"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  Human-Full cost: 1"
echo "  VLM labels: disabled"
echo "  transition matrices: disabled"
echo "  Round 0: 738 Human-Full, created inside seed0 at runtime"
echo "  output: $OUTPUT_DIR"
echo "  PJM log: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting: $JOB_PATH"
  pjsub "$JOB_PATH"
else
  echo "Dry run only. Review the generated job, then rerun with SUBMIT=1."
fi

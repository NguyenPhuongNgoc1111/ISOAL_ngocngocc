#!/bin/bash
# Prepare or submit one Mammal ISOAL bulk containing seed 1 and seed 2.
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
SEED_VALUES=(1 2)
BULK_RANGE="0-1"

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
if [[ "$BUDGET" != "100" ]]; then
  echo "The official Mammal ISOAL protocol requires BUDGET=100, got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_HUMAN_WEAK" != "0.1" ]]; then
  echo "The official Mammal ISOAL protocol requires COST_HUMAN_WEAK=0.1, got $COST_HUMAN_WEAK" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
CONTROL_DIR="$RESULT_ROOT/mammal/control"
JOB_PATH="$CONTROL_DIR/isoal_mammal_seeds12_bulk.sh"
LOG_PATH="$CONTROL_DIR/isoal_mammal_seeds12_bulk_%b.out"
TEMP_JOB="$JOB_PATH.tmp.$$"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

# Read-only preflight using the first seed. Round 0 is not created here.
RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" \
COST_HUMAN_WEAK="$COST_HUMAN_WEAK" \
NUM_ROUNDS="$NUM_ROUNDS" \
NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" \
LR="$LR" \
RESUME=0 \
PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/isoal_run_one.sh" "${SEED_VALUES[0]}"

for seed in "${SEED_VALUES[@]}"; do
  output_dir="$RESULT_ROOT/mammal/seed$seed"
  if [[ -d "$output_dir" ]] && \
     [[ -n "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing fresh submission because output exists: $output_dir" >&2
    exit 1
  fi
done

mkdir -p "$CONTROL_DIR"
cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N isoal_mam12
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
SEEDS=(${SEED_VALUES[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEEDS[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEEDS[*]}" >&2
  exit 2
fi
SEED="\${SEEDS[\$BULK_INDEX]}"

echo "===== ISOAL Mammal: seed \$SEED, bulk index \$BULK_INDEX ====="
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
bash experiments/mammal/isoal_run_one.sh "\$SEED"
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
  echo "Created bulk job: $JOB_PATH"
fi

echo "ISOAL Mammal seeds 1-2 bulk plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  bulk range: $BULK_RANGE"
echo "  bulk-to-seed mapping: [0]=1, [1]=2"
echo "  budget: $BUDGET"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  Human-Full cost: 1"
echo "  VLM labels: disabled"
echo "  transition matrices: disabled"
echo "  Round 0: 738 Human-Full per seed, selection seed 17, created at runtime"
echo "  outputs: $RESULT_ROOT/mammal/seed1 and seed2"
echo "  PJM logs: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
  pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
else
  echo "Dry run only. Review the generated job, then rerun with SUBMIT=1."
fi

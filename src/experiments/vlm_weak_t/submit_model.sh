#!/bin/bash
# Create or submit one PJM bulk per dataset; each bulk element runs one seed.
# Initial run:
#   SUBMIT=0 DATASETS="cub200 aircraft" bash experiments/vlm_weak_t/submit_model.sh
# Retry one failed element (example: cub200 seed index 1):
#   RETRY_INDEX=1 DATASETS=cub200 SUBMIT=1 bash experiments/vlm_weak_t/submit_model.sh
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
DATASETS="${DATASETS:-cub200}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RETRY_INDEX="${RETRY_INDEX:-}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"
BUDGET="${BUDGET:-100}"
COST_VLM_WEAK="${COST_VLM_WEAK:-0.02}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"

case "$TRANSITION_ALPHA" in
  0.1)
    ALPHA_TAG="alpha0p1"
    JOB_PREFIX="vwt01"
    ;;
  0.0)
    ALPHA_TAG="alpha0p0"
    JOB_PREFIX="vwt00"
    ;;
  *)
    echo "TRANSITION_ALPHA must be exactly 0.1 or 0.0, got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_Weak_T_${ALPHA_TAG}}"

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$COST_VLM_WEAK" != "0.02" ]]; then
  echo "This protocol requires COST_VLM_WEAK=0.02 (1/50), got $COST_VLM_WEAK" >&2
  exit 2
fi

read -r -a DATASET_ARRAY <<< "$DATASETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#DATASET_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one dataset and one seed are required." >&2
  exit 2
fi

for DATASET in "${DATASET_ARRAY[@]}"; do
  case "$DATASET" in
    cub200|aircraft) ;;
    *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
  esac
done

declare -A SEEDS_SEEN=()
for SEED in "${SEED_ARRAY[@]}"; do
  if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: $SEED" >&2
    exit 2
  fi
  if [[ -n "${SEEDS_SEEN[$SEED]+x}" ]]; then
    echo "Duplicate seed is not allowed: $SEED" >&2
    exit 2
  fi
  SEEDS_SEEN[$SEED]=1
done

if [[ -n "$RETRY_INDEX" ]]; then
  if [[ ! "$RETRY_INDEX" =~ ^[0-9]+$ ]] || (( RETRY_INDEX >= ${#SEED_ARRAY[@]} )); then
    echo "RETRY_INDEX must be within 0-$((${#SEED_ARRAY[@]} - 1)): $RETRY_INDEX" >&2
    exit 2
  fi
  if (( ${#DATASET_ARRAY[@]} != 1 )); then
    echo "A retry must name exactly one dataset, for example DATASETS=cub200." >&2
    exit 2
  fi
  RUN_MODE="retry"
else
  RUN_MODE="bulk"
fi
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

# Only validate the external VLM-Weak input. Each job creates its own Round 0
# and weak transition matrix after it starts.
for DATASET in "${DATASET_ARRAY[@]}"; do
  if [[ "$RUN_MODE" == "retry" ]]; then
    PREFLIGHT_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
    PREFLIGHT_RESUME=1
  else
    PREFLIGHT_SEED="${SEED_ARRAY[0]}"
    PREFLIGHT_RESUME=0
  fi
  RESULT_ROOT="$RESULT_ROOT" RESUME="$PREFLIGHT_RESUME" PREFLIGHT_ONLY=1 \
    COST_VLM_WEAK="$COST_VLM_WEAK" TRANSITION_ALPHA="$TRANSITION_ALPHA" \
    bash "$EXPERIMENT_DIR/run_one.sh" "$DATASET" "$PREFLIGHT_SEED"
done

if [[ "$RUN_MODE" == "bulk" ]]; then
  for DATASET in "${DATASET_ARRAY[@]}"; do
    for SEED in "${SEED_ARRAY[@]}"; do
      OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
      if [[ -d "$OUTPUT_DIR" ]] && \
         [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Refusing a fresh bulk because output already exists: $OUTPUT_DIR" >&2
        exit 1
      fi
    done
  done
fi

JOB_PATHS=()
for DATASET in "${DATASET_ARRAY[@]}"; do
  CONTROL_DIR="$RESULT_ROOT/$DATASET/control"
  case "$DATASET" in
    cub200) JOB_DATASET_TAG="cub" ;;
    aircraft) JOB_DATASET_TAG="air" ;;
  esac
  if [[ "$RUN_MODE" == "retry" ]]; then
    FIXED_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
    JOB_STEM="vlm_weak_t_${ALPHA_TAG}_${DATASET}_seed${FIXED_SEED}_retry"
    JOB_NAME="${JOB_PREFIX}_${JOB_DATASET_TAG}_r${FIXED_SEED}"
    LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
    RESUME_VALUE=1
  else
    JOB_STEM="vlm_weak_t_${ALPHA_TAG}_${DATASET}_seeds_bulk"
    JOB_NAME="${JOB_PREFIX}_${JOB_DATASET_TAG}"
    LOG_PATH="$CONTROL_DIR/${JOB_STEM}_%b.out"
    RESUME_VALUE=0
  fi
  JOB_PATH="$CONTROL_DIR/${JOB_STEM}.sh"
  TEMP_JOB="$JOB_PATH.tmp.$$"
  mkdir -p "$CONTROL_DIR"

  cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N ${JOB_NAME}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
EOF
  if [[ "$RUN_MODE" == "retry" ]]; then
    cat >> "$TEMP_JOB" <<EOF
SEED="${FIXED_SEED}"
echo "===== VLM-Weak/T retry: ${DATASET}, seed \$SEED ====="
EOF
  else
    cat >> "$TEMP_JOB" <<EOF
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"
echo "===== VLM-Weak/T: ${DATASET}, seed \$SEED, bulk index \$BULK_INDEX ====="
EOF
  fi

  cat >> "$TEMP_JOB" <<EOF
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM_WEAK="${COST_VLM_WEAK}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME="${RESUME_VALUE}"
bash experiments/vlm_weak_t/run_one.sh "${DATASET}" "\$SEED"
EOF
  chmod +x "$TEMP_JOB"

  if [[ -e "$JOB_PATH" ]]; then
    if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
      rm -f "$TEMP_JOB"
      echo "Reusing unchanged job: $JOB_PATH"
    else
      rm -f "$TEMP_JOB"
      echo "Refusing to replace a job whose settings changed: $JOB_PATH" >&2
      echo "Use a new RESULT_ROOT to preserve the prepared configuration." >&2
      exit 1
    fi
  else
    mv "$TEMP_JOB" "$JOB_PATH"
    echo "Created job: $JOB_PATH"
  fi

  echo "PJM logs: $LOG_PATH"
  JOB_PATHS+=("$JOB_PATH")
done

echo "VLM-Weak/T bulk plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  datasets: $DATASETS"
echo "  seeds: $SEEDS"
echo "  mode: $RUN_MODE"
if [[ "$RUN_MODE" == "bulk" ]]; then
  echo "  bulk range: $BULK_RANGE"
else
  echo "  retry seed: ${SEED_ARRAY[$RETRY_INDEX]}"
fi
echo "  budget: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM_WEAK"
echo "  Human-Full cost: 1"
echo "  VLM-Full: disabled"
echo "  weak transition matrix: enabled"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA"
echo "  transition variant: $ALPHA_TAG"
echo "  result root: $RESULT_ROOT"
echo "  Round 0 and T: created by run.py inside each seed output directory"
echo "Prepared ${#JOB_PATHS[@]} job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for JOB_PATH in "${JOB_PATHS[@]}"; do
    if [[ "$RUN_MODE" == "bulk" ]]; then
      echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
      pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
    else
      echo "Submitting one retry job: $JOB_PATH"
      pjsub "$JOB_PATH"
    fi
  done
else
  echo "Dry run only. Review the generated files, then rerun with SUBMIT=1 and identical settings."
fi

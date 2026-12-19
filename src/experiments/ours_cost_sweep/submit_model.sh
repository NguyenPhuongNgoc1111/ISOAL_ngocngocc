#!/bin/bash
# Submit one PJM bulk per dataset for one Ours alpha/cost variant.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
DATASETS="${DATASETS:-cub200}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RETRY_INDEX="${RETRY_INDEX:-}"
FRESH_INDEX="${FRESH_INDEX:-}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:?Set COST_VLM to 0.05 (1/20) or 0.01 (1/100)}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"

case "$TRANSITION_ALPHA" in
  0.0)
    ALPHA_TAG="alpha0p0"
    JOB_PREFIX="o"
    ;;
  0.1)
    ALPHA_TAG="alpha0p1"
    JOB_PREFIX="o1c"
    ;;
  *)
    echo "TRANSITION_ALPHA must be exactly 0.0 or 0.1, got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac

case "$COST_VLM" in
  0.05)
    COST_TAG="cost1over20"
    JOB_COST_TAG="20"
    ;;
  0.01)
    COST_TAG="cost1over100"
    JOB_COST_TAG="100"
    ;;
  *)
    echo "COST_VLM must be exactly 0.05 (1/20) or 0.01 (1/100), got $COST_VLM" >&2
    exit 2
    ;;
esac

RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours_${ALPHA_TAG}_${COST_TAG}}"
if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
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

if [[ -n "$RETRY_INDEX" && -n "$FRESH_INDEX" ]]; then
  echo "RETRY_INDEX and FRESH_INDEX are mutually exclusive." >&2
  exit 2
fi

SELECTED_INDEX="${RETRY_INDEX:-$FRESH_INDEX}"
if [[ -n "$SELECTED_INDEX" ]]; then
  if [[ ! "$SELECTED_INDEX" =~ ^[0-9]+$ ]] || (( SELECTED_INDEX >= ${#SEED_ARRAY[@]} )); then
    echo "The selected index must be within 0-$((${#SEED_ARRAY[@]} - 1)): $SELECTED_INDEX" >&2
    exit 2
  fi
  if (( ${#DATASET_ARRAY[@]} != 1 )); then
    echo "A single-seed submission must name exactly one dataset, for example DATASETS=cub200." >&2
    exit 2
  fi
  if [[ -n "$RETRY_INDEX" ]]; then
    RUN_MODE="retry"
  else
    RUN_MODE="fresh_single"
  fi
else
  RUN_MODE="bulk"
fi
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

# Preflight only shared read-only VLM inputs. Round 0 is not created here.
for DATASET in "${DATASET_ARRAY[@]}"; do
  if [[ "$RUN_MODE" == "retry" ]]; then
    PREFLIGHT_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
    PREFLIGHT_RESUME=1
  elif [[ "$RUN_MODE" == "fresh_single" ]]; then
    PREFLIGHT_SEED="${SEED_ARRAY[$FRESH_INDEX]}"
    PREFLIGHT_RESUME=0
  else
    PREFLIGHT_SEED="${SEED_ARRAY[0]}"
    PREFLIGHT_RESUME=0
  fi
  RESULT_ROOT="$RESULT_ROOT" RESUME="$PREFLIGHT_RESUME" PREFLIGHT_ONLY=1 \
    COST_VLM="$COST_VLM" TRANSITION_ALPHA="$TRANSITION_ALPHA" \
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
    JOB_STEM="ours_${ALPHA_TAG}_${COST_TAG}_${DATASET}_seed${FIXED_SEED}_retry"
    JOB_NAME="${JOB_PREFIX}${JOB_COST_TAG}_${JOB_DATASET_TAG}_r${FIXED_SEED}"
    LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
    RESUME_VALUE=1
  elif [[ "$RUN_MODE" == "fresh_single" ]]; then
    FIXED_SEED="${SEED_ARRAY[$FRESH_INDEX]}"
    JOB_STEM="ours_${ALPHA_TAG}_${COST_TAG}_${DATASET}_seed${FIXED_SEED}_fresh"
    JOB_NAME="${JOB_PREFIX}${JOB_COST_TAG}_${JOB_DATASET_TAG}_f${FIXED_SEED}"
    LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
    RESUME_VALUE=0
  else
    JOB_STEM="ours_${ALPHA_TAG}_${COST_TAG}_${DATASET}_seeds_bulk"
    JOB_NAME="${JOB_PREFIX}${JOB_COST_TAG}_${JOB_DATASET_TAG}"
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
echo "===== Ours/${ALPHA_TAG}/${COST_TAG} retry: ${DATASET}, seed \$SEED ====="
EOF
  elif [[ "$RUN_MODE" == "fresh_single" ]]; then
    cat >> "$TEMP_JOB" <<EOF
SEED="${FIXED_SEED}"
echo "===== Ours/${ALPHA_TAG}/${COST_TAG} fresh single: ${DATASET}, seed \$SEED ====="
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
echo "===== Ours/${ALPHA_TAG}/${COST_TAG}: ${DATASET}, seed \$SEED, bulk index \$BULK_INDEX ====="
EOF
  fi

  cat >> "$TEMP_JOB" <<EOF
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME="${RESUME_VALUE}"
bash experiments/ours_cost_sweep/run_one.sh "${DATASET}" "\$SEED"
EOF

  chmod +x "$TEMP_JOB"

  if [[ -e "$JOB_PATH" ]]; then
    if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
      rm -f "$TEMP_JOB"
      echo "Reusing unchanged job: $JOB_PATH"
    else
      rm -f "$TEMP_JOB"
      echo "Refusing to replace a job whose settings changed: $JOB_PATH" >&2
      echo "Use the cost-specific RESULT_ROOT to preserve prepared settings." >&2
      exit 1
    fi
  else
    mv "$TEMP_JOB" "$JOB_PATH"
    echo "Created job: $JOB_PATH"
  fi

  echo "PJM logs: $LOG_PATH"
  JOB_PATHS+=("$JOB_PATH")
done

echo "Ours transition-alpha/VLM-cost bulk plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  datasets: $DATASETS"
echo "  seeds: $SEEDS"
echo "  mode: $RUN_MODE"
if [[ "$RUN_MODE" == "bulk" ]]; then
  echo "  bulk range: $BULK_RANGE"
elif [[ "$RUN_MODE" == "fresh_single" ]]; then
  echo "  fresh seed: ${SEED_ARRAY[$FRESH_INDEX]}"
else
  echo "  retry seed: ${SEED_ARRAY[$RETRY_INDEX]}"
fi
echo "  budget: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM"
echo "  VLM-Full cost: $COST_VLM"
echo "  Human-Full cost: 1"
echo "  VLM-Weak: enabled with T_weak"
echo "  VLM-Full: enabled with T_full"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA (both matrices)"
echo "  transition variant: $ALPHA_TAG"
echo "  result root: $RESULT_ROOT"
echo "  Round 0: 3 Human-Full images/class, selection seed 17, created per seed by run.py"
echo "Prepared ${#JOB_PATHS[@]} job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for JOB_PATH in "${JOB_PATHS[@]}"; do
    if [[ "$RUN_MODE" == "bulk" ]]; then
      echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
      pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
    else
      echo "Submitting one $RUN_MODE job: $JOB_PATH"
      pjsub "$JOB_PATH"
    fi
  done
else
  echo "Dry run only. Review the generated files, then rerun with SUBMIT=1 and identical settings."
fi

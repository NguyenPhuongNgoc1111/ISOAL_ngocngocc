#!/bin/bash
# Prepare/submit one three-seed PJM bulk per ISOAL_VLM variant and dataset.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

VARIANTS="${VARIANTS:-no_t alpha0p0 alpha0p1}"
DATASETS="${DATASETS:-cub200 aircraft}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RETRY_INDEX="${RETRY_INDEX:-}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
ROUND0_REFERENCE_ROOT="${ROUND0_REFERENCE_ROOT:-$SRC_DIR/result/Ours_alpha0p0}"
RESULT_PARENT="${RESULT_PARENT:-$SRC_DIR/result}"

if [[ "$RESULT_PARENT" != /* ]]; then
  RESULT_PARENT="$SRC_DIR/$RESULT_PARENT"
fi
if [[ "$ROUND0_REFERENCE_ROOT" != /* ]]; then
  ROUND0_REFERENCE_ROOT="$SRC_DIR/$ROUND0_REFERENCE_ROOT"
fi

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1, got $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" ]]; then
  echo "This experiment is fixed to RSCGRP=b-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "120:00:00" ]]; then
  echo "This experiment is fixed to ELAPSE=120:00:00, got $ELAPSE" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" || "$NUM_ROUNDS" != "6" ]]; then
  echo "Required protocol: BUDGET=100, COST_VLM=0.02, NUM_ROUNDS=6" >&2
  exit 2
fi

read -r -a VARIANT_ARRAY <<< "$VARIANTS"
read -r -a DATASET_ARRAY <<< "$DATASETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#VARIANT_ARRAY[@]} == 0 || ${#DATASET_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one variant, dataset, and seed are required." >&2
  exit 2
fi

declare -A VARIANTS_SEEN=()
for VARIANT in "${VARIANT_ARRAY[@]}"; do
  case "$VARIANT" in
    no_t|alpha0p0|alpha0p1) ;;
    *) echo "Unsupported variant: $VARIANT" >&2; exit 2 ;;
  esac
  if [[ -n "${VARIANTS_SEEN[$VARIANT]+x}" ]]; then
    echo "Duplicate variant: $VARIANT" >&2
    exit 2
  fi
  VARIANTS_SEEN[$VARIANT]=1
done

declare -A DATASETS_SEEN=()
for DATASET in "${DATASET_ARRAY[@]}"; do
  case "$DATASET" in
    cub200|aircraft) ;;
    *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
  esac
  if [[ -n "${DATASETS_SEEN[$DATASET]+x}" ]]; then
    echo "Duplicate dataset: $DATASET" >&2
    exit 2
  fi
  DATASETS_SEEN[$DATASET]=1
done

declare -A SEEDS_SEEN=()
for SEED in "${SEED_ARRAY[@]}"; do
  if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: $SEED" >&2
    exit 2
  fi
  if [[ -n "${SEEDS_SEEN[$SEED]+x}" ]]; then
    echo "Duplicate seed: $SEED" >&2
    exit 2
  fi
  SEEDS_SEEN[$SEED]=1
done

if [[ -n "$RETRY_INDEX" ]]; then
  if [[ ! "$RETRY_INDEX" =~ ^[0-9]+$ ]] || (( RETRY_INDEX >= ${#SEED_ARRAY[@]} )); then
    echo "RETRY_INDEX must be within 0-$((${#SEED_ARRAY[@]} - 1))" >&2
    exit 2
  fi
  if (( ${#VARIANT_ARRAY[@]} != 1 || ${#DATASET_ARRAY[@]} != 1 )); then
    echo "Retry requires exactly one VARIANT and one DATASET." >&2
    exit 2
  fi
  RUN_MODE="retry"
else
  RUN_MODE="bulk"
fi
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

result_name() {
  case "$1" in
    no_t) echo "ISOAL_VLM_NoT" ;;
    alpha0p0) echo "ISOAL_VLM_T_alpha0p0" ;;
    alpha0p1) echo "ISOAL_VLM_T_alpha0p1" ;;
  esac
}

job_prefix() {
  case "$1" in
    no_t) echo "ivn" ;;
    alpha0p0) echo "ivt00" ;;
    alpha0p1) echo "ivt01" ;;
  esac
}

# Validate every read-only Round-0 source seed and both central VLM files.
# PREFLIGHT_ONLY never creates any result/ISOAL_VLM_* seed output.
PREFLIGHT_VARIANT="${VARIANT_ARRAY[0]}"
PREFLIGHT_RESULT_ROOT="$RESULT_PARENT/$(result_name "$PREFLIGHT_VARIANT")"
for DATASET in "${DATASET_ARRAY[@]}"; do
  for SEED in "${SEED_ARRAY[@]}"; do
    RESULT_ROOT="$PREFLIGHT_RESULT_ROOT" \
    ROUND0_REFERENCE_ROOT="$ROUND0_REFERENCE_ROOT" \
    PREFLIGHT_ONLY=1 RESUME=0 BUDGET="$BUDGET" COST_VLM="$COST_VLM" \
    NUM_ROUNDS="$NUM_ROUNDS" \
      bash "$EXPERIMENT_DIR/run_one.sh" "$PREFLIGHT_VARIANT" "$DATASET" "$SEED"
  done
done

if [[ "$RUN_MODE" == "bulk" ]]; then
  for VARIANT in "${VARIANT_ARRAY[@]}"; do
    RESULT_ROOT="$RESULT_PARENT/$(result_name "$VARIANT")"
    for DATASET in "${DATASET_ARRAY[@]}"; do
      for SEED in "${SEED_ARRAY[@]}"; do
        OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
        if [[ -d "$OUTPUT_DIR" ]] && \
           [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
          echo "Refusing fresh bulk because output exists: $OUTPUT_DIR" >&2
          exit 1
        fi
      done
    done
  done
fi

JOB_PATHS=()
for VARIANT in "${VARIANT_ARRAY[@]}"; do
  RESULT_NAME="$(result_name "$VARIANT")"
  RESULT_ROOT="$RESULT_PARENT/$RESULT_NAME"
  JOB_PREFIX="$(job_prefix "$VARIANT")"

  for DATASET in "${DATASET_ARRAY[@]}"; do
    CONTROL_DIR="$RESULT_ROOT/$DATASET/control"
    if [[ "$DATASET" == "cub200" ]]; then
      DATASET_TAG="cub"
    else
      DATASET_TAG="air"
    fi

    if [[ "$RUN_MODE" == "retry" ]]; then
      FIXED_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
      JOB_STEM="isoal_vlm_${VARIANT}_${DATASET}_seed${FIXED_SEED}_retry"
      JOB_NAME="${JOB_PREFIX}_${DATASET_TAG}_r${FIXED_SEED}"
      LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
      RESUME_VALUE=1
    else
      JOB_STEM="isoal_vlm_${VARIANT}_${DATASET}_seeds_bulk"
      JOB_NAME="${JOB_PREFIX}_${DATASET_TAG}"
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
echo "===== ISOAL_VLM/${VARIANT} retry: ${DATASET}, seed \$SEED ====="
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
echo "===== ISOAL_VLM/${VARIANT}: ${DATASET}, seed \$SEED, bulk index \$BULK_INDEX ====="
EOF
    fi

    cat >> "$TEMP_JOB" <<EOF
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export ROUND0_REFERENCE_ROOT="${ROUND0_REFERENCE_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME="${RESUME_VALUE}"
bash experiments/isoal_vlm/run_one.sh "${VARIANT}" "${DATASET}" "\$SEED"
EOF
    chmod +x "$TEMP_JOB"

    if [[ -e "$JOB_PATH" ]]; then
      if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
        rm -f "$TEMP_JOB"
        echo "Reusing unchanged job: $JOB_PATH"
      else
        rm -f "$TEMP_JOB"
        echo "Refusing to replace a prepared job whose settings changed: $JOB_PATH" >&2
        exit 1
      fi
    else
      mv "$TEMP_JOB" "$JOB_PATH"
      echo "Created job: $JOB_PATH"
    fi
    echo "PJM logs: $LOG_PATH"
    JOB_PATHS+=("$JOB_PATH")
  done
done

echo "ISOAL_VLM job plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  variants: $VARIANTS"
echo "  datasets: $DATASETS"
echo "  seeds: $SEEDS"
echo "  mode: $RUN_MODE"
if [[ "$RUN_MODE" == "bulk" ]]; then
  echo "  bulk range: $BULK_RANGE"
else
  echo "  retry seed: ${SEED_ARRAY[$RETRY_INDEX]}"
fi
echo "  budget per acquisition round: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  Round 0: copied per seed from $ROUND0_REFERENCE_ROOT when compute starts"
echo "  Round 0 loss: CE on both GT heads"
echo "  Human-Full acquisition after Round 0: disabled"
echo "  variants: NoT=CE/CE; alpha0p0 and alpha0p1=FC/FC"
echo "Prepared ${#JOB_PATHS[@]} PJM job(s)."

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
  echo "Dry run only. Review all generated jobs, then rerun with SUBMIT=1."
fi

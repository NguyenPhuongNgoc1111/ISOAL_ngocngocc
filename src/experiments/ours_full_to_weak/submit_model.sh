#!/bin/bash
# Submit four PJM bulks: 2 AI-Full-to-weak T modes x 2 datasets.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
VARIANTS="${VARIANTS:-shared_tweak mapped_tweak}"
DATASETS="${DATASETS:-cub200 aircraft}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RETRY_INDEX="${RETRY_INDEX:-}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "This protocol requires BUDGET=100, got $BUDGET" >&2
  exit 2
fi
if [[ "$COST_VLM" != "0.02" ]]; then
  echo "This protocol requires COST_VLM=0.02 (1/50), got $COST_VLM" >&2
  exit 2
fi
case "$TRANSITION_ALPHA" in
  0.0) ALPHA_TAG="alpha0p0" ;;
  0.1) ALPHA_TAG="alpha0p1" ;;
  *)
    echo "TRANSITION_ALPHA must be exactly 0.0 or 0.1, got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac

read -r -a VARIANT_ARRAY <<< "$VARIANTS"
read -r -a DATASET_ARRAY <<< "$DATASETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#VARIANT_ARRAY[@]} == 0 || ${#DATASET_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one variant, dataset, and seed are required." >&2
  exit 2
fi

for VARIANT in "${VARIANT_ARRAY[@]}"; do
  case "$VARIANT" in
    shared_tweak|mapped_tweak) ;;
    *) echo "Unsupported variant: $VARIANT" >&2; exit 2 ;;
  esac
done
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
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

if [[ -n "$RETRY_INDEX" ]]; then
  if [[ ! "$RETRY_INDEX" =~ ^[0-9]+$ ]] || \
     (( RETRY_INDEX >= ${#SEED_ARRAY[@]} )); then
    echo "RETRY_INDEX must be within 0-$((${#SEED_ARRAY[@]} - 1)): $RETRY_INDEX" >&2
    exit 2
  fi
  if (( ${#VARIANT_ARRAY[@]} != 1 || ${#DATASET_ARRAY[@]} != 1 )); then
    echo "A retry must specify exactly one variant and one dataset." >&2
    exit 2
  fi
  RUN_MODE="retry"
else
  RUN_MODE="bulk"
fi

result_root_for() {
  case "$1" in
    shared_tweak) echo "$SRC_DIR/result/Ours_Full2Weak_SharedTweak_${ALPHA_TAG}" ;;
    mapped_tweak) echo "$SRC_DIR/result/Ours_Full2Weak_MappedTweak_${ALPHA_TAG}" ;;
  esac
}

# Validate external inputs before creating any PJM jobs. Round 0 remains a
# run.py responsibility and is generated independently inside each seed.
for VARIANT in "${VARIANT_ARRAY[@]}"; do
  RESULT_ROOT="$(result_root_for "$VARIANT")"
  for DATASET in "${DATASET_ARRAY[@]}"; do
    if [[ "$RUN_MODE" == "retry" ]]; then
      PREFLIGHT_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
      PREFLIGHT_RESUME=1
    else
      PREFLIGHT_SEED="${SEED_ARRAY[0]}"
      PREFLIGHT_RESUME=0
    fi
    RESULT_ROOT="$RESULT_ROOT" RESUME="$PREFLIGHT_RESUME" PREFLIGHT_ONLY=1 \
      BUDGET="$BUDGET" COST_VLM="$COST_VLM" \
      TRANSITION_ALPHA="$TRANSITION_ALPHA" \
      bash "$EXPERIMENT_DIR/run_one.sh" \
      "$VARIANT" "$DATASET" "$PREFLIGHT_SEED"
  done
done

if [[ "$RUN_MODE" == "bulk" ]]; then
  for VARIANT in "${VARIANT_ARRAY[@]}"; do
    RESULT_ROOT="$(result_root_for "$VARIANT")"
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
  RESULT_ROOT="$(result_root_for "$VARIANT")"
  case "$VARIANT" in
    shared_tweak)
      JOB_VARIANT_TAG="f2ws"
      FILE_VARIANT_TAG="shared_tweak"
      ;;
    mapped_tweak)
      JOB_VARIANT_TAG="f2wm"
      FILE_VARIANT_TAG="mapped_tweak"
      ;;
  esac

  for DATASET in "${DATASET_ARRAY[@]}"; do
    CONTROL_DIR="$RESULT_ROOT/$DATASET/control"
    case "$DATASET" in
      cub200) JOB_DATASET_TAG="cub" ;;
      aircraft) JOB_DATASET_TAG="air" ;;
    esac
    if [[ "$RUN_MODE" == "retry" ]]; then
      FIXED_SEED="${SEED_ARRAY[$RETRY_INDEX]}"
      JOB_STEM="ours_full2weak_${FILE_VARIANT_TAG}_${ALPHA_TAG}_${DATASET}_seed${FIXED_SEED}_retry"
      JOB_NAME="${JOB_VARIANT_TAG}_${JOB_DATASET_TAG}_r${FIXED_SEED}"
      LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
      RESUME_VALUE=1
    else
      JOB_STEM="ours_full2weak_${FILE_VARIANT_TAG}_${ALPHA_TAG}_${DATASET}_seeds_bulk"
      JOB_NAME="${JOB_VARIANT_TAG}_${JOB_DATASET_TAG}"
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
echo "===== Ours Full-to-Weak/${VARIANT} retry: ${DATASET}, seed \$SEED ====="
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
echo "===== Ours Full-to-Weak/${VARIANT}: ${DATASET}, seed \$SEED, bulk index \$BULK_INDEX ====="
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
bash experiments/ours_full_to_weak/run_one.sh "${VARIANT}" "${DATASET}" "\$SEED"
EOF
    chmod +x "$TEMP_JOB"

    if [[ -e "$JOB_PATH" ]]; then
      if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
        rm -f "$TEMP_JOB"
        echo "Reusing unchanged job: $JOB_PATH"
      else
        rm -f "$TEMP_JOB"
        echo "Refusing to replace a job whose settings changed: $JOB_PATH" >&2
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

echo "Ours Full-to-Weak experiment plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  variants: $VARIANTS"
echo "  datasets: $DATASETS"
echo "  seeds: $SEEDS"
echo "  mode: $RUN_MODE"
if [[ "$RUN_MODE" == "bulk" ]]; then
  echo "  bulk range: $BULK_RANGE"
  echo "  total seed-runs: $((${#VARIANT_ARRAY[@]} * ${#DATASET_ARRAY[@]} * ${#SEED_ARRAY[@]}))"
else
  echo "  retry seed: ${SEED_ARRAY[$RETRY_INDEX]}"
  echo "  resume: enabled"
fi
echo "  budget: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM"
echo "  VLM-Full cost: $COST_VLM"
echo "  Human-Full cost: 1"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA"
echo "  AI-Full is mapped to weak and trained in both variants"
echo "  Round 0 and matrices: created per seed by run.py"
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
  echo "Dry run only. Review generated files, then rerun with SUBMIT=1 and identical settings."
fi

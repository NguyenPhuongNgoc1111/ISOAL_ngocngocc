#!/bin/bash
# Create one PJM bulk per strategy and dataset; bulk indices map to seeds.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

STRATEGIES="${STRATEGIES:-random least_confidence margin entropy coreset badge albl}"
DATASETS="${DATASETS:-cub200 aircraft}"
SEEDS="${SEEDS:-0 1 2}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Conventional}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-50:00:00}"
SUBMIT="${SUBMIT:-0}"
RESUME="${RESUME:-0}"
CONDA_ENV="${CONDA_ENV:-genkai}"
BUDGET="${BUDGET:-100}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0}"

for flag in SUBMIT RESUME; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi

read -r -a STRATEGY_ARRAY <<< "$STRATEGIES"
read -r -a DATASET_ARRAY <<< "$DATASETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#STRATEGY_ARRAY[@]} == 0 || ${#DATASET_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one strategy, dataset, and seed are required." >&2
  exit 2
fi

declare -A STRATEGY_SEEN=()
for index in "${!STRATEGY_ARRAY[@]}"; do
  strategy="${STRATEGY_ARRAY[$index]}"
  case "$strategy" in
    maxconf|max_conf|lc) strategy="least_confidence" ;;
  esac
  case "$strategy" in
    random|least_confidence|margin|entropy|coreset|badge|albl) ;;
    *) echo "Unsupported strategy: $strategy" >&2; exit 2 ;;
  esac
  if [[ -n "${STRATEGY_SEEN[$strategy]+x}" ]]; then
    echo "Duplicate strategy: $strategy" >&2
    exit 2
  fi
  STRATEGY_SEEN[$strategy]=1
  STRATEGY_ARRAY[$index]="$strategy"
done

declare -A DATASET_SEEN=()
for dataset in "${DATASET_ARRAY[@]}"; do
  case "$dataset" in
    cub200|aircraft|mammal) ;;
    *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
  esac
  if [[ -n "${DATASET_SEEN[$dataset]+x}" ]]; then
    echo "Duplicate dataset: $dataset" >&2
    exit 2
  fi
  DATASET_SEEN[$dataset]=1
done

declare -A SEED_SEEN=()
for seed in "${SEED_ARRAY[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: $seed" >&2
    exit 2
  fi
  if [[ -n "${SEED_SEEN[$seed]+x}" ]]; then
    echo "Duplicate seed: $seed" >&2
    exit 2
  fi
  SEED_SEEN[$seed]=1
done
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

# Read-only preflight.  It never creates Round 0 or a result seed directory.
for strategy in "${STRATEGY_ARRAY[@]}"; do
  for dataset in "${DATASET_ARRAY[@]}"; do
    RESULT_ROOT="$RESULT_ROOT" CONDA_ENV="$CONDA_ENV" \
      BUDGET="$BUDGET" NUM_ROUNDS="$NUM_ROUNDS" \
      NUM_EPOCHS="$NUM_EPOCHS" BATCH_SIZE="$BATCH_SIZE" \
      NUM_WORKERS="$NUM_WORKERS" MODEL_BACKBONE="$MODEL_BACKBONE" \
      LR="$LR" WEIGHT_DECAY="$WEIGHT_DECAY" \
      RESUME="$RESUME" PREFLIGHT_ONLY=1 \
      bash "$EXPERIMENT_DIR/run_one.sh" \
      "$strategy" "$dataset" "${SEED_ARRAY[0]}"
  done
done

if [[ "$RESUME" == "0" ]]; then
  for strategy in "${STRATEGY_ARRAY[@]}"; do
    for dataset in "${DATASET_ARRAY[@]}"; do
      for seed in "${SEED_ARRAY[@]}"; do
        output="$RESULT_ROOT/$strategy/$dataset/seed$seed"
        if [[ -d "$output" ]] && \
           [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
          echo "Refusing fresh submission because output exists: $output" >&2
          exit 1
        fi
      done
    done
  done
fi

JOB_PATHS=()
for strategy in "${STRATEGY_ARRAY[@]}"; do
  case "$strategy" in
    random) STRATEGY_TAG="rand" ;;
    least_confidence) STRATEGY_TAG="lc" ;;
    margin) STRATEGY_TAG="marg" ;;
    entropy) STRATEGY_TAG="ent" ;;
    coreset) STRATEGY_TAG="core" ;;
    badge) STRATEGY_TAG="badge" ;;
    albl) STRATEGY_TAG="albl" ;;
  esac

  for dataset in "${DATASET_ARRAY[@]}"; do
    case "$dataset" in
      cub200) DATASET_TAG="cub" ;;
      aircraft) DATASET_TAG="air" ;;
      mammal) DATASET_TAG="mam" ;;
    esac
    CONTROL_DIR="$RESULT_ROOT/$strategy/$dataset/control"
    MODE_TAG=""
    if [[ "$RESUME" == "1" ]]; then
      MODE_TAG="_resume"
    fi
    JOB_STEM="conventional_${strategy}_${dataset}_seeds_bulk${MODE_TAG}"
    JOB_PATH="$CONTROL_DIR/$JOB_STEM.sh"
    LOG_PATH="$CONTROL_DIR/${JOB_STEM}_%b.out"
    JOB_NAME="${STRATEGY_TAG}_${DATASET_TAG}"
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
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"
echo "===== Conventional ${strategy}: ${dataset}, seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export CONDA_ENV="${CONDA_ENV}"
export BUDGET="${BUDGET}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export WEIGHT_DECAY="${WEIGHT_DECAY}"
export RESUME="${RESUME}"
bash experiments/conventional/run_one.sh "${strategy}" "${dataset}" "\$SEED"
EOF
    chmod +x "$TEMP_JOB"

    if [[ -e "$JOB_PATH" ]]; then
      if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
        rm -f "$TEMP_JOB"
        echo "Reusing unchanged job: $JOB_PATH"
      else
        rm -f "$TEMP_JOB"
        echo "Refusing to overwrite a changed job script: $JOB_PATH" >&2
        exit 1
      fi
    else
      mv "$TEMP_JOB" "$JOB_PATH"
      echo "Created bulk job: $JOB_PATH"
    fi
    echo "PJM logs: $LOG_PATH"
    JOB_PATHS+=("$JOB_PATH")
  done
done

echo "Unified conventional active-learning plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  strategies: ${STRATEGY_ARRAY[*]}"
echo "  datasets: ${DATASET_ARRAY[*]}"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  resume: $RESUME"
echo "  classifier: pretrained $MODEL_BACKBONE + one full head"
echo "  label/loss: Human-Full only, Cross-Entropy, cost=1"
echo "  optimizer: Adam, lr=$LR, weight_decay=$WEIGHT_DECAY"
echo "  batch/epochs: $BATCH_SIZE / $NUM_EPOCHS"
echo "  budget/rounds: $BUDGET / $NUM_ROUNDS"
echo "  Round 0: 3 images/class, selection seed 17, created at runtime per seed"
echo "  result root: $RESULT_ROOT"
echo "Prepared ${#JOB_PATHS[@]} PJM bulk job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for job in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job"
    pjsub --bulk --sparam "$BULK_RANGE" "$job"
  done
else
  echo "Dry run only. Review generated jobs, then rerun with SUBMIT=1."
fi

#!/bin/bash
# Create or submit one PJM bulk job per ISOAL dataset. Each bulk element runs
# exactly one seed, so model + dataset stay grouped together in pjstat.
# Usage: SUBMIT=0 DATASETS="cub200 aircraft" bash experiments/isoal/submit_model.sh
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
DATASETS="${DATASETS:-cub200}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
ELAPSE="${ELAPSE:-120:00:00}"
RSCGRP="${RSCGRP:-b-batch}"

# These values define the ISOAL protocol and are copied into each PJM file.
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 (prepare only) or 1 (prepare and submit): $SUBMIT" >&2
  exit 2
fi

read -r -a DATASET_ARRAY <<< "$DATASETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#DATASET_ARRAY[@]} == 0 )); then
  echo "At least one dataset is required." >&2
  exit 2
fi
if (( ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one seed is required." >&2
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
    echo "Duplicate seed is not allowed in one bulk job: $SEED" >&2
    exit 2
  fi
  SEEDS_SEEN[$SEED]=1
done

BULK_START=0
BULK_END=$((${#SEED_ARRAY[@]} - 1))
JOB_PATHS=()

for DATASET in "${DATASET_ARRAY[@]}"; do
  CONTROL_DIR="$RESULT_ROOT/$DATASET/control"
  JOB_PATH="$CONTROL_DIR/isoal_${DATASET}_seeds_bulk.sh"
  LOG_PATH="$CONTROL_DIR/isoal_${DATASET}_bulk_%b.out"
  TEMP_JOB="$JOB_PATH.tmp.$$"
  mkdir -p "$CONTROL_DIR"

  # Generate into a temporary file first. This permits a reviewed dry run to
  # be submitted later only when every requested setting is unchanged.
  cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N isoal_${DATASET}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit this file with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"

cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export BUDGET="${BUDGET}"
export COST_HUMAN_WEAK="${COST_HUMAN_WEAK}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME=0
echo "===== ISOAL: ${DATASET}, seed \$SEED, bulk index \$BULK_INDEX ====="
bash experiments/isoal/run_one.sh "${DATASET}" "\$SEED"
EOF
  chmod +x "$TEMP_JOB"

  if [[ -e "$JOB_PATH" ]]; then
    if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
      rm -f "$TEMP_JOB"
      echo "Reusing unchanged ISOAL bulk job: $JOB_PATH"
    else
      rm -f "$TEMP_JOB"
      echo "Refusing to replace a bulk job whose settings have changed: $JOB_PATH" >&2
      echo "Keep it as a record, or use a new RESULT_ROOT for the new run." >&2
      exit 1
    fi
  else
    mv "$TEMP_JOB" "$JOB_PATH"
    echo "Created ISOAL bulk job: $JOB_PATH"
  fi

  echo "PJM logs: $LOG_PATH (one file per bulk index)"
  JOB_PATHS+=("$JOB_PATH")
done

echo "ISOAL PJM bulk plan: queue=[$RSCGRP], datasets=[$DATASETS], seeds=[$SEEDS]"
echo "Prepared ${#JOB_PATHS[@]} bulk job(s), each with ${#SEED_ARRAY[@]} seed element(s)."
if [[ "$SUBMIT" == "1" ]]; then
  for JOB_PATH in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_START-$BULK_END: $JOB_PATH"
    pjsub --bulk --sparam "$BULK_START-$BULK_END" "$JOB_PATH"
  done
else
  echo "Dry run only. Review the generated file(s), then submit the same settings with:"
  echo "  SUBMIT=1 DATASETS=\"$DATASETS\" SEEDS=\"$SEEDS\" bash experiments/isoal/submit_model.sh"
fi

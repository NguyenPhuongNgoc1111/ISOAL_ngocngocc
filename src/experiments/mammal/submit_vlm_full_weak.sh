#!/bin/bash
# Prepare/submit Mammal VLM-Full+VLM-Weak w T and w/o T seed bulks.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
VARIANTS="${VARIANTS:-no_t alpha0p0}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
CONDA_ENV="${CONDA_ENV:-genkai}"

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1, got $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Official jobs require b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "Official jobs require BUDGET=100 and COST_VLM=0.02." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official jobs require NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi

read -r -a VARIANT_ARRAY <<< "$VARIANTS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#VARIANT_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one variant and one seed are required." >&2
  exit 2
fi

declare -A VARIANT_SEEN=()
for variant in "${VARIANT_ARRAY[@]}"; do
  case "$variant" in
    no_t|alpha0p0) ;;
    *) echo "Unsupported variant: $variant" >&2; exit 2 ;;
  esac
  if [[ -n "${VARIANT_SEEN[$variant]+x}" ]]; then
    echo "Duplicate variant: $variant" >&2
    exit 2
  fi
  VARIANT_SEEN[$variant]=1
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

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

result_root_for_variant() {
  case "$1" in
    no_t) echo "$SRC_DIR/result/VLM_full_VLM_weak/w_o_T" ;;
    alpha0p0) echo "$SRC_DIR/result/VLM_full_VLM_weak/w_T" ;;
  esac
}

# Read-only preflight. Round 0 remains absent until each compute task starts.
for variant in "${VARIANT_ARRAY[@]}"; do
  RESULT_ROOT="$(result_root_for_variant "$variant")" \
  INAT21_MAMMAL_ROOT="$INAT21_MAMMAL_ROOT" \
  MAMMAL_LABEL_ROOT="$MAMMAL_LABEL_ROOT" \
  BUDGET="$BUDGET" COST_VLM="$COST_VLM" \
  NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
  MODEL_BACKBONE="$MODEL_BACKBONE" LR="$LR" \
  CONDA_ENV="$CONDA_ENV" RESUME=0 PREFLIGHT_ONLY=1 \
    bash "$EXPERIMENT_DIR/vlm_full_weak_run_one.sh" \
      "$variant" "${SEED_ARRAY[0]}"
done

for variant in "${VARIANT_ARRAY[@]}"; do
  result_root="$(result_root_for_variant "$variant")"
  for seed in "${SEED_ARRAY[@]}"; do
    output="$result_root/mammal/cost_1_50/seed$seed"
    if [[ -d "$output" ]] && \
       [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing fresh submission because output exists: $output" >&2
      exit 1
    fi
  done
done

JOB_PATHS=()
for variant in "${VARIANT_ARRAY[@]}"; do
  result_root="$(result_root_for_variant "$variant")"
  case "$variant" in
    no_t)
      job_name="vfwnt_mam"
      job_stem="vlm_full_weak_no_t_mammal_seeds_bulk"
      ;;
    alpha0p0)
      job_name="vfwt_mam"
      job_stem="vlm_full_weak_t_mammal_seeds_bulk"
      ;;
  esac
  control_dir="$result_root/mammal/cost_1_50/control"
  job_path="$control_dir/$job_stem.sh"
  log_path="$control_dir/${job_stem}_%b.out"
  temp_job="$job_path.tmp.$$"
  mkdir -p "$control_dir"

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N ${job_name}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${log_path}

set -eo pipefail
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"
echo "===== VLM-Full+VLM-Weak/${variant}: Mammal seed \$SEED, bulk \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${result_root}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export CONDA_ENV="${CONDA_ENV}"
export RESUME=0
export PREFLIGHT_ONLY=0
bash experiments/mammal/vlm_full_weak_run_one.sh "${variant}" "\$SEED"
EOF
  chmod +x "$temp_job"

  if [[ -e "$job_path" ]]; then
    if cmp -s "$temp_job" "$job_path"; then
      rm -f "$temp_job"
      echo "Reusing unchanged job: $job_path"
    else
      rm -f "$temp_job"
      echo "Refusing to replace changed job record: $job_path" >&2
      exit 1
    fi
  else
    mv "$temp_job" "$job_path"
    echo "Created bulk job: $job_path"
  fi
  echo "PJM logs: $log_path"
  JOB_PATHS+=("$job_path")
done

echo "VLM-Full + VLM-Weak Mammal plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  variants: ${VARIANT_ARRAY[*]}"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  budget: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  Human-Full acquisition after Round 0: disabled"
echo "  no_t: CE for both VLM branches"
echo "  alpha0p0: Forward Correction with T_weak and T_full"
echo "  Round 0: 738 Human-Full per seed, selection seed 17, runtime only"
echo "  result roots:"
echo "    $SRC_DIR/result/VLM_full_VLM_weak/w_o_T/mammal/cost_1_50"
echo "    $SRC_DIR/result/VLM_full_VLM_weak/w_T/mammal/cost_1_50"
echo "Prepared ${#JOB_PATHS[@]} Mammal VLM-Full+VLM-Weak bulk job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job_path"
    pjsub --bulk --sparam "$BULK_RANGE" "$job_path"
  done
else
  echo "Dry run only. Review both generated jobs, then rerun with SUBMIT=1."
fi

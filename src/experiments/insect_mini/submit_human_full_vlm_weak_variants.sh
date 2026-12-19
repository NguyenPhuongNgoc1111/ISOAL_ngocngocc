#!/bin/bash
# Prepare/submit missing Human-Full + VLM-Weak B=100 Insect-mini variants.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/B_100/insect_mini/Human_full_VLM_weak}"
VARIANTS="${VARIANTS:-no_t alpha0p1}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
COST_VLM_WEAK="${COST_VLM_WEAK:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-0}"

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
for flag in SUBMIT RESUME; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Official jobs require b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM_WEAK" != "0.02" ]]; then
  echo "Official jobs require BUDGET=100 and COST_VLM_WEAK=0.02." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official jobs require 6 rounds and 50 epochs per round." >&2
  exit 2
fi

read -r -a VARIANT_ARRAY <<< "$VARIANTS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#VARIANT_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one variant and seed are required." >&2
  exit 2
fi

declare -A VARIANT_SEEN=()
for variant in "${VARIANT_ARRAY[@]}"; do
  case "$variant" in
    no_t|alpha0p0|alpha0p1) ;;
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
  if [[ ! "$seed" =~ ^[012]$ ]]; then
    echo "Official seed must be 0, 1, or 2: $seed" >&2
    exit 2
  fi
  if [[ -n "${SEED_SEEN[$seed]+x}" ]]; then
    echo "Duplicate seed: $seed" >&2
    exit 2
  fi
  SEED_SEEN[$seed]=1
done
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

variant_fields() {
  case "$1" in
    no_t) printf '%s\t%s\t%s\t%s\n' 'w_o_T' '0.0' 'nt' 'no_t' ;;
    alpha0p0) printf '%s\t%s\t%s\t%s\n' 'w_T/alpha_0_0' '0.0' 'a0' 'alpha0p0' ;;
    alpha0p1) printf '%s\t%s\t%s\t%s\n' 'w_T/alpha_0_1' '0.1' 'a1' 'alpha0p1' ;;
  esac
}

JOB_PATHS=()
for variant in "${VARIANT_ARRAY[@]}"; do
  IFS=$'\t' read -r variant_path alpha short variant_job < <(variant_fields "$variant")

  RESULT_ROOT="$RESULT_ROOT" BUDGET="$BUDGET" \
  COST_VLM_WEAK="$COST_VLM_WEAK" TRANSITION_ALPHA="$alpha" \
  NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
  MODEL_BACKBONE="$MODEL_BACKBONE" OPTIMIZER="$OPTIMIZER" \
  LR="$LR" BATCH_SIZE="$BATCH_SIZE" NUM_WORKERS="$NUM_WORKERS" \
  RESUME="$RESUME" PREFLIGHT_ONLY=1 \
  bash "$EXPERIMENT_DIR/human_full_vlm_weak_w_t_run_one.sh" \
    "$variant" "${SEED_ARRAY[0]}"

  for seed in "${SEED_ARRAY[@]}"; do
    output="$RESULT_ROOT/$variant_path/cost_1_50/seed$seed"
    if [[ "$RESUME" == "0" ]]; then
      if [[ -d "$output" ]] && \
         [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Refusing fresh submission because output exists: $output" >&2
        exit 1
      fi
    elif [[ ! -s "$output/checkpoints/latest.pt" ]]; then
      echo "Cannot resume; latest checkpoint is missing: $output" >&2
      exit 1
    fi
  done

  mode_tag=""
  [[ "$RESUME" == "1" ]] && mode_tag="_resume"
  control_dir="$RESULT_ROOT/$variant_path/cost_1_50/control"
  job_stem="human_full_vlm_weak_${variant_job}_insect_mini_seeds_bulk${mode_tag}"
  job_path="$control_dir/$job_stem.sh"
  log_path="$control_dir/${job_stem}_%b.out"
  temp_job="$job_path.tmp.$$"
  mkdir -p "$control_dir"

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N i_hf${short}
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

echo "===== Human-Full+VLM-Weak/${variant}: Insect-mini seed \$SEED ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM_WEAK="${COST_VLM_WEAK}"
export TRANSITION_ALPHA="${alpha}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export OPTIMIZER="${OPTIMIZER}"
export LR="${LR}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
bash experiments/insect_mini/human_full_vlm_weak_w_t_run_one.sh "${variant}" "\$SEED"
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

echo "Human-Full + VLM-Weak Insect-mini plan"
echo "  variants: ${VARIANT_ARRAY[*]}"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  budget: $BUDGET, VLM-Weak cost: $COST_VLM_WEAK"
echo "  queue: $RSCGRP, elapse: $ELAPSE"
echo "  prepared jobs: ${#JOB_PATHS[@]}"

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job_path"
    pjsub --bulk --sparam "$BULK_RANGE" "$job_path"
  done
else
  echo "Dry run only. Review generated jobs; no job was submitted."
fi

#!/bin/bash
# Prepare 14 independent Mammal B=500/B=1000 seed-0 jobs.
# Submission is double-gated.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

SUBMIT="${SUBMIT:-0}"
CONFIRM_SUBMIT="${CONFIRM_SUBMIT:-NO}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
SEED="${SEED:-0}"
BUDGET="${BUDGET:-500}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
RESUME_BATCH="${RESUME_BATCH:-resume_incomplete_1}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
BUDGET_ROOT="${BUDGET_ROOT:-${B500_ROOT:-$SRC_DIR/result/B_${BUDGET}}}"
CONFIG_SCOPE="${CONFIG_SCOPE:-full}"

if [[ "$BUDGET_ROOT" != /* ]]; then
  BUDGET_ROOT="$SRC_DIR/$BUDGET_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1, got $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" ]]; then
  echo "Mammal B=500 jobs require RSCGRP=b-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "120:00:00" ]]; then
  echo "Mammal B=500 jobs require ELAPSE=120:00:00, got $ELAPSE" >&2
  exit 2
fi
if [[ "$SEED" != "0" ]]; then
  echo "This pilot matrix requires SEED=0." >&2
  exit 2
fi
case "$BUDGET" in
  500)
    if [[ "$RESUME" == "1" ]]; then JOB_PREFIX="rb5"; else JOB_PREFIX="b5"; fi
    ;;
  1000)
    if [[ "$RESUME" == "1" ]]; then JOB_PREFIX="rb10"; else JOB_PREFIX="b10"; fi
    ;;
  *)
    echo "This pilot matrix requires BUDGET=500 or 1000, got $BUDGET." >&2
    exit 2
    ;;
esac
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Required protocol: NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1, got $RESUME" >&2
  exit 2
fi
if [[ ! "$RESUME_BATCH" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "RESUME_BATCH contains unsafe characters: $RESUME_BATCH" >&2
  exit 2
fi
if [[ "$RUN_PREFLIGHT" != "0" && "$RUN_PREFLIGHT" != "1" ]]; then
  echo "RUN_PREFLIGHT must be 0 or 1, got $RUN_PREFLIGHT" >&2
  exit 2
fi
if [[ "$SUBMIT" == "1" && "$CONFIRM_SUBMIT" != "YES" ]]; then
  echo "Submission requires both SUBMIT=1 and CONFIRM_SUBMIT=YES." >&2
  exit 2
fi

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

case "$CONFIG_SCOPE" in
  full)
    CONFIG_IDS=(
      isoal
      hfvw_no_t
      hfvw_alpha0p0
      hfvw_alpha0p1
      vfw_no_t
      vfw_alpha0p0
      vfw_alpha0p1
      ours_no_t_c50
      ours_alpha0p0_c50
      ours_alpha0p1_c50
      ours_alpha0p0_c20
      ours_alpha0p1_c20
      ours_alpha0p0_c100
      ours_alpha0p1_c100
    )
    ;;
  ablation_alpha0p0)
    CONFIG_IDS=(
      isoal
      hfvw_no_t
      hfvw_alpha0p0
      vfw_no_t
      vfw_alpha0p0
      ours_no_t_c50
      ours_alpha0p0_c50
    )
    ;;
  ablation_alphas)
    CONFIG_IDS=(
      hfvw_no_t
      hfvw_alpha0p0
      hfvw_alpha0p1
      vfw_no_t
      vfw_alpha0p0
      vfw_alpha0p1
      ours_no_t_c50
      ours_alpha0p0_c50
      ours_alpha0p1_c50
      ours_alpha0p0_c20
      ours_alpha0p1_c20
      ours_alpha0p0_c100
      ours_alpha0p1_c100
    )
    ;;
  resume_incomplete_b500)
    if [[ "$BUDGET" != "500" || "$RESUME" != "1" ]]; then
      echo "CONFIG_SCOPE=resume_incomplete_b500 requires BUDGET=500 and RESUME=1." >&2
      exit 2
    fi
    CONFIG_IDS=(
      vfw_no_t
      vfw_alpha0p0
      vfw_alpha0p1
      ours_no_t_c50
      ours_alpha0p0_c50
      ours_alpha0p1_c50
      ours_alpha0p0_c20
      ours_alpha0p1_c20
      ours_alpha0p0_c100
      ours_alpha0p1_c100
    )
    ;;
  *)
    echo "CONFIG_SCOPE must be full, ablation_alpha0p0, ablation_alphas, or resume_incomplete_b500; got $CONFIG_SCOPE" >&2
    exit 2
    ;;
esac

if [[ "$BUDGET" == "1000" && "$CONFIG_SCOPE" != "ablation_alphas" ]]; then
  echo "BUDGET=1000 is restricted to CONFIG_SCOPE=ablation_alphas." >&2
  exit 2
fi

configure() {
  local config_id="$1"
  RUNNER=""
  RUN_ARGS=()
  RESULT_ROOT=""
  COST_TAG=""
  COST_VLM="0.02"
  COST_VLM_WEAK="0.02"
  COST_HUMAN_WEAK="0.1"
  TRANSITION_ALPHA="0.0"
  DESCRIPTION=""
  JOB_NAME=""

  case "$config_id" in
    isoal)
      RUNNER="experiments/mammal/isoal_run_one.sh"
      RUN_ARGS=("$SEED")
      RESULT_ROOT="$BUDGET_ROOT/ISOAL"
      COST_TAG=""
      DESCRIPTION="ISOAL (Human-Full + Human-Weak; no T)"
      JOB_NAME="${JOB_PREFIX}_isoal_m"
      ;;
    hfvw_no_t)
      RUNNER="experiments/mammal/human_full_vlm_weak_no_t_run_one.sh"
      RUN_ARGS=("$SEED")
      RESULT_ROOT="$BUDGET_ROOT/Human_full_VLM_weak/w_o_T"
      COST_TAG="cost_1_50"
      DESCRIPTION="Human-Full + VLM-Weak, w/o T"
      JOB_NAME="${JOB_PREFIX}_hfwn_m"
      ;;
    hfvw_alpha0p0|hfvw_alpha0p1)
      RUNNER="experiments/mammal/human_full_vlm_weak_run_one.sh"
      RUN_ARGS=("$SEED")
      COST_TAG="cost_1_50"
      if [[ "$config_id" == "hfvw_alpha0p0" ]]; then
        TRANSITION_ALPHA="0.0"
        RESULT_ROOT="$BUDGET_ROOT/Human_full_VLM_weak/w_T/alpha_0_0"
        DESCRIPTION="Human-Full + VLM-Weak, w T_weak, alpha=0.0"
        JOB_NAME="${JOB_PREFIX}_hf00_m"
      else
        TRANSITION_ALPHA="0.1"
        RESULT_ROOT="$BUDGET_ROOT/Human_full_VLM_weak/w_T/alpha_0_1"
        DESCRIPTION="Human-Full + VLM-Weak, w T_weak, alpha=0.1"
        JOB_NAME="${JOB_PREFIX}_hf01_m"
      fi
      ;;
    vfw_no_t|vfw_alpha0p0|vfw_alpha0p1)
      RUNNER="experiments/mammal/vlm_full_weak_run_one.sh"
      COST_TAG="cost_1_50"
      case "$config_id" in
        vfw_no_t)
          RUN_ARGS=("no_t" "$SEED")
          RESULT_ROOT="$BUDGET_ROOT/VLM_full_VLM_weak/w_o_T"
          DESCRIPTION="VLM-Full + VLM-Weak, w/o T"
          JOB_NAME="${JOB_PREFIX}_vfwn_m"
          ;;
        vfw_alpha0p0)
          RUN_ARGS=("alpha0p0" "$SEED")
          TRANSITION_ALPHA="0.0"
          RESULT_ROOT="$BUDGET_ROOT/VLM_full_VLM_weak/w_T/alpha_0_0"
          DESCRIPTION="VLM-Full + VLM-Weak, w T, alpha=0.0"
          JOB_NAME="${JOB_PREFIX}_vf00_m"
          ;;
        vfw_alpha0p1)
          RUN_ARGS=("alpha0p1" "$SEED")
          TRANSITION_ALPHA="0.1"
          RESULT_ROOT="$BUDGET_ROOT/VLM_full_VLM_weak/w_T/alpha_0_1"
          DESCRIPTION="VLM-Full + VLM-Weak, w T, alpha=0.1"
          JOB_NAME="${JOB_PREFIX}_vf01_m"
          ;;
      esac
      ;;
    ours_no_t_c50|ours_alpha0p0_c50|ours_alpha0p1_c50)
      RUNNER="experiments/mammal/ours_run_one.sh"
      COST_TAG="cost_1_50"
      case "$config_id" in
        ours_no_t_c50)
          RUN_ARGS=("no_t" "$SEED")
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_o_T"
          DESCRIPTION="Ours, w/o T, cost=1/50"
          JOB_NAME="${JOB_PREFIX}_ownt_m"
          ;;
        ours_alpha0p0_c50)
          RUN_ARGS=("alpha0p0" "$SEED")
          TRANSITION_ALPHA="0.0"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_0"
          DESCRIPTION="Ours, w T, alpha=0.0, cost=1/50"
          JOB_NAME="${JOB_PREFIX}_o50a0_m"
          ;;
        ours_alpha0p1_c50)
          RUN_ARGS=("alpha0p1" "$SEED")
          TRANSITION_ALPHA="0.1"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_1"
          DESCRIPTION="Ours, w T, alpha=0.1, cost=1/50"
          JOB_NAME="${JOB_PREFIX}_o50a1_m"
          ;;
      esac
      ;;
    ours_alpha0p0_c20|ours_alpha0p1_c20|ours_alpha0p0_c100|ours_alpha0p1_c100)
      RUNNER="experiments/mammal/ours_cost_run_one.sh"
      case "$config_id" in
        ours_alpha0p0_c20)
          COST_VLM="0.05"; COST_TAG="cost_1_20"; TRANSITION_ALPHA="0.0"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_0"
          DESCRIPTION="Ours, w T, alpha=0.0, cost=1/20"; JOB_NAME="${JOB_PREFIX}_o20a0_m"
          ;;
        ours_alpha0p1_c20)
          COST_VLM="0.05"; COST_TAG="cost_1_20"; TRANSITION_ALPHA="0.1"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_1"
          DESCRIPTION="Ours, w T, alpha=0.1, cost=1/20"; JOB_NAME="${JOB_PREFIX}_o20a1_m"
          ;;
        ours_alpha0p0_c100)
          COST_VLM="0.01"; COST_TAG="cost_1_100"; TRANSITION_ALPHA="0.0"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_0"
          DESCRIPTION="Ours, w T, alpha=0.0, cost=1/100"; JOB_NAME="${JOB_PREFIX}_o100a0_m"
          ;;
        ours_alpha0p1_c100)
          COST_VLM="0.01"; COST_TAG="cost_1_100"; TRANSITION_ALPHA="0.1"
          RESULT_ROOT="$BUDGET_ROOT/Ours/w_T/alpha_0_1"
          DESCRIPTION="Ours, w T, alpha=0.1, cost=1/100"; JOB_NAME="${JOB_PREFIX}_o100a1_m"
          ;;
      esac
      RUN_ARGS=("$COST_VLM" "$SEED")
      ;;
    *)
      echo "Unknown B=$BUDGET configuration: $config_id" >&2
      exit 2
      ;;
  esac

  if [[ "$COST_TAG" == "" ]]; then
    OUTPUT_DIR="$RESULT_ROOT/mammal/seed$SEED"
  else
    OUTPUT_DIR="$RESULT_ROOT/mammal/$COST_TAG/seed$SEED"
  fi
}

for required in \
  "$EXPERIMENT_DIR/isoal_run_one.sh" \
  "$EXPERIMENT_DIR/human_full_vlm_weak_no_t_run_one.sh" \
  "$EXPERIMENT_DIR/human_full_vlm_weak_run_one.sh" \
  "$EXPERIMENT_DIR/vlm_full_weak_run_one.sh" \
  "$EXPERIMENT_DIR/ours_run_one.sh" \
  "$EXPERIMENT_DIR/ours_cost_run_one.sh"
do
  bash -n "$required"
done

if [[ "$RUN_PREFLIGHT" == "1" ]]; then
  echo "Running read-only preflight for ${#CONFIG_IDS[@]} Mammal B=$BUDGET configurations..."
else
  echo "WARNING: preflight disabled; use only for local generator testing."
fi
for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"
  if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
     [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing fresh B=$BUDGET job because output exists: $OUTPUT_DIR" >&2
    exit 1
  fi
  if [[ "$RESUME" == "1" ]]; then
    for resume_input in \
      "$OUTPUT_DIR/round_metrics.csv" \
      "$OUTPUT_DIR/run_manifest.json" \
      "$OUTPUT_DIR/checkpoints/latest.pt"
    do
      if [[ ! -s "$resume_input" ]]; then
        echo "Missing/empty resume input: $resume_input" >&2
        exit 1
      fi
    done
    python - "$OUTPUT_DIR/round_metrics.csv" <<'PY'
import csv
from pathlib import Path
import sys

path = Path(sys.argv[1])
with path.open(newline="", encoding="utf-8") as handle:
    rounds = [int(row["round"]) for row in csv.DictReader(handle)]
if not rounds or rounds != list(range(rounds[-1] + 1)):
    raise ValueError(f"Non-contiguous completed rounds in {path}: {rounds}")
if rounds[-1] >= 5:
    raise ValueError(f"Refusing to resume an already complete run: {path}")
print(f"Resume checkpoint audit: PASS — completed rounds {rounds}")
PY
  fi
  if [[ "$RUN_PREFLIGHT" == "1" ]]; then
    echo "Preflight: $config_id — $DESCRIPTION"
    RESULT_ROOT="$RESULT_ROOT" \
    BUDGET="$BUDGET" \
    COST_VLM="$COST_VLM" \
    COST_VLM_WEAK="$COST_VLM_WEAK" \
    COST_HUMAN_WEAK="$COST_HUMAN_WEAK" \
    TRANSITION_ALPHA="$TRANSITION_ALPHA" \
    NUM_ROUNDS="$NUM_ROUNDS" \
    NUM_EPOCHS="$NUM_EPOCHS" \
    MODEL_BACKBONE="$MODEL_BACKBONE" \
    LR="$LR" \
    RESUME="$RESUME" \
    PREFLIGHT_ONLY=1 \
    bash "$SRC_DIR/$RUNNER" "${RUN_ARGS[@]}"
  fi
done

if [[ "$RESUME" == "1" ]]; then
  CONTROL_DIR="$BUDGET_ROOT/control/mammal/$RESUME_BATCH"
else
  CONTROL_DIR="$BUDGET_ROOT/control/mammal"
fi
mkdir -p "$CONTROL_DIR"
JOB_PATHS=()

for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"
  if [[ "$RESUME" == "1" ]]; then
    job_path="$CONTROL_DIR/${config_id}_resume_seed0.sh"
    log_path="$CONTROL_DIR/${config_id}_resume_seed0.out"
  else
    job_path="$CONTROL_DIR/${config_id}_seed0.sh"
    log_path="$CONTROL_DIR/${config_id}_seed0.out"
  fi
  temp_job="$job_path.tmp.$$"

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N ${JOB_NAME}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${log_path}

set -eo pipefail
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export COST_VLM_WEAK="${COST_VLM_WEAK}"
export COST_HUMAN_WEAK="${COST_HUMAN_WEAK}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
echo "===== Mammal B=${BUDGET} seed 0: ${DESCRIPTION} ====="
bash "${RUNNER}" ${RUN_ARGS[*]}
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
    echo "Created job: $job_path"
  fi
  echo "  output: $OUTPUT_DIR"
  echo "  PJM log: $log_path"
  JOB_PATHS+=("$job_path")
done

echo "Mammal B=$BUDGET seed-0 plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  jobs: ${#JOB_PATHS[@]} independent jobs"
echo "  configuration scope: $CONFIG_SCOPE"
echo "  seed: $SEED"
echo "  budget per acquisition round: $BUDGET"
echo "  rounds: $NUM_ROUNDS; epochs/round: $NUM_EPOCHS"
echo "  Round 0: 738 Human-Full, selection seed 17"
if [[ "$CONFIG_SCOPE" == "full" ]]; then
  echo "  default VLM cost: 1/50; sweep: 1/20 and 1/100"
  echo "  transition alphas: 0.0 and 0.1"
elif [[ "$CONFIG_SCOPE" == "ablation_alpha0p0" ]]; then
  echo "  ablation VLM cost: 1/50 only"
  echo "  T-based methods: alpha=0.0 only"
else
  echo "  ablation VLM cost: 1/50"
  echo "  Ours w T cost sweep: 1/20 and 1/100"
  echo "  T-based methods: alpha=0.0 and alpha=0.1"
  echo "  ISOAL: excluded"
fi
echo "  AI-Full-to-weak mode: none"
echo "  result root: $BUDGET_ROOT"
if [[ "$RESUME" == "1" ]]; then
  echo "  resume batch: $RESUME_BATCH"
  echo "  resume logs: $CONTROL_DIR"
fi

if [[ "$SUBMIT" == "1" ]]; then
  if [[ "$BUDGET" == "500" && "$RESUME" == "1" ]]; then
    active_b500="$({ pjstat 2>/dev/null || true; } | awk 'NR > 1 && $2 ~ /^(b5_|rb5_)/ {print}')"
    if [[ -n "$active_b500" ]]; then
      echo "Refusing resume submission while B=500 jobs are still active:" >&2
      echo "$active_b500" >&2
      exit 1
    fi
  fi
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting: $job_path"
    pjsub "$job_path"
  done
else
  echo "Dry run only. No job was submitted."
  echo "Review all generated files before using SUBMIT=1 CONFIRM_SUBMIT=YES."
fi

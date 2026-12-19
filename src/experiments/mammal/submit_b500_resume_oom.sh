#!/bin/bash
# Prepare five independent resume jobs for the Mammal B=500 Ours runs that OOMed.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

SUBMIT="${SUBMIT:-0}"
CONFIRM_SUBMIT="${CONFIRM_SUBMIT:-NO}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-500}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RUN_EQUIVALENCE_TEST="${RUN_EQUIVALENCE_TEST:-1}"
RUN_CHECKPOINT_AUDIT="${RUN_CHECKPOINT_AUDIT:-1}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
B500_ROOT="${B500_ROOT:-$SRC_DIR/result/B_500}"
EXPECTED_ISO_SHA="f7009bb74d6b6f403643300629c7ad9dba91a92fb26fe6ed89465e5ab7f7abee"

if [[ "$B500_ROOT" != /* ]]; then
  B500_ROOT="$SRC_DIR/$B500_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1, got $SUBMIT" >&2
  exit 2
fi
if [[ "$SUBMIT" == "1" && "$CONFIRM_SUBMIT" != "YES" ]]; then
  echo "Submission requires both SUBMIT=1 and CONFIRM_SUBMIT=YES." >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Resume jobs require b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "500" || "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Resume protocol requires B=500, six rounds, and 50 epochs per round." >&2
  exit 2
fi
for flag in RUN_EQUIVALENCE_TEST RUN_CHECKPOINT_AUDIT RUN_PREFLIGHT; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

actual_iso_sha="$(sha256sum "$SRC_DIR/ISO.py" | awk '{print $1}')"
if [[ "$actual_iso_sha" != "$EXPECTED_ISO_SHA" ]]; then
  echo "Refusing resume: unexpected ISO.py sha256: $actual_iso_sha" >&2
  exit 1
fi

if [[ "$RUN_EQUIVALENCE_TEST" == "1" ]]; then
  python -m py_compile \
    "$SRC_DIR/ISO.py" \
    "$EXPERIMENT_DIR/test_incremental_query_distance.py"
  python "$EXPERIMENT_DIR/test_incremental_query_distance.py"
fi

CONFIG_IDS=(
  ours_no_t_c50
  ours_alpha0p0_c50
  ours_alpha0p1_c50
  ours_alpha0p0_c100
  ours_alpha0p1_c100
)

configure() {
  local config_id="$1"
  RUNNER=""
  RUN_ARGS=()
  RESULT_ROOT=""
  OUTPUT_DIR=""
  OLD_LOG=""
  COST_VLM="0.02"
  TRANSITION_ALPHA="disabled"
  EXPECT_TRANSITION="0"
  DESCRIPTION=""
  JOB_NAME=""

  case "$config_id" in
    ours_no_t_c50)
      RUNNER="experiments/mammal/ours_run_one.sh"
      RUN_ARGS=("no_t" "0")
      RESULT_ROOT="$B500_ROOT/Ours/w_o_T"
      TRANSITION_ALPHA="disabled"
      DESCRIPTION="Ours w/o T, cost=1/50"
      JOB_NAME="rb5_ownt"
      ;;
    ours_alpha0p0_c50)
      RUNNER="experiments/mammal/ours_run_one.sh"
      RUN_ARGS=("alpha0p0" "0")
      RESULT_ROOT="$B500_ROOT/Ours/w_T/alpha_0_0"
      TRANSITION_ALPHA="0.0"
      EXPECT_TRANSITION="1"
      DESCRIPTION="Ours w T, alpha=0.0, cost=1/50"
      JOB_NAME="rb5_50a0"
      ;;
    ours_alpha0p1_c50)
      RUNNER="experiments/mammal/ours_run_one.sh"
      RUN_ARGS=("alpha0p1" "0")
      RESULT_ROOT="$B500_ROOT/Ours/w_T/alpha_0_1"
      TRANSITION_ALPHA="0.1"
      EXPECT_TRANSITION="1"
      DESCRIPTION="Ours w T, alpha=0.1, cost=1/50"
      JOB_NAME="rb5_50a1"
      ;;
    ours_alpha0p0_c100)
      RUNNER="experiments/mammal/ours_cost_run_one.sh"
      RUN_ARGS=("0.01" "0")
      RESULT_ROOT="$B500_ROOT/Ours/w_T/alpha_0_0"
      COST_VLM="0.01"
      TRANSITION_ALPHA="0.0"
      EXPECT_TRANSITION="1"
      DESCRIPTION="Ours w T, alpha=0.0, cost=1/100"
      JOB_NAME="rb5_100a0"
      ;;
    ours_alpha0p1_c100)
      RUNNER="experiments/mammal/ours_cost_run_one.sh"
      RUN_ARGS=("0.01" "0")
      RESULT_ROOT="$B500_ROOT/Ours/w_T/alpha_0_1"
      COST_VLM="0.01"
      TRANSITION_ALPHA="0.1"
      EXPECT_TRANSITION="1"
      DESCRIPTION="Ours w T, alpha=0.1, cost=1/100"
      JOB_NAME="rb5_100a1"
      ;;
    *)
      echo "Unknown OOM resume configuration: $config_id" >&2
      exit 2
      ;;
  esac

  if [[ "$COST_VLM" == "0.02" ]]; then
    cost_tag="cost_1_50"
  else
    cost_tag="cost_1_100"
  fi
  OUTPUT_DIR="$RESULT_ROOT/mammal/$cost_tag/seed0"
  OLD_LOG="$B500_ROOT/control/mammal/${config_id}_seed0.out"
}

for required in \
  "$EXPERIMENT_DIR/ours_run_one.sh" \
  "$EXPERIMENT_DIR/ours_cost_run_one.sh"
do
  bash -n "$required"
done

for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"

  if [[ "$RUN_CHECKPOINT_AUDIT" == "1" ]]; then
    for required_output in \
      "$OUTPUT_DIR/round_metrics.csv" \
      "$OUTPUT_DIR/run_manifest.json" \
      "$OUTPUT_DIR/round0_full_mammal.npy" \
      "$OUTPUT_DIR/checkpoints/latest.pt"
    do
      if [[ ! -s "$required_output" ]]; then
        echo "Missing/empty resume input: $required_output" >&2
        exit 1
      fi
    done
    if [[ ! -s "$OLD_LOG" ]] || ! grep -q 'torch.OutOfMemoryError' "$OLD_LOG"; then
      echo "Original OOM evidence is missing: $OLD_LOG" >&2
      exit 1
    fi

    python - \
      "$OUTPUT_DIR" "$BUDGET" "$COST_VLM" \
      "$TRANSITION_ALPHA" "$EXPECT_TRANSITION" <<'PY'
import csv
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch


output = Path(sys.argv[1])
expected_budget = int(sys.argv[2])
expected_cost = float(sys.argv[3])
expected_alpha_arg = sys.argv[4]
expect_transition = bool(int(sys.argv[5]))

with (output / "round_metrics.csv").open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if [int(row["round"]) for row in rows] != [0]:
    raise ValueError(f"Expected only completed Round 0 before resume: {output}")
row0 = rows[0]
if (
    int(row0["weak_count"]) != 0
    or int(row0["vlm_full_count"]) != 0
    or int(row0["human_full_count"]) != 738
):
    raise ValueError(f"Unexpected Round-0 allocation: {row0}")

with (output / "run_manifest.json").open(encoding="utf-8") as handle:
    manifest_args = json.load(handle)["args"]
if int(manifest_args["budget"]) != expected_budget:
    raise ValueError("Manifest budget mismatch.")
if not np.isclose(float(manifest_args["cost_weak"]), expected_cost):
    raise ValueError("Manifest VLM cost mismatch.")
if manifest_args["ai_full_to_weak_mode"] != "none":
    raise ValueError("AI-Full-to-weak must remain disabled.")
if manifest_args["no_vlm_labels"] or manifest_args["no_ai_full"]:
    raise ValueError("Both VLM actions must remain enabled.")
if bool(manifest_args["no_transition_matrix"]) == expect_transition:
    raise ValueError("Manifest transition mode mismatch.")
if expect_transition and not np.isclose(
    float(manifest_args["transition_matrix_smoothing_alpha"]),
    float(expected_alpha_arg),
):
    raise ValueError("Manifest transition alpha mismatch.")

checkpoint_path = output / "checkpoints" / "latest.pt"
try:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
if int(checkpoint.get("round", -1)) != 1:
    raise ValueError("latest.pt must contain exactly completed Round 0.")
annotation_type = np.asarray(checkpoint["annotation_type"])
counts = {
    "weak": int(np.sum(annotation_type == 1)),
    "vlm_full": int(np.sum(annotation_type == 2)),
    "human_full": int(np.sum(annotation_type == 3)),
}
if counts != {"weak": 0, "vlm_full": 0, "human_full": 738}:
    raise ValueError(f"Unexpected checkpoint allocation: {counts}")
del checkpoint
gc.collect()
print(f"Resume checkpoint audit: PASS — {output}")
PY
  fi

  if [[ "$RUN_PREFLIGHT" == "1" ]]; then
    echo "Preflight: $config_id — $DESCRIPTION"
    RESULT_ROOT="$RESULT_ROOT" \
    BUDGET="$BUDGET" \
    COST_VLM="$COST_VLM" \
    TRANSITION_ALPHA="$TRANSITION_ALPHA" \
    NUM_ROUNDS="$NUM_ROUNDS" \
    NUM_EPOCHS="$NUM_EPOCHS" \
    MODEL_BACKBONE="$MODEL_BACKBONE" \
    LR="$LR" \
    RESUME=1 \
    PREFLIGHT_ONLY=1 \
    bash "$SRC_DIR/$RUNNER" "${RUN_ARGS[@]}"
  fi
done

CONTROL_DIR="$B500_ROOT/control/mammal/resume_oom"
mkdir -p "$CONTROL_DIR"
JOB_PATHS=()

for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"
  job_path="$CONTROL_DIR/${config_id}_resume_seed0.sh"
  log_path="$CONTROL_DIR/${config_id}_resume_seed0.out"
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
ACTUAL_ISO_SHA="\$(sha256sum ISO.py | awk '{print \$1}')"
if [[ "\$ACTUAL_ISO_SHA" != "${EXPECTED_ISO_SHA}" ]]; then
  echo "ISO.py checksum changed after resume review: \$ACTUAL_ISO_SHA" >&2
  exit 1
fi
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME=1
export PREFLIGHT_ONLY=0
echo "===== Resume Mammal B=500 seed0: ${DESCRIPTION} ====="
bash "${RUNNER}" ${RUN_ARGS[*]}
EOF
  chmod +x "$temp_job"

  if [[ -e "$job_path" ]]; then
    if cmp -s "$temp_job" "$job_path"; then
      rm -f "$temp_job"
      echo "Reusing unchanged resume job: $job_path"
    else
      rm -f "$temp_job"
      echo "Refusing to replace changed resume job: $job_path" >&2
      exit 1
    fi
  else
    mv "$temp_job" "$job_path"
    echo "Created resume job: $job_path"
  fi
  echo "  resume input/output: $OUTPUT_DIR"
  echo "  PJM log: $log_path"
  JOB_PATHS+=("$job_path")
done

echo "Mammal B=500 OOM resume plan"
echo "  jobs: ${#JOB_PATHS[@]} independent seed-0 jobs"
echo "  queue: $RSCGRP; elapse: $ELAPSE"
echo "  checkpoint: completed Round 0; resume starts acquisition for Round 1"
echo "  cost 1/50: no-T, alpha=0.0, alpha=0.1"
echo "  cost 1/100: alpha=0.0, alpha=0.1"
echo "  cost 1/20 and the other nine running jobs: excluded"
echo "  required ISO.py sha256: $EXPECTED_ISO_SHA"

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting: $job_path"
    pjsub "$job_path"
  done
else
  echo "Dry run only. No resume job was submitted."
  echo "Review all five jobs before using SUBMIT=1 CONFIRM_SUBMIT=YES."
fi

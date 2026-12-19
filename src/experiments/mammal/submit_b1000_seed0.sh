#!/bin/bash
# Generate 13 Mammal B=1000, seed-0 ablation/cost jobs (alpha=0.0/0.1).
# ISOAL is intentionally excluded.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

if [[ -n "${BUDGET:-}" && "$BUDGET" != "1000" ]]; then
  echo "submit_b1000_seed0.sh requires BUDGET=1000, got $BUDGET" >&2
  exit 2
fi

export BUDGET=1000
export BUDGET_ROOT="${B1000_ROOT:-$SRC_DIR/result/B_1000}"
export CONFIG_SCOPE=ablation_alphas

exec bash "$EXPERIMENT_DIR/submit_b500_seed0.sh" "$@"

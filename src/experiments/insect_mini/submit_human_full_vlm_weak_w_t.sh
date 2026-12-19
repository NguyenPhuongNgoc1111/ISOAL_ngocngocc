#!/bin/bash
# Compatibility entry point for Human-Full + VLM-Weak with T on Insect-mini.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"

case "$TRANSITION_ALPHA" in
  0.0) VARIANT="alpha0p0" ;;
  0.1) VARIANT="alpha0p1" ;;
  *)
    echo "TRANSITION_ALPHA must be 0.0 or 0.1; got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac

VARIANTS="$VARIANT" \
bash "$EXPERIMENT_DIR/submit_human_full_vlm_weak_variants.sh"

#!/usr/bin/env bash
# Wrapper for scripts/system_eval/run_model_comparison_attribute.py that
# writes a start/end summary log, so a record exists even if the Python
# script fails before creating its own run directory.
#
# Edit SCENARIO, MODELS and EXTRA_ARGS below, or pass arguments:
#   ./run_model_comparison_attribute.sh cscas --models xgboost torch_nn
#
# The Python script resumes the latest matching run and skips every
# (condition, model, scenario) combination that already has a compare_*.json.
# Pass --force only to redo everything, for example after changing a model's
# hyperparameters.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$REPO_ROOT"

SCENARIO="${1:-cscas}"
if [[ $# -gt 0 ]]; then shift; fi
MODELS=(logreg rf mlp xgboost torch_nn rf_gpu)
EXTRA_ARGS=("$@")

LOG_DIR="$REPO_ROOT/artifacts/logs/run_model_comparison_attribute"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/$(date -u +%Y%m%d_%H%M%S)_${SCENARIO}.log"

{
  echo "=== run_model_comparison_attribute started $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "PID: $$"
  echo "scenario: $SCENARIO"
  echo "models: ${MODELS[*]}"
  echo "extra args: ${EXTRA_ARGS[*]}"
  echo

  python3 src/thesis/scripts/system_eval/run_model_comparison_attribute.py \
    "$SCENARIO" \
    --models "${MODELS[@]}" \
    "${EXTRA_ARGS[@]}"
  status=$?

  echo
  echo "=== run_model_comparison_attribute finished $(date -u +%Y-%m-%dT%H:%M:%SZ) (exit=$status) ==="
} 2>&1 | tee "$LOG_FILE"

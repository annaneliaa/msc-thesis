#!/usr/bin/env bash
# Grouping comparison: runs fixed_window.py, time_delta.py, cscas_grouping.py,
# cscas_grouping_sensitivity.py, alertbert_sweep.py and deepcase_sweep.py.
#
# alertbert_sweep.py needs the `alertbert` conda env (graph-tool) and runs via
# `conda run`, so this script does not need to be started from that env. Every
# other step runs in the current interpreter. A failing step does not stop the
# run.
#
# Environment
#   GROUPING_DEVICE  "auto" (default: mps, cuda, then cpu), "cpu", "cuda" or
#                    "mps". Passed to alertbert_sweep.py and deepcase_sweep.py.
#   GROUPING_RUN_FULL_ALERTBERT_SWEEP, GROUPING_RUN_FULL_DEEPCASE_SWEEP
#                    default to "1" (full sweeps). Set to "0" for a smoke test.
#
# Usage: src/thesis/shell-scripts/baselines/grouping/run_grouping.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
GROUPING_DIR="$REPO_ROOT/src/thesis/baselines/grouping"
cd "$GROUPING_DIR"

PYTHON="python3"
LOG_DIR="$GROUPING_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/grouping_run_$(date +%Y%m%d_%H%M%S).log"

export GROUPING_DEVICE="${GROUPING_DEVICE:-auto}"
export GROUPING_RUN_FULL_ALERTBERT_SWEEP="${GROUPING_RUN_FULL_ALERTBERT_SWEEP:-1}"
export GROUPING_RUN_FULL_DEEPCASE_SWEEP="${GROUPING_RUN_FULL_DEEPCASE_SWEEP:-1}"

run_step() {
    local label="$1"
    shift
    echo ""
    echo "--- $label started at $(date) ---"
    local start end status
    start=$(date +%s)
    "$@"
    status=$?
    end=$(date +%s)
    echo "--- $label finished at $(date) (exit=$status, $((end - start))s) ---"
    return 0  # never abort the batch on a single step's failure
}

{
    echo "=== Grouping run started at $(date) ==="
    echo "GROUPING_DEVICE=$GROUPING_DEVICE GROUPING_RUN_FULL_ALERTBERT_SWEEP=$GROUPING_RUN_FULL_ALERTBERT_SWEEP GROUPING_RUN_FULL_DEEPCASE_SWEEP=$GROUPING_RUN_FULL_DEEPCASE_SWEEP"

    run_step "fixed_window.py" "$PYTHON" fixed_window.py
    run_step "time_delta.py" "$PYTHON" time_delta.py
    run_step "cscas_grouping.py" "$PYTHON" cscas_grouping.py
    run_step "cscas_grouping_sensitivity.py" "$PYTHON" cscas_grouping_sensitivity.py

    export KMP_DUPLICATE_LIB_OK=TRUE
    run_step "alertbert_sweep.py" conda run -n thesis-alertbert --no-capture-output \
        "$PYTHON" alertbert_sweep.py

    run_step "deepcase_sweep.py" "$PYTHON" deepcase_sweep.py

    run_step "notebook execution" "$PYTHON" -m jupyter nbconvert \
        --to notebook --execute --inplace \
        ../../notebooks/baselines/grouping_comparison.ipynb

    echo ""
    echo "=== Grouping run finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"

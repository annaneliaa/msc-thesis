#!/usr/bin/env bash
# AIT-ADS anomaly baselines (ait_ads_anomaly.py: OneClassSVM,
# ait_ads_anomaly_iforest.py: IsolationForest). Each script loops over every
# scenario and grouping method with the shared split. Unlike the classifiers,
# these also give a result for harrison, santos and russellmitchell, because
# their single-class guard checks the test side only.
#
# alertbert grouping needs the `alertbert` conda env (graph-tool). It also
# needs sklearn. CPU only.
#
# A failing script does not stop the run.
#
# Environment: AIT_ADS_SCENARIOS and AIT_ADS_GROUPING_METHODS restrict the run.
#
# Usage: src/thesis/shell-scripts/baselines/run_ait_ads_anomaly.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

PYTHON="python3"
LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ait_ads_anomaly_$(date +%Y%m%d_%H%M%S).log"

export AIT_ADS_SCENARIOS="${AIT_ADS_SCENARIOS:-}"  # empty = every AIT-ADS scenario
NON_ALERTBERT_METHODS="${AIT_ADS_GROUPING_METHODS:-fixed_window,time_delta,cscas_grouping,deepcase}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//alertbert/}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//,,/,}"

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
    echo "=== AIT-ADS anomaly baseline run started at $(date) ==="
    echo "AIT_ADS_SCENARIOS=${AIT_ADS_SCENARIOS:-<all>}"
    echo "Non-alertbert grouping methods (plain venv): $NON_ALERTBERT_METHODS"

    for script in ait_ads_anomaly.py ait_ads_anomaly_iforest.py; do
        AIT_ADS_GROUPING_METHODS="$NON_ALERTBERT_METHODS" \
            run_step "$script (fixed_window/time_delta/cscas_grouping/deepcase)" "$PYTHON" "$script"
        run_step "$script (alertbert)" \
            env AIT_ADS_GROUPING_METHODS=alertbert conda run -n thesis-alertbert --no-capture-output \
            "$PYTHON" "$script"
    done

    echo ""
    echo "=== AIT-ADS anomaly baseline run finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"

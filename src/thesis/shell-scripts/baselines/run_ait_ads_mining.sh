#!/usr/bin/env bash
# AIT-ADS mining baselines: ait_ads_mining.py (RF, LogReg and XGBoost on the
# mined matrix), ait_ads_mining_anomaly.py (OneClassSVM) and
# ait_ads_mining_anomaly_iforest.py (IsolationForest, 5 seeds). Each script
# loops over every scenario and grouping method with the shared split.
# Results are resumable per model.
#
# ait_ads_mining.py has the same train-side single-class guard as
# ait_ads_rf.py (so it skips harrison, santos and russellmitchell). The anomaly
# scripts only check the test side.
#
# AIT_ADS_MINING_MODE selects the mining tree (see _mining_modes.py), as
# CSCAS_MINING_MODE does in run_cscas_mining.sh:
#   single_tree  default config.
#   two_tree     adds a deeper attack-facing tree. The anomaly scripts also
#                discard attack-leaning patterns in this mode. Results are
#                written to "_twotree"-suffixed files. Roughly doubles runtime.
#
# CPU only. alertbert grouping needs the `alertbert` conda env (graph-tool,
# sklearn, xgboost). A failing script does not stop the run.
#
# Environment: AIT_ADS_SCENARIOS and AIT_ADS_GROUPING_METHODS restrict the run.
#
# Usage: src/thesis/shell-scripts/baselines/run_ait_ads_mining.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

PYTHON="python3"
LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ait_ads_mining_$(date +%Y%m%d_%H%M%S).log"

export AIT_ADS_SCENARIOS="${AIT_ADS_SCENARIOS:-}"  # empty = every AIT-ADS scenario
NON_ALERTBERT_METHODS="${AIT_ADS_GROUPING_METHODS:-fixed_window,time_delta,cscas_grouping,deepcase}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//alertbert/}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//,,/,}"

MINING_MODES=(single_tree two_tree)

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
    echo "=== AIT-ADS mining baseline run started at $(date) ==="
    echo "AIT_ADS_SCENARIOS=${AIT_ADS_SCENARIOS:-<all>}"
    echo "Non-alertbert grouping methods (plain venv): $NON_ALERTBERT_METHODS"
    echo "Mining tree modes: ${MINING_MODES[*]}"

    for mode in "${MINING_MODES[@]}"; do
        export AIT_ADS_MINING_MODE="$mode"
        for script in ait_ads_mining.py ait_ads_mining_anomaly.py ait_ads_mining_anomaly_iforest.py; do
            AIT_ADS_GROUPING_METHODS="$NON_ALERTBERT_METHODS" \
                run_step "$script (AIT_ADS_MINING_MODE=$mode, fixed_window/time_delta/cscas_grouping/deepcase)" "$PYTHON" "$script"
            run_step "$script (AIT_ADS_MINING_MODE=$mode, alertbert)" \
                env AIT_ADS_MINING_MODE="$mode" AIT_ADS_GROUPING_METHODS=alertbert conda run -n thesis-alertbert --no-capture-output \
                "$PYTHON" "$script"
        done
    done

    echo ""
    echo "=== AIT-ADS mining baseline run finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"

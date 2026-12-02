#!/usr/bin/env bash
# CSCAS mining baselines: cscas_mining.py (RF, LogReg and XGBoost on the same
# mined feature matrix), then cscas_mining_anomaly.py and
# cscas_mining_anomaly_iforest.py. Results are written to cscas_mining.json,
# cscas_mining_logreg.json and cscas_mining_xgboost.json (and the anomaly
# equivalents), and a model whose result file exists is skipped. CSCAS_FORCE=1
# recomputes everything.
#
# CSCAS_MINING_MODE selects the mining tree:
#   single_tree  default config.
#   two_tree     adds a deeper attack-facing tree (see
#                _mining_modes.mining_attribute_config). Results go to
#                "_twotree"-suffixed files. Roughly doubles runtime.
#
# Usage: src/thesis/shell-scripts/baselines/run_cscas_mining.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

PYTHON="python3"
LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/cscas_mining_$(date +%Y%m%d_%H%M%S).log"

export CSCAS_FORCE="${CSCAS_FORCE:-0}"

MINING_MODES=(single_tree two_tree)

{
    echo "=== CSCAS mining-classifier baseline run started at $(date) ==="
    echo "CSCAS_FORCE=$CSCAS_FORCE"

    # Both feature schemas (base, full) x both mining tree modes
    # (single_tree, two_tree). Each run sweeps both eval sets internally
    # (subsample + full test) and is resumable, cscas_mining.py exits
    # before the mining pass when all its result files for that (schema,
    # mode) combo already exist (CSCAS_FORCE=1 overrides).
    overall_start=$(date +%s)
    for mode in "${MINING_MODES[@]}"; do
        for schema in base full; do
            echo ""
            echo "--- CSCAS_MINING_MODE=$mode, CSCAS_SCHEMA=$schema started at $(date) ---"
            start=$(date +%s)
            env CSCAS_MINING_MODE="$mode" CSCAS_SCHEMA="$schema" "$PYTHON" cscas_mining.py
            status=$?
            end=$(date +%s)
            echo "--- CSCAS_MINING_MODE=$mode, CSCAS_SCHEMA=$schema finished (exit=$status, $((end - start))s) ---"
        done
    done
    overall_end=$(date +%s)

    echo ""
    echo "=== CSCAS mining-classifier baseline run finished at $(date) ($((overall_end - overall_start))s) ==="
} 2>&1 | tee "$LOG_FILE"

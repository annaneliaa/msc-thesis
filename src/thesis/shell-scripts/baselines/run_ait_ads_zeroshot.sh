#!/usr/bin/env bash
# Zero-shot LLM baseline on AIT-ADS: runs ait_ads_zeroshot.py once per model in
# MODELS. The script loops over every scenario and grouping method itself.
# alertbert grouping needs the `alertbert` conda env (graph-tool) and runs
# separately via `conda run`.
#
# ait_ads_zeroshot.py has QUICK_SANITY_CHECK = False. Set it to True for a
# smoke run on a few rows per scenario.
#
# Requires a running Ollama server reachable from this machine. Each model in
# MODELS is pulled through Ollama's HTTP API (POST /api/pull) before its run.
# A failing model does not stop the sweep.
#
# Environment: AIT_ADS_SCENARIOS and AIT_ADS_GROUPING_METHODS restrict the run.
#
# Usage: src/thesis/shell-scripts/baselines/run_ait_ads_zeroshot.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ait_ads_zeroshot_sweep_$(date +%Y%m%d_%H%M%S).log"

OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export AIT_ADS_SCENARIOS="${AIT_ADS_SCENARIOS:-}"  # empty = every AIT-ADS scenario
NON_ALERTBERT_METHODS="${AIT_ADS_GROUPING_METHODS:-fixed_window,time_delta,cscas_grouping,deepcase}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//alertbert/}"
NON_ALERTBERT_METHODS="${NON_ALERTBERT_METHODS//,,/,}"

MODELS=(
    "llama3.1:8b"
    "llama3.1:70b"
    "qwen2.5:7b"
    "qwen2.5:72b"
)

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
    return 0  # never abort the sweep on a single model's failure
}

ollama_pull() {
    local model="$1"
    curl -sf -X POST "$OLLAMA_HOST/api/pull" \
        -d "{\"name\": \"$model\", \"stream\": false}"
}

{
    echo "=== AIT-ADS zero-shot sweep started at $(date) ==="
    echo "Models: ${MODELS[*]}"
    echo "Ollama host: $OLLAMA_HOST"
    echo "Scenarios: ${AIT_ADS_SCENARIOS:-<all>}"
    echo "Non-alertbert grouping methods (plain venv): $NON_ALERTBERT_METHODS"

    for model in "${MODELS[@]}"; do
        run_step "ollama pull $model" ollama_pull "$model"
        AIT_ADS_GROUPING_METHODS="$NON_ALERTBERT_METHODS" \
            run_step "ait_ads_zeroshot.py ($model, fixed_window/time_delta/cscas_grouping/deepcase)" \
            env OLLAMA_MODEL="$model" python ait_ads_zeroshot.py
        run_step "ait_ads_zeroshot.py ($model, alertbert)" \
            env OLLAMA_MODEL="$model" AIT_ADS_GROUPING_METHODS=alertbert \
            conda run -n thesis-alertbert --no-capture-output python ait_ads_zeroshot.py
    done

    echo ""
    echo "=== AIT-ADS zero-shot sweep finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"

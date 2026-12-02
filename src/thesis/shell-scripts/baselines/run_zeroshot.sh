#!/usr/bin/env bash
# Zero-shot LLM baseline on CSCAS: runs cscas_zeroshot.py once per model in
# MODELS.
#
# cscas_zeroshot.py has QUICK_SANITY_CHECK = True, which evaluates only 50
# rows. Set it to False for the full 20,000-row eval subsample.
#
# Requires a running Ollama server reachable from this machine. Each model in
# MODELS is pulled through Ollama's HTTP API (POST /api/pull), which blocks
# until the pull finishes and so also checks that Ollama is reachable. A
# failing model does not stop the sweep.
#
# Usage: src/thesis/shell-scripts/baselines/run_zeroshot.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/zeroshot_sweep_$(date +%Y%m%d_%H%M%S).log"

OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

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
    echo "=== Zero-shot sweep started at $(date) ==="
    echo "Models: ${MODELS[*]}"
    echo "Ollama host: $OLLAMA_HOST"

    for model in "${MODELS[@]}"; do
        run_step "ollama pull $model" ollama_pull "$model"
        run_step "cscas_zeroshot.py ($model)" env OLLAMA_MODEL="$model" python cscas_zeroshot.py
    done

    echo ""
    echo "=== Zero-shot sweep finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"
#!/usr/bin/env bash
# AIT-ADS BERT and SecureBERT baselines (ait_ads_bert.py,
# ait_ads_securebert.py). Each script loops over every scenario and grouping
# method.
#
# Fine-tuning needs the plain environment (transformers, torch) but alertbert
# grouping needs the `alertbert` conda env (graph-tool), and each script does
# both in one process. So each script runs twice: once for fixed_window,
# time_delta, cscas_grouping and deepcase, and once for alertbert via
# `conda run -n alertbert`. The alertbert env must also have transformers,
# datasets and torch installed.
#
# ait_ads_zeroshot.py is run by run_ait_ads_zeroshot.sh because it needs a
# local Ollama server.
#
# Environment
#   AIT_ADS_SCENARIOS, AIT_ADS_GROUPING_METHODS  restrict the run.
#   AIT_ADS_CLASS_WEIGHTED_POOL_CAP              cap on the class-weighted
#       pool (default 15000, "none" removes it, which is about 100x slower).
#   AIT_ADS_REQUIRE_GPU=1                        abort if torch sees neither
#       mps nor cuda, instead of fine-tuning on CPU.
#
# A failing script does not stop the run.
#
# Usage: src/thesis/shell-scripts/baselines/run_ait_ads_bert_securebert.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BASELINES_DIR="$REPO_ROOT/src/thesis/baselines"
cd "$BASELINES_DIR"

PYTHON="python3"
LOG_DIR="$BASELINES_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ait_ads_bert_securebert_$(date +%Y%m%d_%H%M%S).log"

export AIT_ADS_QUICK_SANITY_CHECK=0
# Default matches ait_ads_bert.py's own default (15000), this only needs to
# be here at all so a caller's explicit override (including "none" for
# uncapped) is visible in the summary line below. An unset var would work
# the same via the Python-side default.
export AIT_ADS_CLASS_WEIGHTED_POOL_CAP="${AIT_ADS_CLASS_WEIGHTED_POOL_CAP:-15000}"
export AIT_ADS_REQUIRE_GPU="${AIT_ADS_REQUIRE_GPU:-0}"
export AIT_ADS_SCENARIOS="${AIT_ADS_SCENARIOS:-}"  # empty = every AIT-ADS scenario
# Non-alertbert methods run in whatever env this script itself is invoked
# with. Alertbert always runs separately via conda run below, so it's
# excluded here regardless of what AIT_ADS_GROUPING_METHODS the caller set.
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
    echo "=== AIT-ADS BERT/SecureBERT run started at $(date) ==="
    echo "AIT_ADS_QUICK_SANITY_CHECK=$AIT_ADS_QUICK_SANITY_CHECK AIT_ADS_CLASS_WEIGHTED_POOL_CAP=$AIT_ADS_CLASS_WEIGHTED_POOL_CAP AIT_ADS_REQUIRE_GPU=$AIT_ADS_REQUIRE_GPU AIT_ADS_SCENARIOS=${AIT_ADS_SCENARIOS:-<all>}"
    echo "Non-alertbert grouping methods (plain venv): $NON_ALERTBERT_METHODS"

    AIT_ADS_GROUPING_METHODS="$NON_ALERTBERT_METHODS" \
        run_step "ait_ads_bert.py (fixed_window/time_delta/cscas_grouping/deepcase)" "$PYTHON" ait_ads_bert.py
    AIT_ADS_GROUPING_METHODS="$NON_ALERTBERT_METHODS" \
        run_step "ait_ads_securebert.py (fixed_window/time_delta/cscas_grouping/deepcase)" "$PYTHON" ait_ads_securebert.py

    run_step "ait_ads_bert.py (alertbert)" \
        env AIT_ADS_GROUPING_METHODS=alertbert conda run -n thesis-alertbert --no-capture-output \
        "$PYTHON" ait_ads_bert.py
    run_step "ait_ads_securebert.py (alertbert)" \
        env AIT_ADS_GROUPING_METHODS=alertbert conda run -n thesis-alertbert --no-capture-output \
        "$PYTHON" ait_ads_securebert.py

    echo ""
    echo "=== AIT-ADS BERT/SecureBERT run finished at $(date) ==="
} 2>&1 | tee "$LOG_FILE"

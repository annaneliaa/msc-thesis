#!/usr/bin/env bash
#
# Fresh thesis Table 5.9 on AIT-ADS (thesis.system_eval.ait_ads_table59):
# mixed groups kept in the test set, alert-level + group-level scores with
# flag-everything next to them, no hour_of_day. All 5 groupings x every
# scenario x {rf, logreg, xgboost} x {random, class_weighted} x {none, mined}
# x 5 seeds, into ONE run folder:
#   1. fixed_window, time_delta, cscas_grouping, deepcase in the container's python;
#   2. alertbert through the thesis-alertbert conda env (graph-tool), if present;
#   3. the summary tables.
#
# Output: artifacts/experiments/ait_ads_table59/<ts>/ ; logs: artifacts/logs/ait_ads_table59/
#
# Usage (on the DGX):
#   src/thesis/shell-scripts/paper/run_ait_ads_table59.sh
#   KEEP_HOUR=1 src/thesis/shell-scripts/paper/run_ait_ads_table59.sh   # thesis features
# Smoke test:
#   SMOKE=1 src/thesis/shell-scripts/paper/run_ait_ads_table59.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

CONDA_ENV="${THESIS_CONDA_ENV:-thesis}"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV" 2>/dev/null \
    || echo "  [warn] 'conda activate $CONDA_ENV' failed -- using $(command -v python)" >&2
fi
if ! python -c "import thesis, sklearn, xgboost, pandas" 2>/dev/null; then
  echo "FATAL: active python ($(command -v python)) can't import thesis/sklearn/xgboost/pandas." >&2
  exit 1
fi

SEEDS="${SEEDS:-0 1 2 3 4}"
KEEP_HOUR="${KEEP_HOUR:-0}"
SMOKE="${SMOKE:-0}"
ALERTBERT_ENV="${ALERTBERT_ENV:-thesis-alertbert}"

TS="$(date -u +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/artifacts/experiments/ait_ads_table59/$TS}"
LOG_DIR="$REPO_ROOT/artifacts/logs/ait_ads_table59"
mkdir -p "$LOG_DIR"

SCRIPT="$REPO_ROOT/src/thesis/scripts/system_eval/run_ait_ads_table59.py"
# shellcheck disable=SC2206
common=(--seeds $SEEDS --out-dir "$OUT_DIR")
[[ "$KEEP_HOUR" -eq 1 ]] && common+=(--keep-hour)
if [[ "$SMOKE" -eq 1 ]]; then
  common=(--seeds 0 --scenarios fox --out-dir "$OUT_DIR")
  [[ "$KEEP_HOUR" -eq 1 ]] && common+=(--keep-hour)
  plain=(cscas_grouping)
else
  plain=(fixed_window time_delta cscas_grouping deepcase)
fi

echo "Output: $OUT_DIR"
status=0
log="$LOG_DIR/${TS}_main.log"
echo "[1/3] ${plain[*]} -> $log"
python -u "$SCRIPT" --groupings "${plain[@]}" "${common[@]}" >"$log" 2>&1 || { echo "  FAILED — see $log"; status=1; }

if [[ "$SMOKE" -ne 1 ]]; then
  log="$LOG_DIR/${TS}_alertbert.log"
  if command -v conda >/dev/null 2>&1 && conda env list | grep -q "^$ALERTBERT_ENV "; then
    echo "[2/3] alertbert ($ALERTBERT_ENV) -> $log"
    conda run -n "$ALERTBERT_ENV" --no-capture-output python -u "$SCRIPT" --groupings alertbert "${common[@]}" \
      >"$log" 2>&1 || { echo "  FAILED — see $log"; status=1; }
  else
    echo "[2/3] alertbert skipped: conda env $ALERTBERT_ENV not found"
  fi
fi

echo "[3/3] summary"
python -u "$SCRIPT" --summarize-only --out-dir "$OUT_DIR" >"$LOG_DIR/${TS}_summary.log" 2>&1 \
  || { echo "  FAILED — see $LOG_DIR/${TS}_summary.log"; status=1; }
echo "Saved → $OUT_DIR"
exit $status

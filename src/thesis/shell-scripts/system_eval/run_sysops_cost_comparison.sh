#!/usr/bin/env bash
# Operational cost comparison: runs temporal_decay (never retrain),
# rolling_walk_forward (always retrain) and monitor_drift (observe-only) back
# to back, each narrowed to one config: mining setting gr3_md1_mda4_rounds2,
# granularity 0.05, model rf, no baseline row, no SHAP/LIME. The three land on
# comparable fast-route, funnel and adaptation-cost columns (see
# experiments._shared.fast_route_and_funnel).
#
# This is separate from run_temporal_decay.sh, run_rolling_walk_forward.sh and
# run_monitor_drift.sh, which run the full {xgboost, rf} x {0.1, 0.05} grid.
# The mining setting and source_split_mode are the same, so this run's
# rf/0.05 point matches the corresponding cell of those runs.
#
# Monitor Attached is not included, because it needs thresholds selected from
# the monitor_drift output. Run it afterwards with run_monitor_attached.sh,
# setting its GRANULARITIES and MODELS arrays to (0.05) and (rf).
#
# Each step mirrors its output to results/sys-eval/ as usual. This script also
# copies this run's three outputs to results/sys-ops/<step>/cscas/<ts>/.
#
# Usage: run_sysops_cost_comparison.sh

set -uo pipefail

CONDA_ENV="${THESIS_CONDA_ENV:-thesis}"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV" 2>/dev/null \
    || echo "  [warn] 'conda activate $CONDA_ENV' failed -- using $(command -v python)" >&2
fi

SCENARIO="cscas"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MINING_SETTINGS="$REPO_ROOT/src/thesis/configs/monitor_eda_mining_setting.yaml"
GRANULARITY="0.05"
MODEL="rf"
SOURCE_SPLIT_MODE="baseline_split"
THRESHOLD_MODE="fixed"
MONITOR_CONSECUTIVE_WINDOWS="3"
MONITOR_MIN_SAMPLES_SIGNAL_2="30"
# Re-mine instead of loading cached schemas (on by default): on a cache hit
# temporal_decay / rolling_walk_forward log the cache-load time as
# mining_wall_s (~0 s), so the mining cost would not be measured.
# monitor_drift always mines fresh. FORCE_REMINE=0 to reuse the cache.
FORCE_REMINE="${FORCE_REMINE:-1}"
force_args=()
[[ "$FORCE_REMINE" -eq 1 ]] && force_args=(--force)

LOG_DIR="$REPO_ROOT/artifacts/logs/sysops_cost_comparison"
SYSOPS_RESULTS_DIR="$REPO_ROOT/results/sys-ops"
mkdir -p "$LOG_DIR"
RUN_TS="$(date -u +%Y%m%d_%H%M%S)"

total=0
failed=()

run_step() {
  local name="$1"
  shift
  total=$((total + 1))
  local log_file="$LOG_DIR/${RUN_TS}_${name}.log"
  echo "[$total] $name"
  # -u: unbuffered stdout, see run_monitor_drift.sh for why this matters
  # when redirecting to a log file.
  python -u "$@" >"$log_file" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "    FAILED — see $log_file"
    failed+=("$name")
    return
  fi
  echo "    OK — see $log_file"

  # Every experiment script prints its own "[<scenario>] <Name> results →
  # <out_dir>" line right before exiting, pull that path out rather than
  # re-deriving it (glob-guessing the newest artifacts/ subdir could grab a
  # concurrent, unrelated run).
  local out_dir
  out_dir="$(grep -o "results → .*" "$log_file" | tail -n 1 | sed 's/^results → //')"
  if [[ -z "$out_dir" || ! -d "$out_dir" ]]; then
    echo "    [warn] couldn't find this step's output dir in the log -- skipping results/sys-ops copy"
    return
  fi
  local dest="$SYSOPS_RESULTS_DIR/$name/$SCENARIO/$(basename "$out_dir")"
  mkdir -p "$(dirname "$dest")"
  cp -r "$out_dir" "$dest"
  echo "    Copied → $dest"
}

run_step temporal_decay \
  "$REPO_ROOT/src/thesis/scripts/system_eval/run_temporal_decay.py" \
  "$SCENARIO" \
  --mining-settings "$MINING_SETTINGS" \
  --granularities "$GRANULARITY" \
  --models "$MODEL" \
  --no-baseline \
  --source-split-mode "$SOURCE_SPLIT_MODE" \
  --threshold-mode "$THRESHOLD_MODE" \
  --no-explanations \
  "${force_args[@]}"

run_step rolling_walk_forward \
  "$REPO_ROOT/src/thesis/scripts/system_eval/run_rolling_walk_forward.py" \
  "$SCENARIO" \
  --mining-settings "$MINING_SETTINGS" \
  --granularities "$GRANULARITY" \
  --models "$MODEL" \
  --no-baseline \
  --source-split-mode "$SOURCE_SPLIT_MODE" \
  --threshold-mode "$THRESHOLD_MODE" \
  --no-explanations \
  "${force_args[@]}"

run_step monitor_drift \
  "$REPO_ROOT/src/thesis/scripts/system_eval/run_monitor_drift.py" \
  "$SCENARIO" \
  --mining-settings "$MINING_SETTINGS" \
  --granularities "$GRANULARITY" \
  --models "$MODEL" \
  --no-baseline \
  --source-split-mode "$SOURCE_SPLIT_MODE" \
  --threshold-mode "$THRESHOLD_MODE" \
  --monitor-consecutive-windows "$MONITOR_CONSECUTIVE_WINDOWS" \
  --monitor-min-samples-signal-2 "$MONITOR_MIN_SAMPLES_SIGNAL_2"

echo
echo "============================================================"
echo "  SYSOPS COST COMPARISON SUMMARY: $((total - ${#failed[@]}))/$total succeeded"
echo "============================================================"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed steps:"
  for name in "${failed[@]}"; do
    echo "  - $name"
  done
  exit 1
fi

echo
echo "Next: run 03_monitor_signal_drift.ipynb sections 1-9 against this"
echo "monitor_drift run, pick psi_threshold/cal_threshold from Analysis 3,"
echo "then run Monitor Attached manually (see this script's header comment)."

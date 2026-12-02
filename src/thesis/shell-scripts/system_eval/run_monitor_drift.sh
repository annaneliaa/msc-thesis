#!/usr/bin/env bash
# Drift-monitor evaluation (observe-only): for each scenario, runs
# run_monitor_drift.py over MINING_SETTINGS x GRANULARITIES x MODELS, plus a
# baseline row per (granularity, model). The scope matches run_temporal_decay.sh
# and run_rolling_walk_forward.sh so the experiments can be overlaid: mining
# setting gr3_md1_mda4_rounds2 (two_tree), models xgboost and rf, granularities
# 0.1 and 0.05, and a source window anchored to the CSCAS baseline split.
#
# Each config is mined and fitted once on W_src's train split (symbolic configs
# also build a deployment-scoped DynamicSchema from that pass), then the frozen
# schema and model are walked forward one window at a time. The monitor logs
# every signal and alarm but never retrains or remines. Mining is not cached
# here, so symbolic configs mine fresh on every run.
#
# CONSECUTIVE_WINDOWS and MIN_SAMPLES_SIGNAL_2 are required arguments. They
# define what counts as "elevated" in the log, and a later threshold sweep
# cannot go below MIN_SAMPLES_SIGNAL_2 without rerunning.
#
# Usage: run_monitor_drift.sh <consecutive_windows> <min_samples_signal_2>
# Example: run_monitor_drift.sh 3 30

set -uo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <consecutive_windows> <min_samples_signal_2>" >&2
  echo "  e.g. $0 3 30" >&2
  exit 1
fi
MONITOR_CONSECUTIVE_WINDOWS="$1"
MONITOR_MIN_SAMPLES_SIGNAL_2="$2"

# Don't rely on the caller's shell already having `alert-triage` active, activate
# it explicitly so this script works the same from a cron job, CI, or a
# terminal that's sitting in base/another env.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

SCENARIOS=(cscas)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MINING_SETTINGS="$REPO_ROOT/src/thesis/configs/monitor_eda_mining_setting.yaml"
read -r -a GRANULARITIES <<< "${GRANULARITIES:-0.1 0.05}"
MODELS=(xgboost rf)
SOURCE_SPLIT_MODE="baseline_split"  # anchors W_src to the CSCAS baseline's own train/test boundary
THRESHOLD_MODE="fixed"  # or "calibrated_recall" -- keep in sync with the other experiment scripts
CALIBRATED_RECALL_TARGET="0.90"  # only used when THRESHOLD_MODE=calibrated_recall

LOG_DIR="$REPO_ROOT/artifacts/logs/monitor_drift"
mkdir -p "$LOG_DIR"
RUN_TS="$(date -u +%Y%m%d_%H%M%S)"

total=0
failed=()

for scenario in "${SCENARIOS[@]}"; do
  total=$((total + 1))
  log_file="$LOG_DIR/${RUN_TS}_${scenario}.log"

  echo "[$total] $scenario"

  if [[ ! -f "$MINING_SETTINGS" ]]; then
    echo "    FAILED — no mining-settings grid at $MINING_SETTINGS"
    failed+=("$scenario")
    continue
  fi

  # Built up incrementally (rather than expanding a possibly-empty array)
  # since "${empty_array[@]}" errors under `set -u` on bash <4.4, macOS's
  # default /usr/bin/bash is 3.2.
  # -u: unbuffered stdout, without it, redirecting to $log_file makes
  # Python fully block-buffer stdout (prints only flush every ~8KB or at
  # exit) while warnings.warn() writes straight to unbuffered stderr, so the
  # log looks stuck spewing only warnings for the whole run with none of the
  # "[n/4] ..."/"Saved →" progress prints showing up until process exit.
  cmd=(python -u "$REPO_ROOT/src/thesis/scripts/system_eval/run_monitor_drift.py" \
    "$scenario" \
    --mining-settings "$MINING_SETTINGS" \
    --granularities "${GRANULARITIES[@]}" \
    --models "${MODELS[@]}" \
    --source-split-mode "$SOURCE_SPLIT_MODE" \
    --threshold-mode "$THRESHOLD_MODE" \
    --monitor-consecutive-windows "$MONITOR_CONSECUTIVE_WINDOWS" \
    --monitor-min-samples-signal-2 "$MONITOR_MIN_SAMPLES_SIGNAL_2")
  if [[ "$THRESHOLD_MODE" == "calibrated_recall" ]]; then
    cmd+=(--calibrated-recall-target "$CALIBRATED_RECALL_TARGET")
  fi

  "${cmd[@]}" >"$log_file" 2>&1

  if [[ $? -ne 0 ]]; then
    echo "    FAILED — see $log_file"
    failed+=("$scenario")
  else
    grep -E "Monitor drift results|Saved →" "$log_file" | tail -n 5 | sed 's/^/    /'
  fi
done

echo
echo "============================================================"
echo "  MONITOR DRIFT SUMMARY: $((total - ${#failed[@]}))/$total succeeded"
echo "============================================================"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed scenarios:"
  for scenario in "${failed[@]}"; do
    echo "  - $scenario"
  done
  exit 1
fi

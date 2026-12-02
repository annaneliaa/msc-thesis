#!/usr/bin/env bash
# Monitor Attached: for each scenario, runs run_monitor_attached.py over the
# grid MINING_SETTINGS x GRANULARITIES x MODELS. The scope matches
# run_temporal_decay.sh, run_rolling_walk_forward.sh and run_monitor_drift.sh
# so the four experiments can be overlaid: mining setting gr3_md1_mda4_rounds2
# (two_tree), models xgboost and rf, granularities 0.1 and 0.05, and a source
# window anchored to the CSCAS baseline split (source_split_mode=baseline_split).
# Only feature_set "symbolic" produces a DynamicSchema, so only those configs
# run.
#
# Each config is mined and fitted once on W_src's train split, as in
# run_monitor_drift.py, then walked forward one window at a time. Unlike
# run_monitor_drift.py, a sustained signal retrains or remines in place. Every
# horizon is timed (serving cost, workload funnel), and each retrain or remine
# event is timed and compared with the schema it replaced.
#
# The thresholds are required arguments because they gate real retrain and
# remine actions: use the values selected by the threshold sweep.
#
# Usage
#   run_monitor_attached.sh <psi_threshold> <cal_threshold> <consecutive_windows> <min_samples_signal_2>
# Example
#   run_monitor_attached.sh 0.15 0.12 3 30
#
# TRIGGER (env, default "feedback") selects what acts: analyst-feedback
# precision (FEEDBACK_CONSECUTIVE_WINDOWS in a row triggers FEEDBACK_ACTION),
# or "signals" (the Signal 1/2 table, gated by the thresholds). The other
# decision is still logged every window. "combined": pattern validity
# (PATTERN_LABEL_MODE labels, default audit) triggers REMINE_AND_RETRAIN, else
# feedback precision triggers RETRAIN_ONLY.
#
# Set SCENARIOS, MINING_SETTINGS, GRANULARITIES, MODELS or FEATURE_SETS
# (space-separated) to change what runs.

set -uo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <psi_threshold> <cal_threshold> <consecutive_windows> <min_samples_signal_2>" >&2
  echo "  e.g. $0 0.15 0.12 3 30   (psi/cal from Drift Signal EDA's Analysis 3 sweep)" >&2
  exit 1
fi
PSI_THRESHOLD="$1"
CAL_THRESHOLD="$2"
MONITOR_CONSECUTIVE_WINDOWS="$3"
MONITOR_MIN_SAMPLES_SIGNAL_2="$4"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

SCENARIOS=(cscas)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MINING_SETTINGS="$REPO_ROOT/src/thesis/configs/monitor_eda_mining_setting.yaml"
read -r -a GRANULARITIES <<< "${GRANULARITIES:-0.1 0.05 0.02}"
TRIGGER="${TRIGGER:-feedback}"
FEEDBACK_CONSECUTIVE_WINDOWS="${FEEDBACK_CONSECUTIVE_WINDOWS:-1}"
FEEDBACK_ACTION="${FEEDBACK_ACTION:-REMINE_AND_RETRAIN}"
PATTERN_LABEL_MODE="${PATTERN_LABEL_MODE:-audit}"
# Multiple-testing correction of pattern validity (none|bonferroni).
VALIDITY_CORRECTION="${VALIDITY_CORRECTION:-bonferroni}"
SCHEDULE_ACTION="${SCHEDULE_ACTION:-REMINE_AND_RETRAIN}"
# Label budget (DeepCASE comparison only): UPDATE_LABELS=cumulative_budget,
# INITIAL_BUDGET_MODE=full|stratified|deepcase_items|deepcase_cluster_samples,
# INITIAL_BUDGET_SIZE (stratified), DEEPCASE_ITEMS (parquet), AUDIT_RATE.
UPDATE_LABELS="${UPDATE_LABELS:-window_full}"
INITIAL_BUDGET_MODE="${INITIAL_BUDGET_MODE:-full}"
AUDIT_RATE="${AUDIT_RATE:-0.05}"
AUDIT="${AUDIT:-auto}"  # auto = only under TRIGGER=combined; on/off force it
# TRAIN_FRAC=1.0: train on all of W_src (no held-out window 0), DeepCASE comparison.
TRAIN_FRAC="${TRAIN_FRAC:-0.7}"
read -r -a MODELS <<< "${MODELS:-xgboost rf}"
# FEATURE_SETS: any of baseline symbolic cscas_full cscas_full_symbolic.
# baseline / cscas_full mine nothing, so the monitor can only retrain them.
read -r -a FEATURE_SETS <<< "${FEATURE_SETS:-symbolic}"
SOURCE_SPLIT_MODE="baseline_split"  # anchors W_src to the CSCAS baseline's own train/test boundary
THRESHOLD_MODE="fixed"  # or "calibrated_recall" -- keep in sync with the other experiment scripts
CALIBRATED_RECALL_TARGET="0.90"  # only used when THRESHOLD_MODE=calibrated_recall
LATENCY_SAMPLE_N="200"  # total individually-timed single-alert-group calls per config; 0 disables

LOG_DIR="$REPO_ROOT/artifacts/logs/monitor_attached"
mkdir -p "$LOG_DIR"
RUN_TS="$(date -u +%Y%m%d_%H%M%S)"

total=0
failed=()

for scenario in "${SCENARIOS[@]}"; do
  total=$((total + 1))
  log_file="$LOG_DIR/${RUN_TS}_${scenario}_${TRIGGER}.log"

  echo "[$total] $scenario"

  if [[ ! -f "$MINING_SETTINGS" ]]; then
    echo "    FAILED — no mining-settings grid at $MINING_SETTINGS"
    failed+=("$scenario")
    continue
  fi

  # -u: unbuffered stdout, see run_monitor_drift.sh for why this matters
  # when redirecting to a log file.
  cmd=(python -u "$REPO_ROOT/src/thesis/scripts/system_eval/run_monitor_attached.py" \
    "$scenario" \
    --mining-settings "$MINING_SETTINGS" \
    --granularities "${GRANULARITIES[@]}" \
    --models "${MODELS[@]}" \
    --feature-sets "${FEATURE_SETS[@]}" \
    --source-split-mode "$SOURCE_SPLIT_MODE" \
    --threshold-mode "$THRESHOLD_MODE" \
    --psi-threshold "$PSI_THRESHOLD" \
    --cal-threshold "$CAL_THRESHOLD" \
    --monitor-consecutive-windows "$MONITOR_CONSECUTIVE_WINDOWS" \
    --monitor-min-samples-signal-2 "$MONITOR_MIN_SAMPLES_SIGNAL_2" \
    --trigger "$TRIGGER" \
    --feedback-consecutive-windows "$FEEDBACK_CONSECUTIVE_WINDOWS" \
    --feedback-action "$FEEDBACK_ACTION" \
    --pattern-label-mode "$PATTERN_LABEL_MODE" \
    --validity-correction "$VALIDITY_CORRECTION" \
    --schedule-action "$SCHEDULE_ACTION" \
    --update-labels "$UPDATE_LABELS" \
    --initial-budget-mode "$INITIAL_BUDGET_MODE" \
    --audit-rate "$AUDIT_RATE" \
    --audit "$AUDIT" \
    --train-frac "$TRAIN_FRAC" \
    --latency-sample-n "$LATENCY_SAMPLE_N")
  if [[ -n "${INITIAL_BUDGET_SIZE:-}" ]]; then
    cmd+=(--initial-budget-size "$INITIAL_BUDGET_SIZE")
  fi
  if [[ -n "${DEEPCASE_ITEMS:-}" ]]; then
    cmd+=(--deepcase-items "$DEEPCASE_ITEMS")
  fi
  if [[ "$THRESHOLD_MODE" == "calibrated_recall" ]]; then
    cmd+=(--calibrated-recall-target "$CALIBRATED_RECALL_TARGET")
  fi

  "${cmd[@]}" >"$log_file" 2>&1

  if [[ $? -ne 0 ]]; then
    echo "    FAILED — see $log_file"
    failed+=("$scenario")
  else
    grep -E "Monitor Attached results|Saved →" "$log_file" | tail -n 5 | sed 's/^/    /'
  fi
done

echo
echo "============================================================"
echo "  MONITOR ATTACHED SUMMARY: $((total - ${#failed[@]}))/$total succeeded"
echo "============================================================"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed scenarios:"
  for scenario in "${failed[@]}"; do
    echo "  - $scenario"
  done
  exit 1
fi

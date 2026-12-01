"""
Monitor Attached CLI.

Runs system_eval.monitor_attached.run_monitor_attached_experiment for one
scenario: for each shortlisted symbolic config, mines a schema + Vk and
fits a model once on window 0's train split (identical setup to
run_monitor_drift.py), then walks the schema/model/Vk forward one window
at a time -- but here the monitor's decision is actually acted on: a
sustained covariate-drift signal retrains the current model in place, a
sustained calibration-drift signal remines a new schema+Vk and retrains
against it. Every horizon is timed (fast-route encode+predict cost,
workload-funnel escalation/suppression) and every retrain/remine event is
timed and diffed against the schema it replaced -- see
system_eval/monitor_attached.py's module docstring for the full design.

--psi-threshold/--cal-threshold should be the values selected by Drift
Signal EDA's threshold sweep (03_monitor_signal_drift.ipynb, Analysis 3),
not the untuned module defaults run_monitor_drift.py's logged `elevated`
column used -- pass them explicitly for a real run.

Usage:
  # The parameter grid (configs/screening_mining_settings.yaml) x granularities,
  # with tuned thresholds from the Drift Signal EDA sweep
  python src/thesis/scripts/system_eval/run_monitor_attached.py cscas \\
      --granularities 0.1 0.25 0.5 \\
      --psi-threshold 0.15 --cal-threshold 0.12

  # Override with a hand-built shortlist CSV
  python src/thesis/scripts/system_eval/run_monitor_attached.py cscas \\
      --shortlist my_shortlist.csv --psi-threshold 0.15 --cal-threshold 0.12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from thesis.config import GroupingConfig
from thesis.configs import dataset_for_scenario
from thesis.system_eval.monitor_attached import run_monitor_attached_experiment
from thesis.grouping.group_alerts import CSCAS_PREGROUPED_METHOD
from thesis.schemas.experiments import MonitorAttachedConfig
from thesis.scripts.system_eval._common import (
    build_shortlist_from_mining_grid,
    cache_dir_for,
)

_HERE = Path(__file__).resolve()
_REPO = next(p for p in _HERE.parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(_REPO / "src"))

_DEFAULT_MINING_SETTINGS = (
    _REPO / "src" / "thesis" / "configs" / "screening_mining_settings.yaml"
)

# CSCAS baseline's own train/test boundary (baselines/cscas_base.py's
# split_time) -- mirrors run_temporal_decay.py / run_monitor_drift.py's own
# constant of the same name/value.
_CSCAS_BASELINE_SPLIT_TIME = "2022-01-26 06:23:21+02:00"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor Attached: freeze a schema+model+Vk mined/trained on window "
        "0's train split, then walk forward acting on the monitor's decision at every "
        "horizon -- retraining or remining in place instead of only observing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("scenario", help="Scenario name (e.g. cscas, fox).")
    parser.add_argument(
        "--shortlist",
        type=Path,
        default=None,
        metavar="CSV",
        help=(
            "Pre-built shortlist CSV (feature_set,mining_setting,granularity,model). "
            "Optional -- default is every entry in --mining-settings x --granularities "
            "x --models x --feature-sets."
        ),
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=["baseline", "symbolic", "cscas_full", "cscas_full_symbolic"],
        default=["symbolic"],
        dest="feature_sets",
        help="Feature sets to run (ignored with --shortlist). baseline / cscas_full "
        "mine nothing: the monitor can only retrain them. Default: symbolic",
    )
    parser.add_argument(
        "--granularities",
        nargs="+",
        type=float,
        default=None,
        metavar="FRAC",
        help="Granularities to cross with the mining-settings grid. Required unless --shortlist is given.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg"],
        metavar="MODEL",
        help="Models to cross with the mining-settings grid (ignored with --shortlist). Default: logreg",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        dest="train_frac",
        metavar="FRAC",
        help="W_src (window 0) internal train/test split fraction; 1.0 = train on all "
        "of W_src, no held-out window 0 (DeepCASE comparison). Default: 0.7",
    )
    parser.add_argument(
        "--source-split-mode",
        choices=["window0", "baseline_split"],
        default="window0",
        dest="source_split_mode",
        help=(
            "What the source window W_src is -- identical semantics to "
            "run_monitor_drift.py's flag of the same name. 'baseline_split' lines "
            "this run's horizons up with a monitor_drift.py/temporal_decay.py run "
            "using the same mode. CSCAS only."
        ),
    )
    parser.add_argument(
        "--source-split-time",
        default=None,
        dest="source_split_time",
        metavar="ISO8601",
        help=(
            "Train/test boundary instant for --source-split-mode baseline_split "
            f"(e.g. '{_CSCAS_BASELINE_SPLIT_TIME}'). Defaults to the CSCAS "
            "baseline's split_time when the scenario is cscas."
        ),
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["fixed", "calibrated_recall"],
        default="fixed",
        dest="threshold_mode",
        help="How every decision threshold (initial fit and every retrain/remine) is chosen. Default: fixed (0.5)",
    )
    parser.add_argument(
        "--calibrated-recall-target",
        type=float,
        default=0.90,
        dest="calibrated_recall_target",
        metavar="RECALL",
        help="Recall target for --threshold-mode calibrated_recall. Default: 0.90",
    )
    parser.add_argument(
        "--psi-threshold",
        type=float,
        default=0.1,
        dest="psi_threshold",
        metavar="PSI",
        help="Signal-1 elevation cutoff -- pass the value Drift Signal EDA's sweep selected. Default: 0.1 (untuned)",
    )
    parser.add_argument(
        "--cal-threshold",
        type=float,
        default=0.05,
        dest="cal_threshold",
        metavar="DRIFT",
        help="Signal-2 elevation cutoff -- pass the value Drift Signal EDA's sweep selected. Default: 0.05 (re-derived 2026-11-23)",
    )
    parser.add_argument(
        "--monitor-consecutive-windows",
        type=int,
        default=3,
        dest="monitor_consecutive_windows",
        metavar="N",
        help="Consecutive elevated horizons before a soft-alerted signal hard-triggers. Default: 3",
    )
    parser.add_argument(
        "--trigger",
        choices=["feedback", "thesis", "combined", "schedule", "never"],
        default="feedback",
        help="What acts: analyst-feedback precision (default) or the thesis Signal 1/2 table. The other is still logged.",
    )
    parser.add_argument(
        "--feedback-consecutive-windows",
        type=int,
        default=1,
        dest="feedback_consecutive_windows",
        metavar="N",
        help="Consecutive windows with feedback precision significantly below reference before acting. Default: 1",
    )
    parser.add_argument(
        "--schedule-action",
        choices=["RETRAIN_ONLY", "REMINE_AND_RETRAIN"],
        default="REMINE_AND_RETRAIN",
        dest="schedule_action",
        help="Update applied every window under --trigger schedule. Default: REMINE_AND_RETRAIN",
    )
    parser.add_argument(
        "--update-labels",
        choices=["window_full", "cumulative_budget"],
        default="window_full",
        dest="update_labels",
        help="window_full (default): updates use the current window's full labels. "
        "cumulative_budget (DeepCASE comparison): B0 + escalated + audit labels, pooled",
    )
    parser.add_argument(
        "--initial-budget-mode",
        choices=["full", "stratified", "deepcase_items", "deepcase_cluster_samples"],
        default="full",
        dest="initial_budget_mode",
        help="Which W_src training rows the initial fit may label (B0). Default: full",
    )
    parser.add_argument(
        "--initial-budget-size",
        type=int,
        default=None,
        dest="initial_budget_size",
        help="B0 size for --initial-budget-mode stratified",
    )
    parser.add_argument(
        "--deepcase-items",
        type=Path,
        default=None,
        dest="deepcase_items_path",
        help="deepcase_comparison seed<k>/analyst_items.parquet for the deepcase_* budget modes",
    )
    parser.add_argument(
        "--audit-rate",
        type=float,
        default=0.05,
        dest="audit_rate",
        help="Share of suppressed groups the analyst audits under cumulative_budget. Default: 0.05",
    )
    parser.add_argument(
        "--audit",
        choices=["auto", "on", "off"],
        default="auto",
        help="Budget mode: audit --audit-rate of suppressed groups. auto (default) = "
        "only under --trigger combined; on/off force it",
    )
    parser.add_argument(
        "--pattern-label-mode",
        choices=["audit", "oracle", "escalated"],
        default="audit",
        dest="pattern_label_mode",
        help="Labels pattern validity uses under --trigger combined. Default: audit (escalated + 5%% random audit)",
    )
    parser.add_argument(
        "--validity-correction",
        choices=["none", "bonferroni"],
        default="none",
        dest="validity_correction",
        help="Multiple-testing correction of pattern validity's per-window tests "
        "(P precision + 2 coverage): bonferroni = each at 1%%/(P+2). Default: none",
    )
    parser.add_argument(
        "--feedback-action",
        choices=["RETRAIN_ONLY", "REMINE_AND_RETRAIN"],
        default="REMINE_AND_RETRAIN",
        dest="feedback_action",
        help="Update applied when the feedback trigger fires. Default: REMINE_AND_RETRAIN",
    )
    parser.add_argument(
        "--monitor-min-samples-signal-2",
        type=int,
        default=30,
        dest="monitor_min_samples_signal_2",
        metavar="N",
        help="Minimum labeled matching rows before a compound rule's calibration drift is evaluated. Default: 30",
    )
    parser.add_argument(
        "--latency-sample-n",
        type=int,
        default=200,
        dest="latency_sample_n",
        metavar="N",
        help="Total individually-timed single-alert-group calls per config, spread "
        "across horizons, for a real p50/p95/p99 latency distribution. 0 disables it. Default: 200",
    )
    parser.add_argument(
        "--mining-settings",
        type=Path,
        default=_DEFAULT_MINING_SETTINGS,
        dest="mining_settings",
        metavar="YAML",
        help=f"Named mining-setting grid axis (same file Experiment 1 used). Default: {_DEFAULT_MINING_SETTINGS}",
    )
    parser.add_argument(
        "--filtered",
        nargs="?",
        const="",
        default=None,
        metavar="METHOD",
        help="AIT-ADS only: use filtered alerts. Optionally a balancing method (e.g. naive50).",
    )
    parser.add_argument(
        "--window-size", type=int, default=2, metavar="W", dest="window_size"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        dest="n_jobs",
        metavar="N",
        help="Shortlisted configs to run concurrently (thread pool). Default: 4",
    )
    parser.add_argument("--output-dir", type=Path, default=None, dest="output_dir")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random_seed: B0 stratified draw and latency sampling. Default: 42",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        dest="model_seed",
        help="random_state for every model fit. Default: the model factory's own (42)",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        dest="save_predictions",
        help="Write predictions.parquet (per group, per horizon)",
    )
    args = parser.parse_args()

    if args.shortlist is not None:
        shortlist_path = args.shortlist
    else:
        if not args.granularities:
            parser.error("--granularities is required unless --shortlist is given")
        fs = set(args.feature_sets)
        derived = build_shortlist_from_mining_grid(
            args.mining_settings,
            args.granularities,
            args.models,
            include_baseline="baseline" in fs,
            include_cscas_full="cscas_full" in fs,
            include_cscas_full_symbolic="cscas_full_symbolic" in fs,
        )
        derived = derived[derived["feature_set"].isin(fs)].reset_index(drop=True)
        derived_dir = (
            _REPO / "artifacts" / "experiments" / "monitor_attached" / args.scenario
        )
        derived_dir.mkdir(parents=True, exist_ok=True)
        # One file per feature-set selection, so runs with different
        # selections never overwrite each other's shortlist.
        suffix = "" if fs == {"symbolic"} else "_" + "-".join(sorted(fs))
        shortlist_path = derived_dir / f"_derived_shortlist{suffix}.csv"
        derived.to_csv(shortlist_path, index=False)
        print(
            f"  Shortlist ({len(derived)} configs) = {args.mining_settings.name} "
            f"× feature_sets={sorted(fs)} × granularities={args.granularities} "
            f"× models={args.models} → {shortlist_path}"
        )

    scenario = args.scenario
    is_cscas = dataset_for_scenario(scenario) == "cscas"
    source_split_time = args.source_split_time
    if args.source_split_mode == "baseline_split":
        if source_split_time is None and is_cscas:
            source_split_time = _CSCAS_BASELINE_SPLIT_TIME
        if source_split_time is None:
            parser.error(
                "--source-split-mode baseline_split requires --source-split-time "
                "for a non-CSCAS scenario"
            )
    grouping = (
        GroupingConfig(mode=CSCAS_PREGROUPED_METHOD)
        if is_cscas
        else GroupingConfig(window_size=args.window_size)
    )
    method = args.filtered if args.filtered else None
    filtered = args.filtered is not None
    alerts_filename = (
        f"alerts_filtered_{method}.json" if method else "alerts_filtered.json"
    )
    alerts_path = (
        _REPO / "artifacts" / "processed-data" / scenario / alerts_filename
        if filtered and not is_cscas
        else None
    )
    cache_dir = cache_dir_for(scenario, filtered, method, args.window_size)
    results_dir = args.output_dir / scenario if args.output_dir is not None else None

    config = MonitorAttachedConfig(
        scenario=scenario,
        shortlist_path=shortlist_path,
        train_frac_within_window=args.train_frac,
        source_split_mode=args.source_split_mode,
        source_split_time=source_split_time,
        mining_settings_path=args.mining_settings,
        threshold_mode=args.threshold_mode,
        calibrated_recall_target=args.calibrated_recall_target,
        cache_dir=cache_dir,
        grouping=grouping,
        alerts_json_path=alerts_path,
        results_dir=results_dir,
        n_jobs=args.n_jobs,
        monitor_consecutive_windows=args.monitor_consecutive_windows,
        monitor_min_samples_signal_2=args.monitor_min_samples_signal_2,
        psi_threshold=args.psi_threshold,
        cal_threshold=args.cal_threshold,
        trigger=args.trigger,
        feedback_consecutive_windows=args.feedback_consecutive_windows,
        feedback_action=args.feedback_action,
        pattern_label_mode=args.pattern_label_mode,
        validity_correction=args.validity_correction,
        schedule_action=args.schedule_action,
        update_labels=args.update_labels,
        initial_budget_mode=args.initial_budget_mode,
        initial_budget_size=args.initial_budget_size,
        deepcase_items_path=args.deepcase_items_path,
        audit_rate=args.audit_rate,
        audit=args.audit,
        random_seed=args.seed,
        model_seed=args.model_seed,
        save_predictions=args.save_predictions,
        latency_sample_n=args.latency_sample_n,
    )
    out_dir = run_monitor_attached_experiment(config)
    print(f"\n[{scenario}] Monitor Attached results → {out_dir}")


if __name__ == "__main__":
    main()

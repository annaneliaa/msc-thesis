from dataclasses import dataclass, field
from typing import Literal
from thesis.schemas.mining import AttributeMiningConfig, FeatureSelectionConfig
from thesis.paths import CACHE_DIR
from pathlib import Path
from thesis.config import GroupingConfig


@dataclass
class SymbolicExperimentConfig:
    scenario: str
    # mining strategy: "cooccurrence" (default, existing Eclat/PrefixSpan
    # cross-signature/cross-alert basket mining) or "attribute" (per-alert-group
    # contrast-set + decision-tree rule mining, see mining/atemporal/contrast_tree/attribute_mining_job.py)
    mining_strategy: str = "cooccurrence"
    attribute_mining_config: AttributeMiningConfig = field(
        default_factory=AttributeMiningConfig
    )
    # mining
    min_support: float = 0.05
    max_itemset_size: int = 3
    max_seq_len: int = 5
    target_label: str = "benign"
    filter_config: Path | None = None
    jaccard_threshold: float = 0.98
    abstraction_map_path: Path | None = None
    abstraction_level: int = 0  # 0 = mid-level (recommended set up), 1 = coarse
    feature_selection: FeatureSelectionConfig = field(
        default_factory=FeatureSelectionConfig
    )
    # mining scope: 1.0 = full timeline, <1.0 = first mine_frac of alert_groups (sorted by time)
    mine_frac: float = 1.0
    # if True, training starts after the mine window ([mine_frac, 1-test_frac)).
    # if False (default), training always starts from 0 regardless of mine_frac
    no_overlap: bool = False
    # split strategy: False = temporal (default), True = random shuffle before any split
    random_split: bool = False
    random_seed: int = 42
    # training
    model_name: str = "logreg"
    model_version: str = "0.1.0"
    schema_name: str = "base+symbolic"
    test_frac: float = 0.3
    # None trains on everything before the test split. Set it to reproduce a
    # published "first N / rest" split, for example train_frac=0.1 and
    # test_frac=0.9 for the CSCAS paper (6 of 60 days train). See
    # training/util.effective_train_start.
    train_frac: float | None = None
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    results_dir: Path | None = None
    alerts_json_path: Path | None = None
    prebuilt_symbolic_schema_path: Path | None = None
    # Training pool strategy applied to the train split before fitting, see
    # training/pool_sampling.py. "none" (default) trains on the full train split
    # with no resampling. Only run_model_comparison_attribute.py sets it.
    pool_condition: Literal["none", "random", "class_weighted", "guided"] = "none"
    pool_seed: int = 42


@dataclass
class BaselineExperimentConfig:
    scenario: str
    model_name: str = "logreg"
    model_version: str = "0.1.0"
    schema_name: str = "base"
    test_frac: float = 0.3
    train_frac: float | None = None
    # split strategy: False = temporal (default), True = random shuffle before any split
    random_split: bool = False
    random_seed: int = 42
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    results_dir: Path | None = None
    alerts_json_path: Path | None = None
    # See SymbolicExperimentConfig.pool_condition above.
    pool_condition: Literal["none", "random", "class_weighted", "guided"] = "none"
    pool_seed: int = 42


@dataclass
class AnomalyExperimentConfig:
    scenario: str
    model_name: str = "bernoulli_oc"
    model_version: str = "0.1.0"
    schema_name: str = "base"  # "base" or "base+symbolic"
    test_frac: float = 0.3
    mine_frac: float = 1.0
    no_overlap: bool = False
    filter_config: Path | None = None
    filter_attack_leaning: bool = (
        True  # drop attack-leaning symbolic features before encoding
    )
    abstraction_map_path: Path | None = None
    abstraction_level: int = 0
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    results_dir: Path | None = None
    alerts_json_path: Path | None = None
    prebuilt_symbolic_schema_path: Path | None = None


@dataclass
class ScreeningSweepConfig:
    """In-window baseline (screening sweep). For a grid of (mining_setting x
    granularity), mine a schema inside every chronological window using only that
    window's train split, then train and evaluate cheap screening models within the
    window. See experiments/screening_sweep.py.
    """

    scenario: str
    granularities: list[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.33, 0.5, 1.0]
    )
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    models: list[str] = field(default_factory=lambda: ["logreg"])
    baseline_models: list[str] = field(default_factory=lambda: ["logreg"])
    # fraction of each window (chronologically first) used for train; the
    # remaining fraction is the window's held-out test split
    train_frac_within_window: float = 0.7
    # None = evaluate every window (default, per the screening sweep spec);
    # else N evenly-spaced window indices per granularity (documented
    # fallback for when the full sweep is computationally infeasible)
    windows_per_gran: int | None = None
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    force_remine: bool = False
    random_seed: int = 42
    # Each (granularity, window) pair is independent, so they run on a thread
    # pool. See TemporalDecayConfig.n_jobs for why threads.
    n_jobs: int = 4


@dataclass
class TemporalDecayConfig:
    """Experiment 2, temporal generalization (fixed-horizon decay). For each
    shortlisted (feature_set, mining_setting, granularity, model) config, mine a
    schema and fit a model once on the source window's train split, freeze them
    and the threshold, then walk forward one window at a time. h=0 is the source
    window's held-out test split and h>=1 are external windows. SHAP and LIME
    importances are tracked at every step so attribution drift is visible next to
    metric decay.

    source_split_mode picks the source window (W_src). "window0" (default) uses
    window 0 at the config's granularity and walks the remaining windows.
    "baseline_split" uses every alert group at or before source_split_time (the
    CSCAS baseline's train/test boundary, see baselines/cscas_base.py) and walks
    the remainder in windows, so the decay curve lines up with the baseline's
    single aggregate number on the same test set.

    See experiments/temporal_decay.py.
    """

    scenario: str
    shortlist_path: Path
    # W_src's internal train/test split, mining + fitting only ever see the
    # train side. H=0 is scored on the held-out test side.
    train_frac_within_window: float = 0.7
    # What the source window is (see the class docstring). "baseline_split"
    # requires source_split_time and is only meaningful for CSCAS.
    source_split_mode: Literal["window0", "baseline_split"] = "window0"
    # ISO8601 instant of the baseline's train/test boundary, used only when
    # source_split_mode == "baseline_split" (e.g. "2022-01-26 06:23:21+02:00"
    # for CSCAS, mirroring baselines/cscas_base.py's split_time).
    source_split_time: str | None = None
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    # How the frozen decision threshold is chosen from W_src's train split. It is
    # set once and never recalibrated per horizon.
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    # SHAP and LIME are expensive, so this switches them off for a metrics-only
    # run.
    compute_explanations: bool = True
    # Rows sampled once from W_src's train split as the SHAP/LIME background.
    # It is frozen and reused at every horizon, so attribution drift reflects the
    # target window and not the background.
    explain_background_n: int = 100
    # rows sampled from each horizon's window to explain
    explain_sample_n: int = 50
    # Perturbed samples LIME draws per explained row. LIME's own default is 5000,
    # kept lower here because it is paid once per window and explained row.
    lime_num_samples: int = 1000
    # One-class models have no analytic SHAP explainer, so SHAP falls back to a
    # PermutationExplainer over every feature at every horizon. That dominates the
    # cost (hours against minutes), so it is off by default and these models get
    # LIME importances only. Set True to compute one-class SHAP too.
    oneclass_shap: bool = False
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    force_remine: bool = False
    random_seed: int = 42
    # Shortlisted configs are independent, so they run on a thread pool. Threads
    # are used instead of processes because the dominant per-config cost (BLAS ops
    # and vectorized pandas/numpy encoding) releases the GIL, and threads avoid
    # re-pickling the multi-million-row alert_groups list per worker. The default
    # is modest to avoid oversubscribing cores against BLAS threading.
    n_jobs: int = 4

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )


@dataclass
class RollingWalkForwardConfig:
    """Experiment 3, rolling walk-forward evaluation. For each shortlisted config,
    walk i = 0 .. n(g)-2. At each step, mine a schema and fit a model from scratch
    on the full window Wi, with no held-out split because the evaluation set is
    the disjoint window Wi+1. The threshold comes from Wi's in-sample scores. The
    model is evaluated on W(i+1) and then discarded, with no state carried
    between steps. This is the "always retrain" anchor against Experiment 2's
    "never retrain" curve. SHAP and LIME importances are computed at every step
    with a step-local background sample from Wi. See
    experiments/rolling_walk_forward.py.

    source_split_mode and source_split_time pick step 0's window with the same
    semantics as TemporalDecayConfig. "baseline_split" fixes step 0 to the CSCAS
    baseline's train/test boundary and walks only the remainder, so steps line up
    with a temporal_decay.py or monitor_drift.py run using the same mode.
    """

    scenario: str
    shortlist_path: Path
    source_split_mode: Literal["window0", "baseline_split"] = "window0"
    source_split_time: str | None = None
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    # How the threshold is chosen from each step's in-sample training scores. It
    # is recomputed every step because the model is refit every step. "fixed" makes
    # that a no-op (always 0.5).
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    # SHAP and LIME are expensive, so this switches them off.
    compute_explanations: bool = True
    # Rows sampled from Wi as the SHAP/LIME background for this step. It is fresh
    # every step, unlike the frozen background in Experiment 2.
    explain_background_n: int = 100
    # rows sampled from W(i+1) (the step's evaluation window) to explain
    explain_sample_n: int = 50
    # perturbed samples LIME draws per explained row, see
    # TemporalDecayConfig.lime_num_samples
    lime_num_samples: int = 1000
    # One-class models fall back to a PermutationExplainer for SHAP, so it is off
    # by default, as in TemporalDecayConfig.oneclass_shap. They still get LIME.
    oneclass_shap: bool = False
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    force_remine: bool = False
    random_seed: int = 42
    # Configs are independent and run on a thread pool, see
    # TemporalDecayConfig.n_jobs.
    n_jobs: int = 4

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )


@dataclass
class MonitorDriftConfig:
    """Experiment 4, drift monitor evaluation (observe only). For each shortlisted
    config, mine a schema and fit a model once on the source window's train split,
    as in TemporalDecayConfig including source_split_mode. For symbolic configs a
    deployment-scoped DynamicSchema (Vk) is built from the same mining pass. The
    frozen schema, model and threshold are walked forward one window at a time,
    and at every horizon the drift monitor (monitor.monitor.run_monitor_window)
    runs against Vk on that horizon's incoming groups. Every signal and alarm is
    logged. Nothing is re-mined or retrained, whatever action the monitor
    reports. See experiments/monitor_drift.py.
    """

    scenario: str
    shortlist_path: Path
    train_frac_within_window: float = 0.7
    # What the source window is, with the same semantics as TemporalDecayConfig.
    # "baseline_split" requires source_split_time and is only meaningful for CSCAS.
    # W_src is then fixed to the baseline's train/test boundary and only the walk
    # over the remainder depends on granularity.
    source_split_mode: Literal["window0", "baseline_split"] = "window0"
    source_split_time: str | None = None
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    random_seed: int = 42
    # Configs are independent and run on a thread pool, see
    # TemporalDecayConfig.n_jobs.
    n_jobs: int = 4
    # Passed straight through to run_monitor_window at every horizon.
    monitor_consecutive_windows: int = 3
    monitor_min_samples_signal_2: int = 30

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )


@dataclass
class MonitorAttachedConfig:
    """Monitor attached, the reactive counterpart to MonitorDriftConfig. For each
    shortlisted symbolic config (feature_set "symbolic" or "cscas_full_symbolic",
    since other feature sets have no mined predicates for a DynamicSchema), mine
    and fit once on W_src's train split as in MonitorDriftConfig, so horizons line
    up with a monitor_drift.py or temporal_decay.py run with the same
    source_split_mode.

    Here every horizon's monitor decision is acted on. A RETRAIN_ONLY streak
    refits the current model on that horizon's labeled rows and keeps the schema
    and Vk. A REMINE_AND_RETRAIN streak mines a new schema and Vk (version
    bumped) from the same rows, refits against it and starts a fresh
    MonitorState. RETRAIN_ONLY resets the existing state's consecutive-elevation
    counters, so the model is not retrained at every later horizon just because
    the same drifted population keeps Signal 1 elevated. See
    system_eval/monitor_attached.py for the design choice on what data an update
    trains on.

    psi_threshold and cal_threshold are not the signals module's placeholder
    defaults here. Pass the values selected by the Drift Signal EDA threshold
    sweep.
    """

    scenario: str
    shortlist_path: Path
    train_frac_within_window: float = 0.7
    source_split_mode: Literal["window0", "baseline_split"] = "window0"
    source_split_time: str | None = None
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    random_seed: int = 42
    n_jobs: int = 4
    # Monitor sensitivity, passed to run_monitor_window at every horizon. The
    # threshold pair defaults to the signals module's values (PSI>0.1, drift>0.05).
    # A real run should pass the values selected by the Drift Signal EDA sweep.
    monitor_consecutive_windows: int = 3
    monitor_min_samples_signal_2: int = 30
    psi_threshold: float = 0.1
    cal_threshold: float = 0.05
    # What acts: "feedback" = analyst-feedback precision (fb_precision_elevated
    # for feedback_consecutive_windows windows -> feedback_action); "thesis" =
    # the Signal 1/Signal 2 table (monitor/triggers.py). The other is still
    # logged every window (thesis_action / fb_* columns).
    # "combined": pattern validity (pv_<pattern_label_mode>_elevated) ->
    # REMINE_AND_RETRAIN, else feedback precision -> RETRAIN_ONLY; both need
    # feedback_consecutive_windows windows in a row.
    # "schedule": update every window (schedule_action) -- the fixed-schedule
    # policy (DeepCASE's own); "never": frozen. Both still log every signal.
    trigger: Literal["feedback", "thesis", "combined", "schedule", "never"] = "feedback"
    schedule_action: Literal["RETRAIN_ONLY", "REMINE_AND_RETRAIN"] = (
        "REMINE_AND_RETRAIN"
    )
    pattern_label_mode: Literal["audit", "oracle", "escalated"] = "audit"
    # Multiple-testing correction for the per-window pattern validity tests (one
    # precision test per pattern plus 2 coverage tests). "bonferroni" tests each
    # at 1% / (P + 2) and "none" at 1%.
    validity_correction: Literal["none", "bonferroni"] = "none"
    feedback_consecutive_windows: int = 1
    feedback_action: Literal["RETRAIN_ONLY", "REMINE_AND_RETRAIN"] = (
        "REMINE_AND_RETRAIN"
    )
    # Operationality timing. Per-horizon fast-route timing is one batched
    # encode and predict call, which gives a mean cost per group. For a real
    # per-group latency distribution (mean, p50, p95, p99), a fixed-size sample of
    # single-row calls is timed once per config and written to
    # latency_sample.csv. 0 disables it.
    latency_sample_n: int = 200
    # Label budget, used by the DeepCASE comparison only
    # (system_eval/label_budget.py). "window_full" (default) trains updates on the
    # current window's full labels. "cumulative_budget" starts with B0 rows, adds
    # the analyst's labels each window (escalated groups plus an audit_rate sample
    # of the suppressed ones) and trains on the whole pool, with audit rows
    # weighted 1/audit_rate. The monitor only sees those labels. Evaluation
    # always uses the true labels.
    update_labels: Literal["window_full", "cumulative_budget"] = "window_full"
    initial_budget_mode: Literal[
        "full", "stratified", "deepcase_items", "deepcase_cluster_samples"
    ] = "full"
    initial_budget_size: int | None = None
    deepcase_items_path: Path | None = None
    audit_rate: float = 0.05
    # Whether the analyst audits audit_rate of the suppressed groups each window
    # (budget mode only). "auto" audits only under the combined trigger, which
    # needs it. "on" and "off" force it, to separate the value of the extra labels
    # from the value of the monitor.
    audit: Literal["auto", "on", "off"] = "auto"
    # random_state for every model fit. None keeps the model factory default
    # (42). The DeepCASE comparison sets it to the run's seed so seeds vary the
    # model too.
    model_seed: int | None = None
    # Write predictions.parquet with one row per scored group per horizon (group
    # id, true label, score, escalated), for per-signature analyses such as the
    # DeepCASE comparison's seen and unseen signature recall.
    save_predictions: bool = False

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )
        if self.initial_budget_mode == "stratified" and not self.initial_budget_size:
            raise ValueError(
                "initial_budget_mode='stratified' needs initial_budget_size"
            )
        if (
            self.initial_budget_mode.startswith("deepcase")
            and self.deepcase_items_path is None
        ):
            raise ValueError(
                f"initial_budget_mode={self.initial_budget_mode!r} needs "
                "deepcase_items_path (a deepcase_comparison analyst_items.parquet)"
            )
        if not 0 < self.audit_rate <= 1:
            raise ValueError("audit_rate must be in (0, 1]")


@dataclass
class ExperimentResult:
    scenario: str
    model_name: str
    model_version: str
    schema_name: str
    schema_version: str
    auc: float
    n_alert_groups: int
    n_features: int
    metrics: dict
    results_file: Path
    grouping_mode: str
    n_mixed_dropped: int = 0
    symbolic_schema_path: Path | None = None
    mining_run_dir: Path | None = None

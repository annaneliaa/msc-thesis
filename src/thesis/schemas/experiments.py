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
    # contrast-set + decision-tree rule mining -- see mining/atemporal/contrast_tree/attribute_mining_job.py)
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
    # if True, training starts after the mine window ([mine_frac, 1-test_frac));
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
    # None (default) = train on everything before the test split (old behavior).
    # Set to reproduce a published "first N / rest" split as a fraction of the
    # full timeline, e.g. train_frac=0.1 + test_frac=0.9 for CSCAS's paper
    # (6 of 60 days train, remainder test). See training/util.effective_train_start.
    train_frac: float | None = None
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    results_dir: Path | None = None
    alerts_json_path: Path | None = None
    prebuilt_symbolic_schema_path: Path | None = None
    # Training-pool construction strategy applied to the train split before
    # fitting -- see training/pool_sampling.py. "none" (default) preserves
    # today's behavior exactly (train on the full train split, no
    # resampling, no imbalance kwargs); every experiment script other than
    # run_model_comparison_attribute.py leaves this unset.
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
    """In-Window Baseline (Screening Sweep): for a grid of
    (mining_setting x granularity), mine a schema inside every chronological
    window using only that window's train split, then train/evaluate cheap
    screening models purely within that window. See
    experiments/screening_sweep.py."""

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
    # (granularity, window) pairs are independent (each mines/fits/evaluates
    # entirely on its own window), so they run concurrently on a thread pool
    # -- see TemporalDecayConfig.n_jobs for why threads, not processes.
    n_jobs: int = 4


@dataclass
class TemporalDecayConfig:
    """Experiment 2 (Temporal Generalization / Fixed-Horizon Decay): for each
    shortlisted (feature_set, mining_setting, granularity, model) config,
    mine a schema and fit a model once on the source window's train split,
    freeze schema/model/threshold, then walk forward one window at a time,
    evaluating the frozen model on each window in turn (h=0 is the source
    window's own held-out test split; h>=1 are fully external windows). SHAP
    + LIME importances are tracked at every horizon step so
    feature-attribution drift is visible alongside the metric decay.

    `source_split_mode` picks what the source window (W_src) is:
      * "window0" (default): W_src = window 0 of compute_window_bounds at the
        config's granularity; the walk covers windows 1..n_windows-1 of the
        full timeline.
      * "baseline_split": W_src = every alert_group at or before
        `source_split_time` (the CSCAS baseline's own chronological
        train/test boundary -- see baselines/cscas_base.py); the walk carves
        the post-split_time remainder (the baseline's test period) into
        windows at the config's granularity, so the decay curve lines up
        one-to-one with the single aggregate number the baseline reports on
        that same test set.

    See experiments/temporal_decay.py."""

    scenario: str
    shortlist_path: Path
    # W_src's internal train/test split -- mining + fitting only ever see the
    # train side; h=0 is scored on the held-out test side.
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
    # how the frozen decision threshold is chosen from W_src's own train-split
    # data, once, before any horizon is evaluated -- never recalibrated per
    # horizon
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    # SHAP/LIME are expensive (LIME especially -- one perturbed-sample
    # predict_proba batch per explained row) -- off switch for a metrics-only
    # run.
    compute_explanations: bool = True
    # rows sampled (once, from W_src's train split) as the SHAP/LIME
    # background/reference set, frozen and reused at every horizon so
    # attribution drift reflects the target window changing, not the
    # background.
    explain_background_n: int = 100
    # rows sampled from each horizon's window to explain
    explain_sample_n: int = 50
    # perturbed samples LIME draws per explained row (LimeTabularExplainer's
    # own default is 5000; kept lower here since it's paid n_windows x
    # explain_sample_n times per config)
    lime_num_samples: int = 1000
    # One-class models (iforest, ocsvm) have no analytic SHAP explainer, so
    # SHAP falls back to PermutationExplainer over every feature at every
    # horizon -- the dominant cost of a compute_explanations run by a wide
    # margin (~hours vs ~minutes). Off by default: the one-class models get
    # LIME importances only (LIME is model-agnostic and, being the same
    # local-linear surrogate for every model, the more consistent basis for
    # the classifier-vs-anomaly importance-drift comparison anyway). Set
    # True to pay for one-class SHAP too.
    oneclass_shap: bool = False
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    force_remine: bool = False
    random_seed: int = 42
    # Shortlisted configs are independent (each mines/fits/evaluates on its own
    # windows), so they run concurrently on a thread pool -- threads, not
    # processes, since the dominant per-config cost (BLAS ops inside the LogReg
    # fit, vectorized pandas/numpy encoding) releases the GIL, and threads avoid
    # having to re-pickle the multi-million-row alert_groups list per worker
    # (macOS's default 'spawn' start method would otherwise pay that cost for
    # every process). Kept modest by default to avoid oversubscribing cores
    # against BLAS's own internal threading within each fit.
    n_jobs: int = 4

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )


@dataclass
class RollingWalkForwardConfig:
    """Experiment 3 (Rolling / Walk-Forward Evaluation): for each shortlisted
    (feature_set, mining_setting, granularity, model) config, walk i = 0 ..
    n(g)-2 across the walkable range. At each step, mine a schema and fit a
    model from scratch on the *full* step window Wi (no held-out split
    within Wi -- unlike screening_sweep/temporal_decay, the held-out
    evaluation set here is the disjoint window Wi+1, so there's no reason to
    withhold part of Wi itself), decide a threshold from Wi's own in-sample
    scores, evaluate on W(i+1), then discard the schema/model and move on --
    no accumulation, no state carried between steps. This is the "always
    retrain" anchor contrasted against Experiment 2's "never retrain"
    frozen-model decay curve. Also computes SHAP + LIME signed importances
    at every step (a sample of W(i+1) against a background sample from Wi --
    both step-local, unlike Experiment 2's single frozen W_src background).
    See experiments/rolling_walk_forward.py.

    `source_split_mode`/`source_split_time` pick what step 0's window is --
    identical semantics to TemporalDecayConfig's fields of the same name
    (see that class's docstring). "baseline_split" fixes step 0 to the
    CSCAS baseline's own train/test boundary (independent of granularity),
    and every subsequent step walks only the post-split remainder -- so this
    experiment's steps line up 1:1 with a temporal_decay.py/monitor_drift.py
    run using the same source_split_mode."""

    scenario: str
    shortlist_path: Path
    source_split_mode: Literal["window0", "baseline_split"] = "window0"
    source_split_time: str | None = None
    mining_settings_path: Path = field(
        default_factory=lambda: Path(
            "src/thesis/configs/screening_mining_settings.yaml"
        )
    )
    # how the decision threshold is chosen from each step's own (in-sample)
    # training scores -- same method at every step (locked in once, per the
    # experiment spec), recomputed fresh each step since the model itself is
    # refit each step; "fixed" makes the recomputation a no-op (always 0.5).
    threshold_mode: Literal["fixed", "calibrated_recall"] = "fixed"
    calibrated_recall_target: float = 0.90
    # SHAP/LIME are expensive (LIME especially) -- off switch for a
    # metrics-only run.
    compute_explanations: bool = True
    # rows sampled from Wi's own encoding as the SHAP/LIME background/
    # reference set for that step (fresh every step -- see the class
    # docstring for why there's no frozen background here the way Exp2 has).
    explain_background_n: int = 100
    # rows sampled from W(i+1) (the step's evaluation window) to explain
    explain_sample_n: int = 50
    # perturbed samples LIME draws per explained row -- see
    # TemporalDecayConfig.lime_num_samples
    lime_num_samples: int = 1000
    # One-class models have no analytic SHAP explainer, so SHAP falls back
    # to PermutationExplainer over every feature at every step -- off by
    # default, same reasoning as TemporalDecayConfig.oneclass_shap. They
    # still get LIME importances.
    oneclass_shap: bool = False
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    alerts_json_path: Path | None = None
    results_dir: Path | None = None
    force_remine: bool = False
    random_seed: int = 42
    # Shortlisted configs are independent (each mines/fits/evaluates entirely
    # on its own windows), so they run concurrently on a thread pool -- see
    # TemporalDecayConfig.n_jobs for why threads, not processes.
    n_jobs: int = 4

    def __post_init__(self) -> None:
        if self.source_split_mode == "baseline_split" and not self.source_split_time:
            raise ValueError(
                "source_split_mode='baseline_split' requires source_split_time "
                "(ISO8601, e.g. the CSCAS baseline's '2022-01-26 06:23:21+02:00')"
            )


@dataclass
class MonitorDriftConfig:
    """Experiment 4 (Drift-Monitor Evaluation, observe-only): for each
    shortlisted (feature_set, mining_setting, granularity, model) config,
    mine a schema and fit a model once on the source window's train split
    (same freeze-and-decay design as TemporalDecayConfig, including its
    source_split_mode choice of W_src -- see that class's docstring), plus --
    for symbolic configs -- build a deployment-scoped DynamicSchema (Vk) from
    that same mining pass. Walk the frozen schema/model/threshold forward one
    window at a time, and at every horizon also run the drift monitor
    (thesis.monitor.monitor.run_monitor_window) against the frozen Vk over
    that horizon's raw incoming alert groups, logging every signal and every
    alarm it raises. The monitor is observe-only here: nothing is ever
    actually re-mined or retrained, no matter what action it reports. See
    experiments/monitor_drift.py."""

    scenario: str
    shortlist_path: Path
    train_frac_within_window: float = 0.7
    # What the source window is -- identical semantics to
    # TemporalDecayConfig.source_split_mode/source_split_time (see that
    # class's docstring). "baseline_split" requires source_split_time and is
    # only meaningful for CSCAS; W_src is then fixed to the CSCAS baseline's
    # own train/test boundary regardless of granularity -- only the horizon
    # walk over the post-split remainder is granularity-dependent.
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
    # Shortlisted configs are independent, so they run concurrently on a
    # thread pool -- see TemporalDecayConfig.n_jobs for why threads, not
    # processes.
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
    """Monitor Attached (thesis Sec. "Monitor Attached"): the reactive
    counterpart to MonitorDriftConfig's observe-only walk. For each
    shortlisted symbolic config (feature_set in {"symbolic",
    "cscas_full_symbolic"} -- a baseline/cscas_full config has no mined
    predicates for a DynamicSchema to evaluate, so it is skipped, same as
    monitor_drift.py's implicit behavior), mine+fit once on W_src's train
    split exactly like MonitorDriftConfig (same WindowScheme, so horizons
    line up 1:1 with a monitor_drift.py / temporal_decay.py run using the
    same source_split_mode). Unlike that experiment, every horizon's monitor
    decision is actually acted on: a RETRAIN_ONLY streak refits the current
    model (schema/Vk unchanged) on that horizon's own labeled rows; a
    REMINE_AND_RETRAIN streak mines a brand-new schema+Vk (version bumped)
    from that same horizon's rows and refits against it, and gets a fresh
    MonitorState. A RETRAIN_ONLY action instead resets the existing state's
    consecutive-elevation counters (deliberately, so the model isn't
    retrained again every single subsequent horizon just because the same
    still-drifted population keeps Signal 1 elevated) -- see
    system_eval/monitor_attached.py's module docstring for the full
    "what data does an on-trigger update train on" design decision.

    psi_threshold/cal_threshold are NOT the signals module's placeholder
    defaults here -- pass in the values selected by Drift Signal EDA's
    threshold sweep (Analysis 3 in 03_monitor_signal_drift.ipynb)."""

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
    # Monitor sensitivity -- passed straight through to run_monitor_window
    # at every horizon. The threshold pair defaults to the signals module's
    # own values (PSI>0.1, drift>0.05, re-derived 2026-11-23 after the
    # Signal 2 precision fix); a real run should pass the values Drift
    # Signal EDA's sweep selected.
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
    # Multiple-testing correction of pattern validity's per-window test
    # family (one precision test per pattern + 2 coverage tests):
    # "bonferroni" tests each at 1% / (P + 2), "none" each at 1%.
    validity_correction: Literal["none", "bonferroni"] = "none"
    feedback_consecutive_windows: int = 1
    feedback_action: Literal["RETRAIN_ONLY", "REMINE_AND_RETRAIN"] = (
        "REMINE_AND_RETRAIN"
    )
    # System-operationality instrumentation. Per-horizon fast-route timing
    # is a single batched encode+predict call over that horizon's incoming
    # groups (cheap, always on) -- it gives a *mean* per-group cost, not a
    # real per-instance distribution (a batched sklearn call is not N
    # single-alert calls). For a genuine per-alert-group latency
    # distribution (mean/p50/p95/p99), a fixed-size sample of individual
    # single-row encode+predict calls is additionally timed once per
    # config, written to latency_sample.csv. 0 disables it.
    latency_sample_n: int = 200
    # Label budget -- the DeepCASE comparison only (system_eval/label_budget.py).
    # "window_full" (default, thesis behaviour): updates train on the current
    # window's full true labels. "cumulative_budget": the initial fit sees
    # only the B0 rows (initial_budget_mode), each window adds the analyst's
    # labels (escalated + an audit_rate sample of the suppressed) to a pool,
    # every update trains on the whole pool (audit rows weighted
    # 1/audit_rate), and the monitor only sees those labels. Evaluation
    # metrics always use the true labels.
    update_labels: Literal["window_full", "cumulative_budget"] = "window_full"
    initial_budget_mode: Literal[
        "full", "stratified", "deepcase_items", "deepcase_cluster_samples"
    ] = "full"
    initial_budget_size: int | None = None
    deepcase_items_path: Path | None = None
    audit_rate: float = 0.05
    # Whether the analyst audits audit_rate of the suppressed groups each
    # window (budget mode only): "auto" = only under the combined trigger,
    # whose pattern validity needs it; "on"/"off" force it, e.g. frozen /
    # fixed-schedule runs with and without the audit labels, to separate the
    # value of the extra labels from the value of the monitor.
    audit: Literal["auto", "on", "off"] = "auto"
    # random_state for every model fit (initial and updates); None keeps the
    # model factory's fixed default (42). The DeepCASE comparison sets it to
    # the run's seed so seeds vary the model too, not only the B0 draw.
    model_seed: int | None = None
    # Write predictions.parquet: one row per scored group per horizon
    # (group_id, true label, score, escalated) -- for per-signature analyses
    # such as the DeepCASE comparison's seen/unseen-signature recall.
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

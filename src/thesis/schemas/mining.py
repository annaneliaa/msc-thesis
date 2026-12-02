from pydantic import BaseModel
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd


class ItemsetFilterConfig(BaseModel):
    min_k: int = 1
    max_k: int | None = None
    min_support_count: int = 10
    min_abs_support_diff: float = 0.0
    min_confidence_attack: float = 0.0
    max_confidence_attack: float | None = None
    min_confidence_benign: float = 0.0
    max_overlap: float | None = None
    remove_subsumed: bool = True


class SequenceFilterConfig(BaseModel):
    min_k: int = 3
    min_support_count: int = 10
    min_abs_support_diff: float = 0.0
    min_confidence_attack: float = 0.0
    max_confidence_attack: float | None = None
    min_confidence_benign: float = 0.0
    min_lift: float | None = None
    max_overlap: float | None = None
    remove_subsumed: bool = True
    top_k_per_pass: int | None = None


class FeatureSelectionConfig(BaseModel):
    top_k: int | None = None
    min_utility_score: float | None = None
    filter_cross_host_or: bool = False


class OrFilterConfig(BaseModel):
    min_abs_support_diff: float = 0.0
    min_confidence_attack: float = 0.0
    max_confidence_attack: float | None = None
    min_confidence_benign: float = 0.0
    max_n_clauses: int | None = None


class MiningFilterConfig(BaseModel):
    itemsets: ItemsetFilterConfig = ItemsetFilterConfig()
    item_sequences: SequenceFilterConfig = SequenceFilterConfig()
    itemset_sequences: SequenceFilterConfig = (
        SequenceFilterConfig()
    )  # defined but not yet applied
    or_features: OrFilterConfig = OrFilterConfig()
    feature_selection: FeatureSelectionConfig = FeatureSelectionConfig()


class ContrastSetFilterConfig(BaseModel):
    """Step 1 (contrast-set mining over categorical predicates) thresholds."""

    min_attack_coverage: float = 0.05
    min_benign_coverage: float = 0.05
    # min_growth_rate is the benign-facing threshold and its reciprocal gates
    # benign-leaning candidates. It keeps the plain name, as max_depth does for the
    # benign-facing tree depth, so callers that only want benign-leaning candidates
    # never touch min_growth_rate_attack. None (default) uses the same threshold
    # for both directions.
    min_growth_rate: float = 3.0
    min_growth_rate_attack: float | None = None
    max_p_value: float | None = None


class DecisionTreeRuleConfig(BaseModel):
    """Step 2 (decision-tree rule extraction) hyperparameters."""

    max_depth: int = 4
    # None (default) is single-tree mode, with one tree at max_depth and every
    # leaf kept regardless of class. Set it to fit a second tree at this depth for
    # attack-leaning leaves, while max_depth's tree is kept for benign-leaning
    # leaves. A single shared depth cannot maximize attack-leaf precision and
    # benign-leaf recall together, since they move in opposite directions as depth
    # increases (see decision_tree_rule_mining.fit_and_extract_rules). max_depth
    # stays the benign-facing knob so benign-only callers never touch this field.
    max_depth_attack: int | None = None
    min_samples_leaf: int = 20
    class_weight: str | None = "balanced"
    random_state: int = 0
    # Guards against class_weight="balanced" floating-point noise. A truly pure
    # node can show impurity around 1e-13 instead of 0, above sklearn's internal
    # cutoff, so the tree would split a zero-information node and produce a rule
    # with no discriminative content. 1e-9 is far above that noise and far below
    # any real split's impurity decrease (see decision_tree_rule_mining.fit_rule_tree).
    min_impurity_decrease: float = 1e-9
    # Two-tree mode only (see decision_tree_rule_mining._fit_class_rounds). 1
    # (default) fits one tree per class. Above 1, each later round excludes the
    # feature columns used by the earlier tree and refits on the same population, so
    # one dominant feature cannot shadow every other candidate. A later round's
    # leaves are kept only if they do not mostly re-cover rows of earlier leaves,
    # see redundancy_overlap_threshold.
    max_diverse_rounds: int = 1
    # A leaf from round 2 or later is dropped as redundant if at least this
    # fraction of its rows is already covered by a kept leaf from an earlier round
    # of the same class. This guards against a correlated proxy feature producing
    # a leaf that looks new but adds no coverage.
    redundancy_overlap_threshold: float = 0.8
    # Two-tree mode only, applied to round 2 and later candidates. Round 1 is
    # always kept. It mirrors Step 1's significance bar
    # (ContrastSetFilterConfig.min_attack_coverage and min_growth_rate, using
    # confidence_attack / confidence_benign or its reciprocal), so a later round is
    # not kept merely because it avoids earlier rounds' rows. It must also be
    # clearly more attack or benign leaning than the base rate.
    round_min_coverage: float = 0.05
    round_min_growth_rate: float = 3.0
    # Only meaningful when max_depth_attack is None (single-tree mode) and
    # max_diverse_rounds > 1. Single-tree mode keeps every leaf regardless of
    # class, so diverse rounds have no class to round on and it is not inferred.
    # Set "benign" or "attack" to round on that class only. The anomaly mining
    # scripts use "benign" because discard_attack_patterns drops the rest anyway.
    # None (default) keeps plain single-tree behavior.
    diverse_rounds_class: str | None = None


class AttributeMiningConfig(BaseModel):
    """Config for the two-stage per-alert-group attribute mining pipeline."""

    contrast: ContrastSetFilterConfig = ContrastSetFilterConfig()
    tree: DecisionTreeRuleConfig = DecisionTreeRuleConfig()


class MiningSettingSpec(BaseModel):
    """One named point in a (mining_setting x granularity) sweep, see experiments/screening_sweep.py."""

    name: str
    contrast: ContrastSetFilterConfig = ContrastSetFilterConfig()
    tree: DecisionTreeRuleConfig = DecisionTreeRuleConfig()

    def to_attribute_mining_config(self) -> AttributeMiningConfig:
        return AttributeMiningConfig(contrast=self.contrast, tree=self.tree)


# Pydantic object models used in mining module (API payloads and metadata objects


class MiningMetadata(BaseModel):
    # core identity
    run_name: str
    timestamp: datetime

    # data context
    scenario_name: Optional[str] = None
    n_candidates: int

    # run info
    run_id: Optional[str] = None
    artifact_path: Optional[str] = None

    # basic stats (optional but useful)
    n_windows: Optional[int] = None
    n_alerts: Optional[int] = None
    n_alert_groups: Optional[int] = None

    # config traceability
    config_name: Optional[str] = None


@dataclass(slots=True)
class MiningAlertGroup:
    """Canonical input record for the mining module, an alert group with a label
    (for example "benign" or "attack") and a set of items. It is independent of
    the preprocessing and cache schemas.
    """

    alert_group_id: int | str
    group_label: str
    items: set[str] = field(default_factory=set)
    sorted_items: list[set[str]] = field(default_factory=list)
    window_start: int | None = None
    window_end: int | None = None
    n_alerts: int | None = None
    alert_labels: set[str] | None = None
    weight: float = 1.0


@dataclass(slots=True)
class MiningJobResult:
    run_dir: Path
    mined_df: pd.DataFrame
    scenario_name: str
    target_label: str
    or_df: pd.DataFrame | None = None

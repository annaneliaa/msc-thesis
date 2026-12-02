"""Attribute-mining tree mode config, shared by every mining baseline on both
datasets. These are cscas_mining.py, cscas_mining_anomaly.py and
cscas_mining_anomaly_iforest.py for CSCAS, and ait_ads_mining.py,
ait_ads_mining_anomaly.py and ait_ads_mining_anomaly_iforest.py for AIT-ADS.
It was extracted from _cscas_schema.py, which still re-exports it, so both
datasets use one definition of "single_tree" and "two_tree".

"single_tree" is the default. It uses AttributeMiningConfig's plain defaults
(max_depth=4, no attack-facing tree, min_samples_leaf=20) and produced every
existing *_mining*.json result.

"two_tree" is an add-on. It writes "_twotree"-suffixed result files
(MINING_MODE_SUFFIX) so single_tree results are never overwritten.
mining_attribute_config (classifier scripts) and
mining_attribute_config_anomaly (one-class scripts) use different depths for
it.

The mode is read from an env var per dataset, CSCAS_MINING_MODE or
AIT_ADS_MINING_MODE. Both default to "single_tree", so a bare run of any
script reproduces its existing result files.
"""

from __future__ import annotations

import os

MINING_MODES = ("single_tree", "two_tree")
MINING_MODE_SUFFIX = {"single_tree": "", "two_tree": "_twotree"}


def active_mining_mode(env_var: str) -> str:
    """Mining tree config for this process, read from env_var (CSCAS_MINING_MODE or
    AIT_ADS_MINING_MODE). Defaults to "single_tree".
    """
    mode = os.environ.get(env_var, "single_tree").strip().lower()
    if mode not in MINING_MODES:
        raise ValueError(
            f"{env_var}={mode!r} not valid; expected one of {MINING_MODES}"
        )
    return mode


def mining_attribute_config(mode: str):
    """AttributeMiningConfig for the given mining mode, shared by the classifier
    mining baselines (cscas_mining.py, ait_ads_mining.py).

    "two_tree" is the gr3_md1_mda4 point from configs/screening_mining_settings.yaml.
    The benign tree has max_depth=1, which was far more stable across windows than
    depth 2 (recall_benign mean 0.99, std 0.005 against mean 0.546, std 0.123).
    The attack tree has max_depth_attack=4, equal to single_tree's depth, and
    min_samples_leaf is 10 (single_tree uses 20). Contrast thresholds and
    class_weight stay at the defaults in both modes.

    max_diverse_rounds is 2. Each tree is refit once with its used feature
    columns excluded, which gives a second independent characterization. On the
    CSCAS guided pool (5-seed mean F1 on the eval subsample) rounds=2 beat rounds=1
    and rounds=3 on all four cells. Rounds=3 adds a rule that is largely redundant
    with the second round's rule. The sweep was not repeated on AIT-ADS, where the
    same setting is applied for consistency.

            rounds=1  rf base 0.7147, xgb base 0.7269, rf full 0.8966, xgb full 0.9264
            rounds=2  rf base 0.7936, xgb base 0.7594, rf full 0.9068, xgb full 0.9324
            rounds=3  rf base 0.7890, xgb base 0.7447, rf full 0.9015, xgb full 0.9280
    """
    from thesis.schemas.mining import (
        AttributeMiningConfig,
        DecisionTreeRuleConfig,
    )

    if mode == "single_tree":
        return AttributeMiningConfig()
    if mode == "two_tree":
        return AttributeMiningConfig(
            tree=DecisionTreeRuleConfig(
                max_depth=1,
                max_depth_attack=4,
                min_samples_leaf=10,
                max_diverse_rounds=2,
            )
        )
    raise ValueError(f"unknown mining mode {mode!r}; expected one of {MINING_MODES}")


def mining_attribute_config_anomaly(mode: str):
    """AttributeMiningConfig for the one-class anomaly scripts.

    These scripts discard attack-leaning patterns after mining, so the tree only
    has to yield a rich benign feature set. "single_tree" uses the defaults.
    "two_tree" uses depth 4 with no attack-facing tree, since its output would be
    discarded anyway. Depth 1, the classifier's two-tree setting, was rejected
    because after discarding it leaves OneClassSVM with a single informative
    feature (AUC 0.71 against 0.92 at depth 4). IsolationForest is nearly
    insensitive to depth.
    """
    from thesis.schemas.mining import (
        AttributeMiningConfig,
        DecisionTreeRuleConfig,
    )

    if mode == "single_tree":
        return AttributeMiningConfig()
    if mode == "two_tree":
        return AttributeMiningConfig(
            tree=DecisionTreeRuleConfig(max_depth=4, min_samples_leaf=10)
        )
    raise ValueError(f"unknown mining mode {mode!r}; expected one of {MINING_MODES}")


def discard_attack_patterns(mined_df, predicates):
    """Drop every attack-leaning row from a mining job's mined_df (the contrast-set
    survivors and decision-tree leaf rules, each tagged with a source_label of
    "attack" or "benign"), and the predicates only those rows used. Every
    one-class anomaly mining script calls it after
    run_alert_group_attribute_mining_job and before build_symbolic_feature_schema.

    Mining itself needs both classes' labels. This is the point that ensures the
    anomaly model only sees benign-derived features. Every attack-leaning pattern,
    including the whole attack-facing tree in two_tree mode, is dropped before a
    symbolic feature is built from it.

    Predicate tokens are shared between the contrast-set itemsets and
    AttributePredicate.token, so keeping only tokens that still appear in a
    benign row's itemset prunes the alphabet safely.

    Returns (benign_mined_df, benign_predicates).
    """
    is_benign = mined_df["source_label"] == "benign"
    n_dropped = int((~is_benign).sum())
    benign_df = mined_df[is_benign].reset_index(drop=True)
    kept_tokens = {tok for itemset in benign_df["itemset"] for tok in itemset}
    benign_predicates = [p for p in predicates if p.token in kept_tokens]
    print(
        f"  Discarded {n_dropped} attack-leaning mined pattern(s) before "
        f"building the anomaly detector's symbolic schema; "
        f"{len(benign_df)} benign pattern(s) / {len(benign_predicates)} "
        "predicate(s) remain."
    )
    return benign_df, benign_predicates

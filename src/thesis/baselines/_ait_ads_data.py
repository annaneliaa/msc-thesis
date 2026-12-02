"""Shared AIT-ADS data loader for the ait_ads_*.py baseline scripts.

AIT-ADS has no single raw CSV, so alert groups come from the ingest,
tokenize, group, encode pipeline (steps 1-5 of experiments/baseline.py, with
schema_name="base"), cached under CACHE_DIR/<scenario>/groups/<method>. The
alertbert and deepcase groupings are first materialized into the same cache
format (see _ait_ads_grouping.py), so all five grouping methods share one
code path downstream.

Returns (train, test) DataFrames compatible with _sampling.py:
  - Label: int 0/1 from AlertGroup.group_label; unlabelled or mixed rows
    are dropped.
  - text: the group's raw_items tokens plus n_alerts and hour_of_day, used
    by the BERT, SecureBERT and zero-shot scripts.
Every model script calls this function, so all models score identical rows
for a given (scenario, grouping_method).

Known exclusion: harrison and santos produce no baseline under any grouping
method, and russellmitchell only under deepcase. The split is a fixed
chronological cut, and in these scenarios every attack group falls in the
final test_frac, so train is 100% benign. Callers detect this
(train["Label"].nunique() < 2) and skip. The split point is deliberately not
searched for, so the other scenarios keep a clean 70/30 split.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from thesis.baselines._ait_ads_grouping import (
    LEARNED_METHODS,
    materialize_learned_grouping,
)
from thesis.config import GroupingConfig
from thesis.paths import CACHE_DIR
from thesis.pipeline.pipeline import (
    convert_ait_alerts_to_json,
    encode_and_cache_alert_groups,
    ensure_feature_manifest,
    ingest_ait_alert_batch,
    load_or_build_alert_groups,
)
from thesis.schemas.groups import AlertGroup

GROUPING_METHODS = [
    "fixed_window",
    "time_delta",
    "cscas_grouping",
    "alertbert",
    "deepcase",
]

_LABEL_MAP = {"benign": 0, "attack": 1}


def _build_text_column(alert_groups: list[AlertGroup]) -> list[str]:
    """One serialized string per alert_group: its raw_items tokens (the
    AIT-ADS analog of CSCAS's SignatureText -- see module docstring) plus
    n_alerts/hour_of_day, mirroring compute_ait_ads_baseline_features'
    own field choice (encoders/baseline.py)."""
    texts = []
    for tx in alert_groups:
        tokens = " ".join(sorted(tx.raw_items or []))
        hour_part = ""
        if tx.start_ts is not None:
            hour = datetime.fromtimestamp(int(tx.start_ts), tz=timezone.utc).hour
            hour_part = f" | Hour: {hour}"
        texts.append(f"Tokens: {tokens} | N_alerts: {tx.n_alerts}{hour_part}")
    return texts


def load_ait_ads_alert_groups(
    scenario: str,
    grouping_method: str,
    cache_dir: Path | None = None,
) -> list[AlertGroup]:
    """Every alert_group of `scenario` under `grouping_method` (mixed and
    unlabelled ones included), ingesting/materializing the grouping first if
    it isn't cached. The first half of _load_encoded_ait_ads, without the
    base-schema encoding or the label filter."""
    if grouping_method not in GROUPING_METHODS:
        raise ValueError(
            f"Unknown grouping_method {grouping_method!r}, expected one of {GROUPING_METHODS}"
        )

    cache_dir = cache_dir or (CACHE_DIR / scenario / "groups" / grouping_method)

    if grouping_method in LEARNED_METHODS:
        materialize_learned_grouping(scenario, grouping_method, cache_dir)
    else:
        grouping = GroupingConfig(mode=grouping_method)
        alerts_path = convert_ait_alerts_to_json(scenario)
        ingest_ait_alert_batch(
            scenario,
            alerts_path,
            cache_dir,
            grouping_mode=grouping.mode,
            grouping=grouping,
        )
    ensure_feature_manifest(scenario)
    return load_or_build_alert_groups(scenario, cache_dir)


def _load_encoded_ait_ads(
    scenario: str,
    grouping_method: str,
    cache_dir: Path | None,
) -> tuple[pd.DataFrame, list[AlertGroup]]:
    """Ingest (if not already cached) + encode `scenario` under the AIT-ADS
    base schema for `grouping_method`, returning the labeled df (`Label`/
    `text` columns added, unlabelled/mixed rows dropped) alongside the
    AlertGroup list filtered and ordered to match it 1:1 by position --
    the shared core both load_ait_ads_baseline_split and
    load_ait_ads_baseline_split_with_groups slice identically, so the two
    functions can never disagree about which rows a given split contains.
    """
    cache_dir = cache_dir or (CACHE_DIR / scenario / "groups" / grouping_method)
    alert_groups = load_ait_ads_alert_groups(scenario, grouping_method, cache_dir)

    df, _schema = encode_and_cache_alert_groups(
        scenario, alert_groups, "base", cache_dir
    )
    df = df.reset_index(drop=True)
    # encode_and_cache_alert_groups's df rows are in the same order as the
    # alert_groups list passed in (its meta_df/feature_df are both built
    # directly from it) -- safe to zip text back on by position.
    df["text"] = _build_text_column(alert_groups)
    df["Label"] = df["group_label"].map(_LABEL_MAP)

    n_unlabelled = int(df["Label"].isna().sum())
    if n_unlabelled:
        print(
            f"  [warn] Dropping {n_unlabelled} alert_groups with unlabelled/mixed group_label"
        )
        keep_mask = df["Label"].notna().to_numpy()
        df = df[keep_mask].reset_index(drop=True)
        alert_groups = [tx for tx, keep in zip(alert_groups, keep_mask) if keep]
    df["Label"] = df["Label"].astype(int)

    return df, alert_groups


def load_ait_ads_baseline_split(
    scenario: str,
    grouping_method: str = "fixed_window",
    test_frac: float = 0.3,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest (if not already cached) + encode `scenario` under the AIT-ADS
    base schema for the given `grouping_method`, chronologically split
    train/test, return (train, test) DataFrames with `Label` (0/1) and
    `text` columns.

    grouping_method must be one of GROUPING_METHODS. alertbert/deepcase
    raise ValueError for scenario in
    thesis.baselines._ait_ads_grouping.LEAKAGE_SCENARIOS -- see that
    module's docstring.

    Mirrors experiments/baseline.py's steps 1-5 (same ingest/cache calls,
    same schema_name="base") for fixed_window/time_delta/cscas_grouping, so
    this is scored on the identical alert_groups every other AIT-ADS
    experiment already uses for this (scenario, grouping_method) pair.
    """
    df, _alert_groups = _load_encoded_ait_ads(scenario, grouping_method, cache_dir)
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    return train, test


def load_ait_ads_baseline_split_with_groups(
    scenario: str,
    grouping_method: str = "fixed_window",
    test_frac: float = 0.3,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[AlertGroup], list[AlertGroup]]:
    """Same split as load_ait_ads_baseline_split (same helper, same
    test_frac cut), but also returns the (train_groups, test_groups)
    AlertGroup lists aligned 1:1 by position with (train, test) -- for
    ait_ads_mining.py, which needs the actual AlertGroup objects (not just
    the encoded base-schema columns) to run
    thesis.mining.atemporal.contrast_tree.attribute_mining_job.run_alert_group_attribute_mining_job
    on the train split, the same way cscas_mining.py does for CSCAS.
    """
    df, alert_groups = _load_encoded_ait_ads(scenario, grouping_method, cache_dir)
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    train_groups = alert_groups[:split_idx]
    test_groups = alert_groups[split_idx:]
    return train, test, train_groups, test_groups

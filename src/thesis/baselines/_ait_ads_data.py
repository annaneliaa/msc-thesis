"""Shared AIT-ADS data loader for the ait_ads_*.py baseline scripts.

AIT-ADS has no single raw CSV, so alert groups come from the ingest,
tokenize, group and encode pipeline (steps 1 to 5 of experiments/baseline.py
with schema_name="base"), cached under CACHE_DIR/<scenario>/groups/<method>.
The alertbert and deepcase groupings are first written to the same cache
format (see _ait_ads_grouping.py), so all five grouping methods share one
code path.

It returns (train, test) DataFrames compatible with _sampling.py. Label is
the int 0/1 from AlertGroup.group_label, and unlabelled or mixed rows are
dropped. text is the group's raw_items tokens plus n_alerts and hour_of_day,
used by the BERT, SecureBERT and zero-shot scripts. Every model script calls
this function, so all models score identical rows.

Harrison and santos produce no baseline under any grouping method, and
russellmitchell only under deepcase. The split is a fixed chronological cut
and in these scenarios every attack group falls in the final test_frac, so
train is 100% benign. Callers detect this with train["Label"].nunique() < 2
and skip. The split point is not searched for, so the other scenarios keep a
clean 70/30 split.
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
    """One serialized string per alert group. It holds the raw_items tokens plus
    n_alerts and hour_of_day, the AIT-ADS analog of CSCAS's SignatureText.
    """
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
    """Every alert group of scenario under grouping_method, including mixed and
    unlabelled ones. The grouping is ingested first if it is not cached. This is
    the first half of _load_encoded_ait_ads, without encoding or label filtering.
    """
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
    """Ingest (if needed) and encode scenario under the AIT-ADS base schema.

    Returns the labeled df (Label and text columns added, unlabelled and mixed
    rows dropped) and the AlertGroup list filtered and ordered to match it by
    position. Both public loaders slice this the same way, so they cannot
    disagree about which rows a split contains.
    """
    cache_dir = cache_dir or (CACHE_DIR / scenario / "groups" / grouping_method)
    alert_groups = load_ait_ads_alert_groups(scenario, grouping_method, cache_dir)

    df, _schema = encode_and_cache_alert_groups(
        scenario, alert_groups, "base", cache_dir
    )
    df = df.reset_index(drop=True)
    # The df rows follow the order of the alert_groups list passed in, so text
    # can be zipped back on by position.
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
    """Ingest (if needed), encode and chronologically split scenario. Returns
    (train, test) DataFrames with Label (0/1) and text columns.

    grouping_method must be one of GROUPING_METHODS. alertbert and deepcase raise
    ValueError for scenarios in _ait_ads_grouping.LEAKAGE_SCENARIOS.

    For fixed_window, time_delta and cscas_grouping this mirrors steps 1 to 5 of
    experiments/baseline.py, so it scores the same alert groups as every other
    AIT-ADS experiment.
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
    """Same split as load_ait_ads_baseline_split, plus the (train_groups,
    test_groups) AlertGroup lists aligned by position with (train, test).
    ait_ads_mining.py needs the AlertGroup objects to run attribute mining on the
    train split, as cscas_mining.py does for CSCAS.
    """
    df, alert_groups = _load_encoded_ait_ads(scenario, grouping_method, cache_dir)
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    train_groups = alert_groups[:split_idx]
    test_groups = alert_groups[split_idx:]
    return train, test, train_groups, test_groups

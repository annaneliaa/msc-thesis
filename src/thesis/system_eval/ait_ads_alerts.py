"""AIT-ADS alert-level helpers shared by the AIT-ADS experiments that score
mixed groups: the DeepCASE head-to-head (deepcase_ait_ads) and the AIT-ADS grouping comparison (ait_ads_table59).

Kept free of torch/DeepCASE imports on purpose: importing torch next to
xgboost segfaults on macOS (OpenMP clash), and ait_ads_table59 trains xgboost.

* split_groups: the within-scenario chronological 70/30 split of the labelled
  groups (identical to mining_comparison.scenario_split over
  mining_mini_experiment.labelled), with mixed / unlabelled groups starting at
  or after the cut added to the test side.
* _read_tokenized / alert_labels / attach_alerts: every alert with its own
  time-window label, matched to its train or test group.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from thesis.schemas.groups import AlertGroup

BENIGN_LABEL = "false_positive"
SPLIT_TEST_FRAC = 0.3  # = mining_comparison.SPLIT_TEST_FRAC


def labelled(groups: list[AlertGroup]) -> list[AlertGroup]:
    """Groups with a clean label (= mining_mini_experiment.labelled)."""
    return [g for g in groups if g.group_label in ("attack", "benign")]


def scenario_split(
    groups: list[AlertGroup], test_frac: float = SPLIT_TEST_FRAC
) -> tuple[list[AlertGroup], list[AlertGroup]]:
    """= mining_comparison.scenario_split: the first int((1 - test_frac) * n)
    of one scenario's labelled groups (time order) train, the rest test."""
    cut = int(len(groups) * (1 - test_frac))
    return groups[:cut], groups[cut:]


def split_groups(
    groups: list[AlertGroup],
) -> tuple[list[AlertGroup], list[AlertGroup], int]:
    """(labelled training groups, test groups, cut ts). Training/test of the
    labelled groups is exactly scenario_split. Mixed / unlabelled groups
    starting at or after the cut join the test side, earlier ones are
    training-side context only (no group label to train on)."""
    groups = sorted(groups, key=lambda g: g.start_ts)
    tr, te = scenario_split(labelled(groups))
    if not te:
        raise ValueError("empty test split")
    cut = int(te[0].start_ts)
    te_ids = {id(g) for g in te}
    extra = [
        g
        for g in groups
        if g.group_label not in ("attack", "benign") and g.start_ts >= cut
    ]
    test = sorted(te + extra, key=lambda g: g.start_ts)
    assert len({id(g) for g in test}) == len(te_ids) + len(extra)
    return tr, test, cut


def _read_tokenized(scenario: str) -> pd.DataFrame:
    """alert_id, ts, host, short, signature, label of every alert, from the
    tokenized-alert cache (built from data/alerts_csv if missing)."""
    from thesis.grouping.window_sweep import _tok_cache_path, load_and_tokenize

    path = _tok_cache_path(scenario, None)
    if not path.exists():
        load_and_tokenize(scenario)
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    df = pd.DataFrame(
        {
            "alert_id": [r["alert_id"] for r in rows],
            "ts": np.array([int(r["ts"]) for r in rows], dtype=np.int64),
            "host": [r.get("host") or "" for r in rows],
            "short": [r.get("short") or "" for r in rows],
            "signature": [r.get("signature") or "" for r in rows],
            "label_str": [r.get("label") for r in rows],
        }
    )
    del rows
    return df


def alert_labels(label_str: pd.Series) -> np.ndarray:
    """1 = attack: any label other than benign/missing (the group rule of
    grouping.window_sweep._group_label_from_labels)."""
    return (label_str.notna() & (label_str != BENIGN_LABEL)).to_numpy(np.int8)


def attach_alerts(
    alerts: pd.DataFrame,
    train_groups: list[AlertGroup],
    test_groups: list[AlertGroup],
    event_field: str,
) -> pd.DataFrame:
    """Alert table in time order with the split columns (see ScenarioData).

    AIT-ADS has many exact duplicate alerts (same time, host and name), which
    share one alert_id. A group lists such an id once per copy. So alerts and
    group members are matched as (alert_id, k-th copy), the copies are
    identical, so which copy goes where doesn't matter."""
    df = alerts.sort_values("ts", kind="stable").reset_index(drop=True)
    members = [
        (aid, side, i)
        for side, groups in ((0, train_groups), (1, test_groups))
        for i, g in enumerate(groups)
        for aid in (g.alert_ids or [])
    ]
    mem = pd.DataFrame(members, columns=["alert_id", "side", "group"])
    mem["copy"] = mem.groupby("alert_id").cumcount()
    left = pd.DataFrame(
        {"alert_id": df["alert_id"], "copy": df.groupby("alert_id").cumcount()}
    )
    joined = left.merge(mem, on=["alert_id", "copy"], how="left", validate="one_to_one")
    n_missing = len(mem) - int(joined["group"].notna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} group members not in the alert table")
    side = joined["side"].fillna(-1).to_numpy(np.int64)
    grp = joined["group"].fillna(-1).to_numpy(np.int64)
    test_group = np.where(side == 1, grp, -1)
    train_group = np.where(side == 0, grp, -1)
    df["event"] = df[event_field]
    df["label"] = alert_labels(df["label_str"])
    df["is_test"] = test_group != -1
    df["test_group"] = test_group
    df["train_group"] = train_group
    return df[
        [
            "alert_id",
            "ts",
            "host",
            "event",
            "label",
            "is_test",
            "test_group",
            "train_group",
        ]
    ]


def split_groups_overlapping(
    groups: list[AlertGroup],
) -> tuple[list[AlertGroup], list[AlertGroup], int]:
    """Like split_groups, but a mixed / unlabelled group joins the test side
    when it *overlaps* the test period (ends at or after the cut), not only
    when it starts after it. Learned groupings (DeepCASE) build a few huge
    mixed groups that span most of a scenario. Split_groups would leave them
    out of the test set entirely. Callers score only the alerts at or after
    the cut, so every test-period alert counts exactly once."""
    groups = sorted(groups, key=lambda g: g.start_ts)
    tr, te = scenario_split(labelled(groups))
    if not te:
        raise ValueError("empty test split")
    cut = int(te[0].start_ts)
    extra = [
        g
        for g in groups
        if g.group_label not in ("attack", "benign")
        and int(g.end_ts if g.end_ts is not None else g.start_ts) >= cut
    ]
    return tr, sorted(te + extra, key=lambda g: g.start_ts), cut

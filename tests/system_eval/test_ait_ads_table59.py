import numpy as np
import pandas as pd
import pytest

from thesis.system_eval.ait_ads_table59 import (
    Table59Config,
    alert_counts,
    flag_all_f1,
    pooled_table,
    score_test,
)


def test_feature_cols_drop_hour_by_default():
    assert "hour_of_day" not in Table59Config().feature_cols
    assert Table59Config(keep_hour=True).feature_cols[0] == "hour_of_day"


def test_flag_all_f1():
    assert flag_all_f1(50, 100) == pytest.approx(2 * 0.5 / 1.5)
    assert flag_all_f1(0, 100) == 0.0
    assert flag_all_f1(10, 0) == 0.0


def test_alert_counts_per_test_group():
    alerts = pd.DataFrame(
        {
            "is_test": [True, True, True, False, True],
            "test_group": [0, 0, 2, -1, 2],
            "label": [1, 0, 1, 1, 1],
        }
    )
    att, ben = alert_counts(alerts, 3)
    assert att.tolist() == [1, 0, 2]
    assert ben.tolist() == [1, 0, 0]


def test_escalating_a_mixed_group_costs_its_benign_alerts():
    # group 0: small pure attack; group 1: huge mixed group; group 2: pure benign
    a = np.array([5, 10, 0])
    b = np.array([0, 990, 20])
    labelled = np.array([1, -1, 0])
    score = np.array([0.9, 0.8, 0.1])
    only_attack = score_test(np.array([1, 0, 0]), score, a, b, labelled)
    with_mixed = score_test(np.array([1, 1, 0]), score, a, b, labelled)
    # alert level: escalating the mixed group adds 990 false alarms
    assert only_attack["alert_precision"] == 1.0
    assert only_attack["alert_recall"] == pytest.approx(5 / 15)
    assert with_mixed["alert_precision"] == pytest.approx(15 / 1005)
    assert with_mixed["alert_recall"] == 1.0
    # group level: the mixed group counts as an attack group
    assert with_mixed["group_recall"] == 1.0 and with_mixed["group_precision"] == 1.0
    # thesis-style score ignores the mixed group entirely
    assert only_attack["labelled_f1"] == with_mixed["labelled_f1"] == 1.0
    assert with_mixed["alerts_escalated"] == 1005


def test_score_test_handles_nothing_escalated():
    m = score_test(
        np.zeros(2, int),
        np.array([0.2, 0.1]),
        np.array([3, 0]),
        np.array([0, 4]),
        np.array([1, 0]),
    )
    assert m["alert_f1"] == 0.0 and m["group_f1"] == 0.0
    assert m["alert_pr_auc"] == pytest.approx(1.0)


def test_pooled_table_counts_cells_and_deltas():
    rows = []
    for scen, flag in (("fox", 0.3), ("wilson", 0.2)):
        for cond in ("random", "class_weighted"):
            for arm, f1 in (("none", 0.4 if scen == "fox" else 0.0), ("mined", 0.5)):
                rows.append(
                    {
                        "grouping": "cscas_grouping",
                        "scenario": scen,
                        "model": "rf",
                        "condition": cond,
                        "arm": arm,
                        "alert_f1": f1,
                        "flag_all_alert_f1": flag,
                        "flag_all_group_f1": flag,
                    }
                )
    t = pooled_table(pd.DataFrame(rows), "alert")
    r = t.iloc[0]
    assert r["cells"] == 4
    assert r["pct_f1_zero_unmined"] == 50.0
    assert r["f1_unmined_nonzero"] == pytest.approx(0.4)
    assert r["helps"] == 4 and r["hurts"] == 0
    assert r["unmined_beats_flag_all"] == 2  # fox 0.4 > 0.3; wilson 0.0 < 0.2


def test_split_helpers_match_mining_comparison():
    """ait_ads_alerts duplicates scenario_split/labelled to stay torch-free;
    they must not drift from the originals."""
    from types import SimpleNamespace

    from thesis.system_eval import ait_ads_alerts
    from thesis.system_eval.mining_comparison import SPLIT_TEST_FRAC, scenario_split
    from thesis.system_eval.mining_mini_experiment import labelled

    groups = [
        SimpleNamespace(group_label=lab, start_ts=i)
        for i, lab in enumerate(["benign", "attack", "mixed", None] * 5)
    ]
    assert ait_ads_alerts.SPLIT_TEST_FRAC == SPLIT_TEST_FRAC
    assert ait_ads_alerts.labelled(groups) == labelled(groups)
    assert ait_ads_alerts.scenario_split(labelled(groups)) == scenario_split(
        labelled(groups)
    )


def test_split_groups_puts_late_mixed_groups_in_test():
    from types import SimpleNamespace

    from thesis.system_eval.ait_ads_alerts import split_groups

    labels = ["benign"] * 7 + ["mixed"] + ["benign", "attack", "mixed"]
    groups = [
        SimpleNamespace(group_label=lab, start_ts=i) for i, lab in enumerate(labels)
    ]
    train, test, cut = split_groups(groups)
    assert all(g.group_label in ("attack", "benign") for g in train)
    assert [g.group_label for g in test].count(
        "mixed"
    ) == 2  # both mixed groups start after the cut
    assert len(train) == int(9 * 0.7)


def test_overlapping_split_keeps_mixed_groups_that_span_the_cut():
    from types import SimpleNamespace

    from thesis.system_eval.ait_ads_alerts import split_groups, split_groups_overlapping

    labels = ["benign"] * 7 + ["benign", "attack", "benign"]
    groups = [
        SimpleNamespace(group_label=lab, start_ts=i, end_ts=i)
        for i, lab in enumerate(labels)
    ]
    huge = SimpleNamespace(group_label="mixed", start_ts=1, end_ts=9)  # spans the cut
    early = SimpleNamespace(group_label="mixed", start_ts=0, end_ts=2)  # ends before it
    _, test_old, _ = split_groups(groups + [huge, early])
    _, test_new, cut = split_groups_overlapping(groups + [huge, early])
    assert huge not in test_old
    assert huge in test_new and early not in test_new

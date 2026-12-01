from __future__ import annotations

import pandas as pd
import pytest

from thesis.system_eval.deepcase_audit_curve import parse_folder, run_audit_curve


def test_parse_folder():
    assert parse_folder("schedule_audit-on") == ("schedule", 0.05)
    assert parse_folder("schedule_audit-on_rate-0.01") == ("schedule", 0.01)
    assert parse_folder("combined_audit-auto_rate-0.1") == ("combined", 0.1)
    assert parse_folder("schedule_audit-off") == ("schedule", 0.0)
    assert parse_folder("never_audit-auto") == ("never", 0.0)
    assert parse_folder("something_else") is None


def _run(root, folder, seed, f1, budget, audit, events):
    d = root / folder / "stratified_b0" / f"seed{seed}" / "cscas" / "20260101_000000"
    d.mkdir(parents=True)
    pd.DataFrame(
        {
            "model": "rf",
            "horizon_window_index": [0, 1, 2],
            "f1": [None, f1, f1],
            "recall": 0.8,
            "precision": 0.9,
            "ledger_budget_labels": [budget - 2 * audit, budget - audit, budget],
            "ledger_n_audit_labels": [0, audit, audit],
            "ledger_workload_labels": [10, 20, 30],
        }
    ).to_csv(d / "per_horizon_results.csv", index=False)
    if events:
        pd.DataFrame({"model": "rf", "executed": True, "action": events}).to_csv(
            d / "events.csv", index=False
        )
    else:
        (d / "events.csv").write_text("\n")


def test_run_audit_curve(tmp_path):
    root = tmp_path / "ours"
    for seed in (0, 1):
        _run(root, "never_audit-auto", seed, 0.80, 100, 0, [])
        _run(root, "schedule_audit-on", seed, 0.90, 200, 50, ["REMINE_AND_RETRAIN"] * 3)
        _run(
            root,
            "combined_audit-auto_rate-0.01",
            seed,
            0.85,
            120,
            10,
            ["RETRAIN_ONLY", "REMINE_AND_RETRAIN"],
        )
    (root / "unrelated").mkdir()
    s = run_audit_curve(root, tmp_path / "out").set_index(["policy", "audit_rate"])
    assert s.loc[("schedule", 0.05), "f1_mean"] == pytest.approx(0.90)
    assert s.loc[("schedule", 0.05), "updates_mean"] == 3
    assert s.loc[("combined", 0.01), "remines_mean"] == 1
    assert s.loc[("combined", 0.01), "audit_labels_mean"] == 20
    assert s.loc[("never", 0.0), "updates_mean"] == 0
    assert (tmp_path / "out" / "audit_curve.png").exists()

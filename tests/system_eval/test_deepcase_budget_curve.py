from __future__ import annotations

import shutil

import pytest

from test_deepcase_frozen_comparison import _fixture  # tests/ on sys.path

from thesis.system_eval.deepcase_budget_curve import budget_multiplier, run_budget_curve


def test_budget_multiplier():
    assert budget_multiplier("stratified_b0") == 1.0
    assert budget_multiplier("stratified_x0.25") == 0.25
    assert budget_multiplier("stratified_x4") == 4.0
    assert budget_multiplier("deepcase_items") is None
    assert budget_multiplier("stratified_clusters") is None


def test_run_budget_curve(tmp_path):
    dc, ours, _, _ = _fixture(tmp_path)
    src = ours / "stratified_b0"
    shutil.copytree(src, ours / "stratified_x0.5")
    shutil.copytree(src, ours / "deepcase_items")  # not a budget variant: ignored
    out = tmp_path / "curve"
    summary = run_budget_curve(dc, ours, out)

    o = summary[summary.system == "ours"]
    assert sorted(o.multiplier) == [0.5, 1.0]
    # Fixture budget_b0 = 100 -> 0.5x = 50 labels.
    assert o.set_index("multiplier").loc[0.5, "labels_mean"] == pytest.approx(50)
    d = summary[summary.system == "deepcase"]
    assert len(d) == 1 and d.labels_mean.iloc[0] == 100
    assert {"recall_at_500_mean", "e2e_f1_mean"} <= set(summary.columns)
    for f in ("budget_curve.csv", "budget_curve_per_seed.csv", "budget_curve.png"):
        assert (out / f).exists()
    per_seed = (out / "per_seed.csv").read_text()
    assert "deepcase_items" not in per_seed

"""
Label-budget curve for our system vs DeepCASE (DeepCASE comparison plan step
5.7): how our frozen system's quality changes with the number of initial
labels, B in {0.25, 0.5, 1, 2, 4} x B0, with DeepCASE as one point at B0.

Our runs: run_deepcase_ours.sh, POLICY=never, variants stratified_x<m>
(random stratified sample of m x DeepCASE's per-seed B0) plus stratified_b0
(= 1x). Scored with deepcase_frozen_comparison, so the metrics are exactly
the B4 ones. Per budget we report:
* F1 / recall / precision at our native threshold;
* recall at a fixed analyst workload (items per day, from the workload
  curve), which separates "how well it ranks" from "where the 0.5 threshold
  lands" -- the clusters-only run showed the two can diverge.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.system_eval.deepcase_frozen_comparison import run_frozen_comparison

WORKLOADS = (300, 500, 1000)  # analyst items per day
_X = re.compile(r"^stratified_x([0-9.]+)$")


def budget_multiplier(variant: str) -> float | None:
    if variant == "stratified_b0":
        return 1.0
    m = _X.match(variant)
    return float(m.group(1)) if m else None


def recall_at_workload(curves: pd.DataFrame, workloads=WORKLOADS) -> pd.DataFrame:
    """Recall at each workload (items/day), per (variant, model, seed), for
    the all-signatures subset."""
    c = curves[curves.subset == "all"]
    rows = []
    for (v, m, s), g in c.groupby(["variant", "model", "seed"]):
        g = g.sort_values("items_per_day")
        row = {"variant": v, "model": m, "seed": s}
        for w in workloads:
            row[f"recall_at_{w}"] = float(np.interp(w, g.items_per_day, g.recall))
        rows.append(row)
    return pd.DataFrame(rows)


def build_budget_curve(res: dict, budget_b0: pd.Series) -> pd.DataFrame:
    """Per (system, model, multiplier, seed): labels and metrics."""
    ps = res["per_seed"]
    ps = ps[(ps.subset == "all") & (ps.operating_point == "native")].copy()
    ours = ps[ps.system == "ours"].copy()
    ours["multiplier"] = ours.variant.map(budget_multiplier)
    ours = ours[ours.multiplier.notna()]
    ours["labels"] = [
        round(m * budget_b0.loc[int(s)]) for m, s in zip(ours.multiplier, ours.seed)
    ]
    if not res["curves"].empty:
        ours = ours.merge(
            recall_at_workload(res["curves"]),
            on=["variant", "model", "seed"],
            how="left",
        )
    dc = ps[ps.system == "deepcase"].copy()
    dc["multiplier"] = 1.0
    dc["labels"] = [budget_b0.loc[int(s)] for s in dc.seed]
    keep = [
        "system",
        "model",
        "variant",
        "multiplier",
        "seed",
        "labels",
        "e2e_f1",
        "e2e_recall",
        "e2e_precision",
        "analyst_items_per_day",
    ] + [c for c in ours.columns if c.startswith("recall_at_")]
    return pd.concat([ours, dc], ignore_index=True).reindex(columns=keep)


def summarise_curve(curve: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in curve.columns if c.startswith(("e2e_", "recall_at_"))] + [
        "labels",
        "analyst_items_per_day",
    ]
    g = curve.groupby(["system", "model", "multiplier"])[metrics].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index().sort_values(["system", "model", "multiplier"])


def plot_budget_curve(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ours = summary[summary.system == "ours"]
    dc = summary[summary.system == "deepcase"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [("e2e_f1", "F1 (native threshold)")]
    if "recall_at_500_mean" in summary:
        panels.append(("recall_at_500", "recall at 500 analyst items/day"))
    for ax, (metric, title) in zip(axes, panels):
        for model, g in ours.groupby("model"):
            ax.errorbar(
                g.labels_mean,
                g[f"{metric}_mean"],
                yerr=g[f"{metric}_std"],
                marker="o",
                capsize=3,
                label=f"ours {model}",
            )
        if metric == "e2e_f1" and not dc.empty:
            ax.errorbar(
                dc.labels_mean,
                dc.e2e_f1_mean,
                yerr=dc.e2e_f1_std,
                marker="x",
                color="black",
                linestyle="none",
                capsize=3,
                label="DeepCASE (B0)",
            )
        ax.set_xscale("log")
        ax.set_xlabel("initial labels (log)")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[len(panels) :]:
        ax.axis("off")
    fig.suptitle("Frozen, CSCAS test period: quality vs label budget")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_budget_curve(
    deepcase_run: Path, ours_root: Path, out_dir: Path
) -> pd.DataFrame:
    res = run_frozen_comparison(
        deepcase_run,
        ours_root,
        out_dir,
        variants=lambda v: budget_multiplier(v) is not None,
    )
    budget_b0 = pd.read_csv(deepcase_run / "budget.csv").set_index("seed")["budget_b0"]
    curve = build_budget_curve(res, budget_b0)
    summary = summarise_curve(curve)
    curve.to_csv(out_dir / "budget_curve_per_seed.csv", index=False)
    summary.to_csv(out_dir / "budget_curve.csv", index=False)
    plot_budget_curve(summary, out_dir / "budget_curve.png")
    return summary

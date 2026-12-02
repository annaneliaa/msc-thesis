"""
Audit-rate sweep for our system in the DeepCASE comparison (follow-up to
plan step 5.6): what the 5%-of-suppressed-alerts audit buys, and the
smallest rate at which the monitor still works.

Runs: run_deepcase_ours.sh with VARIANTS=stratified_b0 and
* POLICY=schedule AUDIT=on (retrain every window, audit labels in the pool),
* POLICY=combined AUDIT=auto (our monitor, pattern validity needs the audit),
at AUDIT_RATE in {0.01, 0.02, 0.05, 0.1}. The 5% runs are the B6 ones
(folder without a _rate- suffix). The frozen run and the schedule run
without audit are included as reference points (0 audit labels).

Per (policy, audit rate, model), mean ± std over seeds: F1 / recall /
precision over test windows 1..10, number of executed updates (and how
many were re-mines), total label budget (B0 + audit) and audit labels.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_FOLDER = re.compile(
    r"^(?P<policy>never|schedule|combined)_audit-(?P<audit>auto|on|off)"
    r"(?:_rate-(?P<rate>[0-9.]+))?$"
)
DEFAULT_RATE = 0.05


def parse_folder(name: str) -> tuple[str, float] | None:
    """(policy, effective audit rate) from a run_deepcase_ours.sh folder name,
    or None for folders that aren't part of the sweep."""
    m = _FOLDER.match(name)
    if not m:
        return None
    policy, audit = m["policy"], m["audit"]
    audit_on = audit == "on" or (audit == "auto" and policy == "combined")
    rate = float(m["rate"]) if m["rate"] else DEFAULT_RATE
    return policy, rate if audit_on else 0.0


def _newest_run(seed_dir: Path) -> Path | None:
    runs = sorted(seed_dir.glob("cscas/2*"))
    return runs[-1] if runs else None


def collect(ours_root: Path, variant: str = "stratified_b0") -> pd.DataFrame:
    rows = []
    for folder in sorted(p for p in ours_root.iterdir() if p.is_dir()):
        parsed = parse_folder(folder.name)
        if parsed is None or not (folder / variant).is_dir():
            continue
        policy, rate = parsed
        for seed_dir in sorted((folder / variant).glob("seed*")):
            run = _newest_run(seed_dir)
            if run is None:
                continue
            ph = pd.read_csv(run / "per_horizon_results.csv")
            ph = ph[ph.horizon_window_index > 0]
            try:
                ev = pd.read_csv(run / "events.csv")
                ev = ev[ev.executed.astype(bool)]
            except (pd.errors.EmptyDataError, FileNotFoundError):
                ev = pd.DataFrame(columns=["model", "action"])
            for model, g in ph.groupby("model"):
                g = g.sort_values("horizon_window_index")
                e = ev[ev.model == model]
                rows.append(
                    {
                        "policy": policy,
                        "audit_rate": rate,
                        "model": model,
                        "seed": int(seed_dir.name[4:]),
                        "f1": g.f1.mean(),
                        "recall": g.recall.mean(),
                        "precision": g.precision.mean(),
                        "updates": len(e),
                        "remines": int((e.action == "REMINE_AND_RETRAIN").sum()),
                        "budget_labels": g.ledger_budget_labels.iloc[-1],
                        "audit_labels": g.ledger_n_audit_labels.sum(),
                        "workload_labels": g.ledger_workload_labels.iloc[-1],
                    }
                )
    return pd.DataFrame(rows)


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "f1",
        "recall",
        "precision",
        "updates",
        "remines",
        "budget_labels",
        "audit_labels",
        "workload_labels",
    ]
    g = per_seed.groupby(["policy", "audit_rate", "model"])[metrics].agg(
        ["mean", "std"]
    )
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    out = g.reset_index()
    out.insert(
        3,
        "n_seeds",
        per_seed.groupby(["policy", "audit_rate", "model"]).size().to_numpy(),
    )
    return out.sort_values(["model", "policy", "audit_rate"])


def plot(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(summary.model.unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4), squeeze=False
    )
    style = {"never": "s", "schedule": "o", "combined": "^"}
    for ax, model in zip(axes[0], models):
        s = summary[summary.model == model]
        for policy, g in s.groupby("policy"):
            g = g.sort_values("budget_labels_mean")
            ax.errorbar(
                g.budget_labels_mean,
                g.f1_mean,
                yerr=g.f1_std,
                marker=style.get(policy, "o"),
                capsize=3,
                label=policy,
            )
            for _, r in g.iterrows():
                ax.annotate(
                    f"{r.audit_rate:.0%}",
                    (r.budget_labels_mean, r.f1_mean),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7,
                )
        ax.set_xscale("log")
        ax.set_xlabel("total label budget (B0 + audit, log)")
        ax.set_ylabel("F1, test windows 1-10")
        ax.set_title(f"Ours ({model}): F1 vs audit labels")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_audit_curve(ours_root: Path, out_dir: Path) -> pd.DataFrame:
    per_seed = collect(ours_root)
    if per_seed.empty:
        raise ValueError(f"no sweep runs found under {ours_root}")
    summary = summarise(per_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out_dir / "audit_curve_per_seed.csv", index=False)
    summary.to_csv(out_dir / "audit_curve.csv", index=False)
    plot(summary, out_dir / "audit_curve.png")
    return summary

"""Accuracy vs. adaptation cost per update policy on CSCAS (RQ4 + RQ6 figure).

x = adaptation cost (number of executed updates, or total update time sum L_i, log),
y = mean F1 over the test windows W1..W(n-1). One point per policy x granularity x model,
lines join a policy across granularities (0.1 / 0.05 / 0.02 = 10 / 20 / 50 windows).
Marker fill = share of updates that re-mine (empty = retrain only, half = some, full = all;\nzero-update policies solid). Numbers next to always/combined = windows (10/20/50).\nOne panel per model. XGBoost monitor points come from the 25 Nov runs (see XGB_MONITOR_RUNS).

Loading and cost definitions follow 04_system_operations.ipynb §1-3, except that the
monitor runs are the post-fix 30 Nov runs (the notebook still pins the 25 Nov ones).
L_i = t_mining + t_retrain + t_deploy per executed update, setup excluded. For the always
policy t_mining is the monitor runs' mean uncached re-mine time at the same (gran, model)
(its own mining steps were cache hits). Serving time is NOT used: it was measured under
different background load per run. Plots only from saved results.

Usage: python plot_accuracy_cost.py [--x updates|time] [--with-thesis]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_decay_timeline as style  # noqa: F401  (rcParams + palette, Fig. 1 style)
from plot_decay_timeline import (
    BLUE,
    GREY,
    INK,
    LIGHT_BLUE,
    MUTED,
    COLUMN_W_IN,
    FS,
    FS_SMALL,
)

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "artifacts" / "experiments"
OUT = Path(__file__).resolve().parent / "img" / "paper"
FEATURE_SET, MODELS, GRANS = "symbolic", ["rf", "xgboost"], [0.1, 0.05, 0.02]
RUNS = {
    "never": [
        EXP / "temporal_decay/cscas/20261128_095048",
        EXP / "temporal_decay/cscas/20261128_115921",
    ],
    "always": EXP / "rolling_walk_forward/cscas/20261128_102658",
    "monitor: thesis": EXP
    / "monitor_attached/cscas/20261125_122218",  # optional faint reference
    "monitor: feedback": EXP / "monitor_attached/cscas/20261130_173036",
    "monitor: combined": EXP / "monitor_attached/cscas/20261130_175726",
}
# The 30 Nov monitor reruns are RF only. Their RF/symbolic F1 and update sequence are
# bit-identical to the 25 Nov runs notebook 04 pins, so XGBoost monitor points come from those
# (only timings differ between the two pairs: machine load).
XGB_MONITOR_RUNS = {
    "monitor: feedback": EXP / "monitor_attached/cscas/20261125_110537",
    "monitor: combined": EXP / "monitor_attached/cscas/20261125_112254",
}
MONITORS = ["monitor: thesis", "monitor: feedback", "monitor: combined"]
ALWAYS_MINING_SOURCE = ["monitor: feedback", "monitor: combined"]
STYLE = {  # policy -> (label, colour, line style)
    "never": ("never", GREY, (0, (3, 1.5))),
    "always": ("always (re-mine + retrain)", INK, (0, (1, 1))),
    "monitor: thesis": ("thesis monitor", "#d0d0d0", "-"),
    "monitor: feedback": ("feedback monitor", LIGHT_BLUE, "-"),
    "monitor: combined": ("combined monitor", BLUE, "-"),
}
MODEL_MARKER = {"rf": "o", "xgboost": "s"}


def _events(run: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(run / "events.csv")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(
            columns=[
                "feature_set",
                "granularity",
                "model",
                "executed",
                "action",
                "t_mining_s",
                "t_retrain_s",
                "t_deploy_s",
            ]
        )


def load_table() -> pd.DataFrame:
    win, ev = [], []
    td = pd.concat(
        [
            pd.read_csv(p / "per_horizon_results.csv", low_memory=False)
            for p in RUNS["never"]
        ]
    )
    td = td[td.feature_set.eq(FEATURE_SET) & (td.horizon_window_index >= 1)]
    win.append(td.assign(policy="never"))
    wf = pd.read_csv(RUNS["always"] / "per_step_results.csv", low_memory=False)
    wf = wf[wf.feature_set.eq(FEATURE_SET)].assign(policy="always")
    win.append(wf)
    srcs = [(pol, RUNS[pol], None) for pol in MONITORS]
    srcs += [(pol, run, "xgboost") for pol, run in XGB_MONITOR_RUNS.items()]
    for pol, run, only in srcs:
        ph = pd.read_csv(run / "per_horizon_results.csv", low_memory=False)
        ph = ph[ph.feature_set.eq(FEATURE_SET) & (ph.horizon_window_index >= 1)]
        e = _events(run)
        if len(e):
            e = e[e.executed.astype(bool) & e.feature_set.eq(FEATURE_SET)]
        if only:
            ph, e = ph[ph.model.eq(only)], e[e.model.eq(only)]
        win.append(ph.assign(policy=pol))
        ev.append(e.assign(policy=pol))
    w = pd.concat(
        [f[["policy", "granularity", "model", "f1"]] for f in win], ignore_index=True
    )
    w = w[w.granularity.isin(GRANS) & w.model.isin(MODELS)]

    ev = pd.concat([e for e in ev if len(e)], ignore_index=True)
    ev["is_remine"] = ev.action.eq("REMINE_AND_RETRAIN")
    ev["L_s"] = (
        ev[["t_mining_s", "t_retrain_s", "t_deploy_s"]]
        .astype(float)
        .fillna(0)
        .sum(axis=1)
    )
    mine_ref = (
        ev[ev.policy.isin(ALWAYS_MINING_SOURCE) & ev.is_remine]
        .groupby(["granularity", "model"])
        .t_mining_s.mean()
    )
    aw = wf[["granularity", "model", "fit_wall_s"]].join(
        mine_ref, on=["granularity", "model"]
    )
    if (
        aw.t_mining_s.isna().any()
    ):  # no monitor re-mine for this (gran, model): borrow same-gran mean
        by_gran = (
            ev[ev.policy.isin(ALWAYS_MINING_SOURCE) & ev.is_remine]
            .groupby("granularity")
            .t_mining_s.mean()
        )
        aw["mining_borrowed"] = aw.t_mining_s.isna()
        aw["t_mining_s"] = aw.t_mining_s.fillna(aw.granularity.map(by_gran))
    aw = aw.assign(policy="always", is_remine=True, L_s=aw.t_mining_s + aw.fit_wall_s)
    upd = pd.concat(
        [
            ev[["policy", "granularity", "model", "is_remine", "L_s"]],
            aw[["policy", "granularity", "model", "is_remine", "L_s"]],
        ],
        ignore_index=True,
    )

    keys = ["policy", "granularity", "model"]
    T = (
        w.groupby(keys)
        .f1.agg(f1_mean="mean", n_windows="size")
        .join(
            upd.groupby(keys).agg(
                n_updates=("L_s", "size"),
                n_remines=("is_remine", "sum"),
                L_mean_s=("L_s", "mean"),
                L_total_s=("L_s", "sum"),
            )
        )
        .reset_index()
    )
    T[["n_updates", "n_remines", "L_total_s"]] = T[
        ["n_updates", "n_remines", "L_total_s"]
    ].fillna(0)
    T["remine_share"] = np.where(
        T.n_updates > 0, T.n_remines / T.n_updates.replace(0, 1), 0.0
    )
    return T


def plot(
    T: pd.DataFrame, xmode: str, with_thesis: bool, width: float, height: float
) -> Path:
    """One panel per model (RF | XGBoost), shared y."""
    col, xlabel = (
        ("n_updates", "Updates executed (log)")
        if xmode == "updates"
        else ("L_total_s", r"Total update time $\sum L_i$ (s, log)")
    )
    # zero-update policies (never, thesis monitor) sit on a separate "0" tick left of the log axis
    pos = T.loc[T[col] > 0, col]
    x0 = 10 ** (np.floor(np.log10(pos.min())) - 0.3)
    cand = np.outer(10.0 ** np.arange(-1, 4), [1, 2, 5]).ravel()
    ticks = [t for t in cand if pos.min() / 1.3 <= t <= pos.max() * 1.3]
    pols = [p for p in STYLE if with_thesis or p != "monitor: thesis"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(width, height), sharey=True)
    for ax, model in zip(axes, MODELS):
        ax.grid(axis="y")
        for pol in pols:
            _, c, ls = STYLE[pol]
            d = T[(T.policy == pol) & (T.model == model)].sort_values(
                "granularity", ascending=False
            )
            if d.empty:
                continue
            x = np.where(d[col] > 0, d[col], x0)
            ax.plot(x, d.f1_mean, color=c, ls=ls, lw=0.9, zorder=2)
            for xi, (_, r) in zip(x, d.iterrows()):
                # fill = share of re-mines: none (retrain only) / half (some) / full (all);
                # policies with no update at all are drawn solid
                full = r.n_updates == 0 or r.remine_share >= 0.999
                kw = (
                    dict(mfc=c)
                    if full
                    else (
                        dict(mfc="white")
                        if r.remine_share <= 0
                        else dict(mfc=c, fillstyle="bottom", mfcalt="white")
                    )
                )
                ax.plot(
                    xi,
                    r.f1_mean,
                    marker="o",
                    ms=3.4,
                    mec=c,
                    mew=0.8,
                    ls="none",
                    zorder=3,
                    **kw,
                )
                if pol in ("always", "monitor: combined"):
                    up = (
                        pol == "always"
                    )  # always labels above, combined below: they meet near x=10
                    ax.annotate(
                        f"{int(round(1 / r.granularity))}",
                        (xi, r.f1_mean),
                        xytext=(0, 3 if up else -3.5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if up else "top",
                        fontsize=FS_SMALL - 1,
                        color=MUTED,
                    )
        ax.set_xscale("log")
        ax.axvspan(x0 / 1.5, x0 * 1.5, color="#f4f4f4", lw=0, zorder=0)
        ax.set_xticks([x0] + ticks, ["0"] + [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(x0 / 1.7, pos.max() * 1.6)
        ax.set_title({"rf": "RF", "xgboost": "XGBoost"}[model], fontsize=FS, pad=2)
    axes[0].set_ylabel("Mean F1 (test windows)")
    shown = T[T.policy.isin(pols)].f1_mean
    axes[0].set_ylim(np.floor((shown.min() - 0.005) * 100) / 100, shown.max() + 0.012)
    fig.supxlabel(xlabel, fontsize=FS)
    h = [
        Line2D(
            [],
            [],
            color=STYLE[p][1],
            ls=STYLE[p][2],
            lw=0.9,
            marker="o",
            ms=3.0,
            mfc=STYLE[p][1],
            mec=STYLE[p][1],
            label=STYLE[p][0],
        )
        for p in pols
    ]
    h += [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec=MUTED,
            ms=3.4,
            label="retrain only",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc=MUTED,
            mfcalt="white",
            fillstyle="bottom",
            mec=MUTED,
            ms=3.4,
            label="some re-mines",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc=MUTED,
            mec=MUTED,
            ms=3.4,
            label="all re-mine",
        ),
    ]
    fig.legend(handles=h, loc="outside upper center", ncol=2, fontsize=FS_SMALL - 0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"accuracy_cost_{xmode}"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    return stem


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--x", choices=["updates", "time", "both"], default="both")
    p.add_argument(
        "--with-thesis",
        action="store_true",
        help="add the thesis monitor as a faint reference",
    )
    p.add_argument("--width", type=float, default=COLUMN_W_IN)
    p.add_argument("--height", type=float, default=2.6)
    a = p.parse_args()
    T = load_table()
    with pd.option_context("display.width", 200):
        print(T.round(3).to_string(index=False))
    for xm in ["updates", "time"] if a.x == "both" else [a.x]:
        print("->", plot(T, xm, a.with_thesis, a.width, a.height))


if __name__ == "__main__":
    main()

"""Decay-and-adaptation timeline on CSCAS (main evaluation figure).

Top panel: F1 per test window for
  * frozen Base            (temporal_decay, feature_set=baseline)
  * frozen Base+mined      (temporal_decay, feature_set=symbolic)
  * always-retrain Base+mined (rolling_walk_forward, feature_set=symbolic)
  * combined-monitor Base+mined (monitor_attached trigger=combined, feature_set=symbolic)
with the monitor's executed updates marked (RETRAIN_ONLY vs REMINE_AND_RETRAIN).
Bottom panel: signatures seen for the first time in each test window (never in
the source window W_src nor in any earlier test window), attack-only vs
benign-only as in Fig. 1b.

Plots only from saved results -- nothing is trained or mined here.

Window alignment (all runs use source_split_mode=baseline_split):
  * x = horizon window index h = 1..n-1 over the post-split test period,
    windows of equal *group count* (pipeline.compute_window_bounds).
  * temporal_decay / monitor_attached: row h scores window h. h = 0 is the
    held-out 30% of W_src, not a test window -- drawn apart (x = 0, left of a
    break) or dropped with --no-h0.
  * rolling_walk_forward: step_i trains on W_i and scores W_{i+1}, so it is
    plotted at h = step_i + 1 (no h = 0 point).
  * monitor events.csv: an update decided at window h is made *after* h is
    scored, so it first affects h + 1. The marker sits on the h point (the
    window whose monitor snapshot triggered it).
  * signature bars use the same WindowScheme on the same cached alert_groups,
    and the script asserts that its per-window group counts equal the runs'
    n_alert_groups.

Usage:
  python plot_decay_timeline.py                      # gran 0.1, 0.05, 0.02, RF
  python plot_decay_timeline.py --gran 0.05 --model rf --with-feedback
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from thesis.system_eval.signature_leakage import load_cscas_signature_lookup
from thesis.system_eval.temporal_decay import WindowScheme, _resolve_baseline_split_idx

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "artifacts" / "experiments"
OUT = Path(__file__).resolve().parent / "img" / "paper"
GROUPS_JSON = (
    REPO
    / "artifacts/cache/cscas/groups/cscas_pregrouped/alert_groups/alert_groups_raw.json"
)
SIG_CACHE = REPO / "artifacts/cache/cscas/decay_timeline_group_signatures.parquet"
SPLIT_TIME = "2022-01-26 06:23:21+02:00"  # config.json source_split_time of every run

FROZEN_RUNS = {  # granularity -> temporal_decay run
    0.1: "temporal_decay/cscas/20261128_095048",
    0.05: "temporal_decay/cscas/20261128_095048",
    0.02: "temporal_decay/cscas/20261128_115921",
}
WALK_RUN = "rolling_walk_forward/cscas/20261128_102658"
MONITOR_RUN = "monitor_attached/cscas/20261130_175726"  # trigger=combined
FEEDBACK_RUN = "monitor_attached/cscas/20261130_173036"  # trigger=feedback

# ---------------------------------------------------------------- style (Fig. 1)
RED, BLUE, GREY, INK, MUTED = "#e0484b", "#3a7fdc", "#a6a6a6", "#1a1a1a", "#555555"
LIGHT_BLUE = "#9dc0ee"
SHADE = "#ececec"
COLUMN_W_IN, TEXTWIDTH_IN = 3.5, 7.16  # IEEE two-column
FS, FS_SMALL = 7.5, 6.5
mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
        "font.size": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL,
        "legend.fontsize": FS_SMALL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "axes.labelpad": 2.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.15,
        "legend.columnspacing": 1.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.01,
        "figure.constrained_layout.h_pad": 0.01,
        "pdf.fonttype": 42,
        "savefig.bbox": None,
    }
)

LINES = {  # key -> (label, style kwargs)
    "frozen_base": ("Base, frozen", dict(color=GREY, ls=(0, (3, 1.5)), lw=1.0)),
    "frozen_mined": ("Base+mined, frozen", dict(color=BLUE, ls=(0, (3, 1.5)), lw=1.0)),
    "always": ("Base+mined, always retrain", dict(color=INK, ls=(0, (1, 1)), lw=1.0)),
    "feedback": (
        "Base+mined, feedback monitor",
        dict(color=LIGHT_BLUE, ls="-", lw=0.9),
    ),
    "monitor": ("Base+mined, monitor", dict(color=BLUE, ls="-", lw=1.3)),
}


# ---------------------------------------------------------------- results
def _sel(df: pd.DataFrame, fs: str, model: str, gran: float) -> pd.DataFrame:
    m = (df.feature_set == fs) & (df.model == model) & np.isclose(df.granularity, gran)
    return df[m]


def load_f1(
    gran: float, model: str, with_feedback: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wide frame indexed by scored window h (0 = source holdout), one F1 column
    per line, plus the monitor's executed events and the window sizes per run."""
    frozen = pd.read_csv(EXP / FROZEN_RUNS[gran] / "per_horizon_results.csv")
    walk = pd.read_csv(EXP / WALK_RUN / "per_step_results.csv")
    mon = pd.read_csv(EXP / MONITOR_RUN / "per_horizon_results.csv")

    cols, sizes = {}, {}
    for key, fs in [("frozen_base", "baseline"), ("frozen_mined", "symbolic")]:
        d = _sel(frozen, fs, model, gran).set_index("horizon_window_index").sort_index()
        cols[key], sizes[key] = d.f1, d.n_alert_groups
    w = _sel(walk, "symbolic", model, gran).copy()
    w["h"] = w.step_i + 1  # step i trains on W_i, scores W_{i+1}
    w = w.set_index("h").sort_index()
    cols["always"], sizes["always"] = w.f1, w.n_alert_groups
    runs = [("monitor", MONITOR_RUN, mon)]
    if with_feedback:
        runs.append(
            (
                "feedback",
                FEEDBACK_RUN,
                pd.read_csv(EXP / FEEDBACK_RUN / "per_horizon_results.csv"),
            )
        )
    events = {}
    for key, run, df in runs:
        d = (
            _sel(df, "symbolic", model, gran)
            .set_index("horizon_window_index")
            .sort_index()
        )
        if d.empty:
            raise SystemExit(
                f"{run}: no symbolic/{model}/gran={gran} rows (monitor runs are RF only)"
            )
        cols[key], sizes[key] = d.f1, d.n_alert_groups
        ev = _sel(pd.read_csv(EXP / run / "events.csv"), "symbolic", model, gran)
        events[key] = ev[ev.executed.astype(bool)].sort_values("horizon_window_index")
    return pd.DataFrame(cols), pd.DataFrame(sizes), events


# ---------------------------------------------------------------- signatures
def load_group_signatures() -> pd.DataFrame:
    """One row per alert group in the exact order the experiments use
    (alert_groups_raw.json order, stable-sorted by start_ts as in
    load_scenario_context): start_ts, label, SignatureID. Streamed from the
    3 GB JSON with grep (only the three top-level fields), cached as parquet."""
    if SIG_CACHE.exists():
        return pd.read_parquet(SIG_CACHE)
    print(
        f"[sig] streaming {GROUPS_JSON.name} (one-off, cached to {SIG_CACHE.name}) ..."
    )
    out = subprocess.run(
        [
            "grep",
            "-E",
            r'^    "(alert_group_id|start_ts|group_label)": ',
            str(GROUPS_JSON),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    gid, ts, lab = [], [], []
    for line in out:
        k, v = line.strip().split(": ", 1)
        v = v.rstrip(",")
        if k == '"alert_group_id"':
            gid.append(v.strip('"'))
        elif k == '"start_ts"':
            ts.append(int(v))
        else:
            lab.append(None if v == "null" else v.strip('"'))
    if not len(gid) == len(ts) == len(lab):
        raise RuntimeError(
            f"field count mismatch: {len(gid)} ids, {len(ts)} ts, {len(lab)} labels"
        )
    g = pd.DataFrame({"group_id": gid, "start_ts": ts, "label": lab})
    g = g.sort_values("start_ts", kind="stable").reset_index(drop=True)
    sig = load_cscas_signature_lookup().reindex(g.group_id)
    if sig.isna().any():
        raise RuntimeError(
            f"{int(sig.isna().sum())} groups missing from the SignatureID lookup"
        )
    g["signature_id"] = sig.astype(int).to_numpy()
    SIG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    g.drop(columns="group_id").to_parquet(SIG_CACHE)
    return g.drop(columns="group_id")


class _TS:  # what _resolve_baseline_split_idx needs from an AlertGroup
    __slots__ = ("start_ts",)

    def __init__(self, t):
        self.start_ts = t


def new_signatures_per_window(
    groups: pd.DataFrame, gran: float
) -> tuple[pd.DataFrame, WindowScheme]:
    """Per test window h >= 1: number of attack-only / benign-only / mixed
    signatures (class over the whole dataset, as in Fig. 1b) whose first group
    falls in window h, i.e. never seen in W_src or any earlier test window."""
    split_idx = _resolve_baseline_split_idx(
        [_TS(t) for t in groups.start_ts.to_numpy()], SPLIT_TIME
    )
    scheme = WindowScheme("baseline_split", len(groups), split_idx)
    n_win = scheme.n_windows(gran)
    win = np.zeros(len(groups), dtype=int)  # 0 = W_src
    for h in range(1, n_win):
        s, e = scheme.target_bounds(gran, h)
        win[s:e] = h
    g = groups.assign(win=win, attack=(groups.label == "attack").astype(int))
    cls = g.groupby("signature_id").attack.agg(["min", "max"])
    sig_cls = pd.Series(
        np.where(
            cls["max"] == 0, "benign", np.where(cls["min"] == 1, "attack", "mixed")
        ),
        index=cls.index,
    )
    first_win = g.groupby("signature_id").win.min()
    tab = pd.crosstab(first_win, sig_cls.reindex(first_win.index)).reindex(
        range(n_win), fill_value=0
    )
    for c in ("attack", "benign", "mixed"):
        if c not in tab:
            tab[c] = 0
    tab["n_groups"] = pd.Series(win).value_counts().reindex(range(n_win)).to_numpy()
    tab["start"] = (
        pd.to_datetime(g.groupby("win").start_ts.min(), unit="s", utc=True)
        .dt.tz_convert("Europe/Prague")
        .reindex(range(n_win))
    )
    tab.index.name = "h"
    return tab, scheme


# ---------------------------------------------------------------- figure
def plot(
    gran: float,
    model: str,
    groups: pd.DataFrame,
    with_feedback: bool,
    show_h0: bool,
    width: float,
    height: float,
    out_stem: str | None,
) -> dict:
    f1, sizes, events = load_f1(gran, model, with_feedback)
    sigs, scheme = new_signatures_per_window(groups, gran)
    n_win = scheme.n_windows(gran)
    test = np.arange(1, n_win)

    # alignment checks: same windows, same groups, in every run and in the bars
    assert sorted(f1.index) == list(range(n_win)), (sorted(f1.index), n_win)
    for key, col in sizes.items():
        got = col.loc[test].to_numpy()
        want = sigs.n_groups.loc[test].to_numpy()
        assert np.array_equal(
            got, want
        ), f"{key}: window sizes differ from the signature windows"
    # Not asserted: the monitor mines its source schema with
    # mine_symbolic_and_dynamic_schema (monitor_drift.fit_source_window_and_dynamic_schema),
    # temporal_decay with the cached slice miner, so the two Base+mined models
    # at h0 are not identical (Base, nothing mined, matches exactly).
    first_upd = int(events["monitor"].horizon_window_index.min())
    same = np.allclose(
        f1.loc[1:first_upd, "monitor"], f1.loc[1:first_upd, "frozen_mined"]
    )

    fig, (ax, axb) = plt.subplots(
        2,
        1,
        figsize=(width, height),
        sharex=True,
        gridspec_kw=dict(height_ratios=[3, 1.15]),
    )
    x0 = (
        -0.9 if n_win <= 25 else -2.0
    )  # where the source-holdout point sits, left of the break
    ax.grid(axis="y")
    order = (
        ["frozen_base", "frozen_mined", "always"]
        + (["feedback"] if with_feedback else [])
        + ["monitor"]
    )
    for key in order:
        label, kw = LINES[key]
        ax.plot(
            test,
            f1.loc[test, key],
            label=label,
            zorder=3 if key == "monitor" else 2,
            **kw,
        )
        if show_h0 and key != "always" and key != "feedback":
            ax.plot(
                [x0],
                [f1.loc[0, key]],
                marker="o",
                ms=2.6,
                mfc="white",
                mec=kw["color"],
                mew=0.8,
                ls="none",
                zorder=4,
            )

    ev = events["monitor"]
    ms = 3.6 if n_win <= 25 else 3.0
    for action, mk in [
        ("RETRAIN_ONLY", dict(marker="o", mfc="white", ms=ms)),
        ("REMINE_AND_RETRAIN", dict(marker="D", mfc=BLUE, ms=ms)),
    ]:
        h = ev.loc[ev.action == action, "horizon_window_index"].to_numpy()
        ax.plot(h, f1.loc[h, "monitor"], ls="none", mec=BLUE, mew=0.9, zorder=5, **mk)

    lo = min(0.45, float(np.floor(f1.loc[test].min().min() * 20) / 20))
    ax.set_ylim(lo, 1.0)
    ax.set_yticks(np.arange(np.ceil(lo * 10) / 10, 1.001, 0.1))
    ax.set_ylabel("F1")

    # legend: lines, then the two update markers
    handles = [Line2D([], [], **LINES[k][1], label=LINES[k][0]) for k in order]
    handles += [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec=BLUE,
            mew=0.9,
            ms=ms,
            label="retrain",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="D",
            mfc=BLUE,
            mec=BLUE,
            mew=0.9,
            ms=ms,
            label="re-mine + retrain",
        ),
    ]
    # bottom panel: new signatures per test window. The axis is capped at a
    # few times the typical window so one burst (12 Feb) doesn't flatten the
    # rest; a clipped bar is labelled with its value.
    att, ben = sigs.loc[test, "attack"], sigs.loc[test, "benign"]
    vals = np.sort(np.r_[att.to_numpy(), ben.to_numpy()])
    cap = (
        max(10.0, float(np.ceil(1.6 * vals[-2] / 10) * 10))
        if len(vals) > 1
        else max(vals.max(), 1)
    )
    cap = max(cap, float(vals[-1])) if vals[-1] <= 1.3 * cap else cap
    bw = 0.38
    axb.bar(
        test - bw / 2,
        att.clip(upper=cap),
        width=bw,
        color=RED,
        lw=0,
        label=f"attack-only ({int(att.sum())})",
    )
    axb.bar(
        test + bw / 2,
        ben.clip(upper=cap),
        width=bw,
        color=BLUE,
        lw=0,
        label=f"benign-only ({int(ben.sum())})",
    )
    for h, v in att[att > cap].items():
        axb.text(
            h - bw / 2 + 0.45,
            cap * 0.97,
            f"{int(v)}",
            ha="left",
            va="top",
            fontsize=FS_SMALL,
            color=INK,
        )
    axb.grid(axis="y")
    axb.set_ylabel("New sigs.")
    axb.set_ylim(0, cap * 1.3)
    # one legend for both panels, above the top axes (column-major: lines | markers + bars)
    handles += [
        Patch(color=RED, lw=0, label=f"new attack-only sigs. ({int(att.sum())})"),
        Patch(color=BLUE, lw=0, label=f"new benign-only sigs. ({int(ben.sum())})"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
        fontsize=FS_SMALL - 0.5,
        borderaxespad=0.3,
    )

    # x axis: window index; holdout point apart behind a break
    step = 1 if n_win <= 12 else (2 if n_win <= 25 else 5)
    ticks = [t for t in test if t == 1 or t % step == 0]
    if show_h0:
        axb.set_xticks([x0] + ticks, [r"src"] + [str(t) for t in ticks])
        for a in (ax, axb):
            a.axvspan(x0 - 0.6, 0.0, color=SHADE, lw=0, zorder=0)
    else:
        axb.set_xticks(ticks)
    axb.set_xlim((x0 - 0.6) if show_h0 else 0.4, n_win - 0.4)
    # day of the test period for the first and last window
    d0 = sigs.loc[1, "start"].normalize()
    day = lambda h: (sigs.loc[h, "start"] - d0) / pd.Timedelta(days=1)  # noqa: E731
    axb.set_xlabel(
        f"Test window ({n_win - 1} windows, "
        f"{sigs.loc[1, 'start']:%d %b} -- {pd.Timestamp(groups.start_ts.iloc[-1], unit='s'):%d %b})"
    )

    stem = out_stem or f"decay_timeline_{model}_g{str(gran).replace('.', '')}"
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)

    summary = {
        "gran": gran,
        "model": model,
        "n_test_windows": n_win - 1,
        "mean_f1_test": f1.loc[test].mean().round(3).to_dict(),
        "h0_f1": f1.loc[0].dropna().round(3).to_dict(),
        "last_f1": f1.loc[n_win - 1].round(3).to_dict(),
        "updates": [(int(r.horizon_window_index), r.action) for r in ev.itertuples()],
        "monitor_equals_frozen_until_first_update": bool(same),
        "new_sigs": sigs.loc[test, ["attack", "benign", "mixed"]].sum().to_dict(),
        "new_sigs_per_window": sigs.loc[test, ["attack", "benign"]].T.to_dict(
            orient="list"
        ),
        "window_days": [round(day(h), 1) for h in test],
        "out": str(OUT / f"{stem}.pdf"),
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--gran", type=float, nargs="+", default=[0.1, 0.05, 0.02])
    p.add_argument("--model", default="rf", help="rf (monitor runs exist for rf only)")
    p.add_argument(
        "--with-feedback",
        action="store_true",
        help="add the feedback-only monitor line",
    )
    p.add_argument(
        "--no-h0",
        dest="show_h0",
        action="store_false",
        help="drop the source-holdout point",
    )
    p.add_argument(
        "--width",
        type=float,
        default=None,
        help=f"inches (default: column {COLUMN_W_IN} for <=25 windows, text {TEXTWIDTH_IN} otherwise)",
    )
    p.add_argument("--height", type=float, default=2.6)
    p.add_argument("--out-stem", default=None)
    a = p.parse_args()

    groups = load_group_signatures()
    for gran in a.gran:
        n_win_guess = int(1 / gran) + 1
        width = a.width or (COLUMN_W_IN if n_win_guess <= 25 else TEXTWIDTH_IN)
        s = plot(
            gran,
            a.model,
            groups,
            a.with_feedback,
            a.show_h0,
            width,
            a.height,
            a.out_stem if len(a.gran) == 1 else None,
        )
        print(
            f"\n=== gran={gran} model={a.model}: {s['n_test_windows']} test windows -> {s['out']}"
        )
        for k in (
            "mean_f1_test",
            "h0_f1",
            "last_f1",
            "updates",
            "monitor_equals_frozen_until_first_update",
            "new_sigs",
            "new_sigs_per_window",
            "window_days",
        ):
            print(f"  {k}: {s[k]}")


if __name__ == "__main__":
    main()

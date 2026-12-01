"""Analyst workload vs. recall and precision on CSCAS: our system vs. DeepCASE (RQ5).

Plots only from the saved frozen comparison (deepcase_frozen_comparison, step 5.4):
  * workload_curve.csv -- ours, recall/precision when the top-k scored alert
    groups are escalated, k = items/day * test days, per (variant, model, seed,
    subset);
  * per_seed.csv -- native and matched-workload operating points for ours and
    DeepCASE's single (native) point, per seed and subset.
Nothing is trained or scored here.

End-to-end metric (both systems, deepcase_comparison.decision_metrics): an
analyst item is any alert group that reaches an analyst. DeepCASE: auto-labelled
attack OR sent to its manual queue (low confidence, event not in training, or
nearest cluster too far); a missed attack is one DeepCASE auto-labels benign.
Ours decides every group automatically: escalated = score above the threshold.
Test period = horizons 1..10 at granularity 0.1 (53.7 days, the same groups for
both systems). Seen = the group's SignatureID occurs in the training window W0.

Layout: one column per signature subset (all / seen / unseen), recall on top,
precision below; x = analyst items per day (log). Ours = mean curve over 5
seeds with a min-max band, native fixed-threshold point (mean +- std) and the
point at DeepCASE's workload; DeepCASE = one cross per seed; flag-everything =
open square. Curves stop at flag-everything (k = all groups in the subset).

Usage:
  python plot_workload_recall.py                               # stratified_b0, RF, 3 subsets
  python plot_workload_recall.py --subsets seen unseen --width 3.5   # one-column variant
  python plot_workload_recall.py --faint-variants              # other B0 variants in grey
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "artifacts/experiments/deepcase_frozen_comparison/cscas/20261125_163544"
OUT = Path(__file__).resolve().parent / "img" / "paper"

VARIANTS = (
    "stratified_b0",
    "deepcase_items",
    "deepcase_cluster_samples",
    "stratified_clusters",
)
SUBSET_TITLE = {
    "all": "All signatures",
    "seen": r"Seen signatures (in $W_0$)",
    "unseen": "Unseen signatures",
}

# ---------------------------------------------------------------- style (Fig. 1)
RED, BLUE, GREY, INK, MUTED = "#e0484b", "#3a7fdc", "#a6a6a6", "#1a1a1a", "#555555"
LIGHT_BLUE = "#c4daf5"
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
        "axes.titlesize": FS,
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
        "legend.columnspacing": 1.2,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.01,
        "figure.constrained_layout.h_pad": 0.01,
        "pdf.fonttype": 42,
        "savefig.bbox": None,
    }
)


def _k_fmt(v, _):
    if v >= 1000:
        return rf"{v / 1000:g}\,k"
    return f"{v:g}"


# ---------------------------------------------------------------- data
def load(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve = pd.read_csv(run / "workload_curve.csv")
    ps = pd.read_csv(run / "per_seed.csv")
    # test-period length per (system, seed, subset); identical for every subset (53.7 d)
    ps["days"] = ps.n * (1 - ps.workload_reduction) / ps.analyst_items_per_day
    return curve, ps


def subset_stats(ps: pd.DataFrame, subset: str) -> dict:
    d = ps[(ps.system == "deepcase") & (ps.subset == subset)]
    n, n_att, days = d.n.iloc[0], d.n_attack.iloc[0], d.days.iloc[0]
    assert (ps[ps.subset == subset].n == n).all(), "systems scored different rows"
    assert np.allclose(
        ps[ps.subset == subset].days, days
    ), "different test-period lengths"
    return dict(
        n=n, n_attack=n_att, days=days, all_per_day=n / days, base_rate=n_att / n
    )


def our_curve(
    curve: pd.DataFrame, variant: str, model: str, subset: str, cap: float
) -> pd.DataFrame:
    c = curve[
        (curve.system == "ours")
        & (curve.variant == variant)
        & (curve.model == model)
        & (curve.subset == subset)
        & (curve.items_per_day > 0)
    ]
    if c.empty:
        raise SystemExit(f"no curve rows for {variant}/{model}/{subset}")
    # past cap the grid only repeats k = n (clipped); stop there
    c = c[c.items_per_day <= cap * 1.0001]
    g = c.groupby("items_per_day").agg(
        r=("recall", "mean"),
        r_lo=("recall", "min"),
        r_hi=("recall", "max"),
        p=("precision", "mean"),
        p_lo=("precision", "min"),
        p_hi=("precision", "max"),
        n_seeds=("seed", "nunique"),
    )
    return g


def point(
    ps: pd.DataFrame,
    system: str,
    subset: str,
    op: str,
    variant: str | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    m = (ps.system == system) & (ps.subset == subset) & (ps.operating_point == op)
    if variant is not None:
        m &= (ps.variant == variant) & (ps.model == model)
    d = ps[m]
    if d.empty:
        raise SystemExit(
            f"no {system}/{subset}/{op}/{variant}/{model} rows in per_seed.csv"
        )
    return d


# ---------------------------------------------------------------- figure
def plot(curve, ps, variant, model, subsets, faint, width, height, out_stem):
    fig, axes = plt.subplots(
        2,
        len(subsets),
        figsize=(width, height),
        squeeze=False,
        gridspec_kw=dict(height_ratios=[1.35, 1]),
    )
    report = {}
    for j, subset in enumerate(subsets):
        st = subset_stats(ps, subset)
        cap = st["all_per_day"]
        g = our_curve(curve, variant, model, subset, cap)
        nat = point(ps, "ours", subset, "native", variant, model)
        mw = point(ps, "ours", subset, "matched_workload", variant, model)
        dc = point(ps, "deepcase", subset, "native")
        report[subset] = dict(stats=st, native=nat, matched=mw, deepcase=dc, curve=g)

        lo = 10 if subset != "unseen" else 3
        hi = cap * 1.6
        for i, (key, lo_c, hi_c) in enumerate(
            [("r", "r_lo", "r_hi"), ("p", "p_lo", "p_hi")]
        ):
            ax = axes[i, j]
            ax.grid(axis="y")
            if faint:
                for v in VARIANTS:
                    if v == variant:
                        continue
                    gv = our_curve(curve, v, model, subset, cap)
                    ax.plot(gv.index, gv[key], color=GREY, lw=0.6, alpha=0.8, zorder=1)
            # flag-everything endpoint closes the curve (k = n, recall 1, precision = base rate)
            x = np.append(g.index.to_numpy(), cap)
            y = np.append(g[key].to_numpy(), 1.0 if key == "r" else st["base_rate"])
            ylo = np.append(g[lo_c].to_numpy(), y[-1])
            yhi = np.append(g[hi_c].to_numpy(), y[-1])
            ax.fill_between(x, ylo, yhi, color=LIGHT_BLUE, lw=0, zorder=1.5)
            ax.plot(x, y, color=BLUE, lw=1.2, zorder=2)

            col = "e2e_recall" if key == "r" else "e2e_precision"
            # flag everything
            ax.plot(
                [cap],
                [y[-1]],
                marker="s",
                ms=3.4,
                mfc="white",
                mec=MUTED,
                mew=0.8,
                ls="none",
                zorder=4,
            )
            # DeepCASE, one cross per seed
            ax.plot(
                dc.analyst_items_per_day,
                dc[col],
                marker="x",
                ms=3.6,
                mew=0.9,
                color=RED,
                ls="none",
                zorder=7,
            )  # on top of our matched-workload ring
            # ours at DeepCASE's workload (mean over seeds), on the curve
            ax.plot(
                [mw.analyst_items_per_day.mean()],
                [mw[col].mean()],
                marker="o",
                ms=5.2,
                mfc="white",
                mec=BLUE,
                mew=0.9,
                ls="none",
                zorder=5,
            )
            # ours, native threshold (mean +- std over seeds)
            ax.errorbar(
                nat.analyst_items_per_day.mean(),
                nat[col].mean(),
                xerr=nat.analyst_items_per_day.std(),
                yerr=nat[col].std(),
                fmt="o",
                ms=3.4,
                mfc=BLUE,
                mec="white",
                mew=0.5,
                ecolor=BLUE,
                elinewidth=0.6,
                capsize=0,
                zorder=6,
            )

            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
            ax.set_ylim(0, 1.04)
            ax.spines["left"].set_bounds(0, 1)
            ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            if j > 0:
                ax.tick_params(labelleft=False)
            if i == 0:
                ax.set_title(SUBSET_TITLE[subset], pad=3)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Analyst items per day (log)")
        axes[0, 0].set_ylabel("Recall")
        axes[1, 0].set_ylabel("Precision")

        # annotations: native point (F1, items/day) in the recall row
        ax = axes[0, j]
        nx, ny = nat.analyst_items_per_day.mean(), nat.e2e_recall.mean()
        off, va = ((-4, 0), "center") if subset != "unseen" else ((-5, 3), "bottom")
        ax.annotate(
            rf"F1 {nat.e2e_f1.mean():.2f}" + "\n" + rf"{nx:.0f}/day",
            xy=(nx, ny),
            xytext=off,
            textcoords="offset points",
            ha="right",
            va=va,
            fontsize=FS_SMALL,
            color=BLUE,
            linespacing=1.0,
        )
        dx = dc.analyst_items_per_day.mean()
        if subset != "unseen":
            ax.annotate(
                rf"F1 {dc.e2e_f1.mean():.2f}"
                + "\n"
                + rf"{dx:,.0f}/day".replace(",", r"{,}"),
                xy=(dx, 0.93),
                xytext=(0, -2),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=FS_SMALL,
                color=RED,
                linespacing=1.0,
            )
        else:
            # every unseen event goes to DeepCASE's manual queue: its point is flag-everything
            ax.text(
                0.98,
                0.30,
                r"DeepCASE = flag all"
                + "\n"
                + rf"F1 {dc.e2e_f1.mean():.2f}, {dx:.0f}/day",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=FS_SMALL,
                color=RED,
                linespacing=1.0,
            )

    handles = [
        (Line2D([], [], color=BLUE, lw=1.2), Patch(color=LIGHT_BLUE, lw=0)),
        Line2D(
            [], [], marker="o", ms=3.4, mfc=BLUE, mec="white", color=BLUE, ls="none"
        ),
        Line2D([], [], marker="o", ms=5.2, mfc="white", mec=BLUE, mew=0.9, ls="none"),
        Line2D([], [], marker="x", ms=3.6, mew=0.9, color=RED, ls="none"),
        Line2D([], [], marker="s", ms=3.4, mfc="white", mec=MUTED, mew=0.8, ls="none"),
    ]
    labels = [
        "Ours, varying threshold (seed range)",
        "Ours, native threshold",
        "Ours at DeepCASE's workload",
        "DeepCASE (5 seeds)",
        "Flag everything",
    ]
    if faint:
        handles.append(Line2D([], [], color=GREY, lw=0.6))
        labels.append(r"Ours, other $B_0$ variants")
    fig.legend(
        [tuple(h) if isinstance(h, tuple) else h for h in handles],
        labels,
        loc="outside upper center",
        ncol=3 if len(subsets) == 3 else 2,
        handler_map={tuple: mpl.legend_handler.HandlerTuple(ndivide=1, pad=0)},
    )

    OUT.mkdir(parents=True, exist_ok=True)
    stem = out_stem or f"workload_recall_{variant}_{model}" + (
        "" if len(subsets) == 3 else "_" + "_".join(subsets)
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"[out] {OUT / stem}.{{pdf,png}}")
    return report


def _ms(s: pd.Series, fmt: str = ".3f") -> str:
    return f"{s.mean():{fmt}} ± {s.std():{fmt}}"


def print_report(report: dict, variant: str, model: str) -> None:
    print(f"\nOurs = {variant} / {model}; mean ± std over 5 seeds")
    for subset, r in report.items():
        st, nat, mw, dc, g = (
            r["stats"],
            r["native"],
            r["matched"],
            r["deepcase"],
            r["curve"],
        )
        print(
            f"\n== {subset}: n={st['n']:,} groups, {st['n_attack']:,} attacks "
            f"(base rate {st['base_rate']:.4f}), {st['days']:.1f} days"
        )
        for name, d in [
            ("DeepCASE native", dc),
            ("ours native", nat),
            ("ours @ DeepCASE workload", mw),
        ]:
            print(
                f"  {name:26s} items/day {_ms(d.analyst_items_per_day, '.0f'):>12s}  "
                f"recall {_ms(d.e2e_recall)}  precision {_ms(d.e2e_precision)}  F1 {_ms(d.e2e_f1)}  "
                f"missed {d.missed_attacks.mean():.0f}"
            )
        print(
            f"  {'flag everything':26s} items/day {st['all_per_day']:>12.0f}  recall 1.000  "
            f"precision {st['base_rate']:.4f}"
        )
        for target in (0.9, 0.95, 0.98, 0.99):
            hit = g.index[g.r >= target]
            print(
                f"  ours reaches mean recall {target:.2f} at "
                + (
                    f"{hit[0]:.0f} items/day (grid point)"
                    if len(hit)
                    else "-- (not reached)"
                )
            )
        print(
            f"  workload ratio DeepCASE / ours native: "
            f"{dc.analyst_items_per_day.mean() / nat.analyst_items_per_day.mean():.1f}x"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--variant", default="stratified_b0", choices=VARIANTS)
    ap.add_argument("--model", default="rf", choices=("rf", "xgboost"))
    ap.add_argument(
        "--subsets",
        nargs="+",
        default=["all", "seen", "unseen"],
        choices=list(SUBSET_TITLE),
    )
    ap.add_argument(
        "--faint-variants", action="store_true", help="other B0 variants as grey curves"
    )
    ap.add_argument("--width", type=float, default=TEXTWIDTH_IN)
    ap.add_argument("--height", type=float, default=2.9)
    ap.add_argument("--out", default=None, help="output file stem (no extension)")
    a = ap.parse_args()
    curve, ps = load(a.run)
    report = plot(
        curve,
        ps,
        a.variant,
        a.model,
        a.subsets,
        a.faint_variants,
        a.width,
        a.height,
        a.out,
    )
    print_report(report, a.variant, a.model)


if __name__ == "__main__":
    main()

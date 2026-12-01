"""RQ1 figure: the grouping trade-off on AIT-ADS fox (alert reduction vs. the miner's evidence).

(a, b) Thesis grouping sweep (grouping_comparison_results.csv, fox): one line per method over its
    settings; x = alert reduction (1 - groups/alerts), y = pure attack (a) / pure benign (b) groups (log).
    Stars: the setting each method runs at downstream (the cached groupings of the fresh Table 5.9
    run, artifacts/experiments/ait_ads_table59/20261128_225839). The sweep does not record which
    setting that is, so it is matched by total group count (train + test groups); the match is
    printed (exact up to a few groups except AlertBERT, ~0.15% off).
(c) Per grouping at that setting (70/30 split, no hour_of_day): base-feature group PR-AUC of the
    `none` arm (RF, class-weighted, mean over 5 seeds -- the mining comparison's setting, which
    gives 0.10 / 0.70 for cscas_grouping / fixed_window there), shown as the normalised gain over a
    random ranking, (PR-AUC - chance) / (1 - chance), where chance = test attack-group share.
    Right columns: that attack share, and the share of test alerts in mixed-label groups.

Plots saved results only. Style: Fig. 1 (redraw_figures.py / plot_decay_timeline.py).
    python src/thesis/notebooks/grouping/plot_grouping_tradeoff.py
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

REPO = Path(__file__).resolve().parents[4]
SWEEP = REPO / "src/thesis/notebooks/grouping/grouping_comparison_results.csv"
T59 = REPO / "artifacts/experiments/ait_ads_table59/20261128_225839"
OUT = REPO / "src/thesis/notebooks/experiments/img/paper"
SCEN = "fox"

# ---------------------------------------------------------------- style (Fig. 1)
RED, BLUE, GREY, INK, MUTED = "#e0484b", "#3a7fdc", "#a6a6a6", "#1a1a1a", "#555555"
LIGHT_BLUE = "#9dc0ee"
TEXTWIDTH_IN = 7.16  # IEEE two-column, figure*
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

METHODS = {  # key: (label, line style in (a))
    "cscas_grouping": ("CSCAS-style", dict(color=BLUE, lw=1.3, marker="D", ms=4)),
    "fixed_window": ("Fixed window", dict(color=INK, lw=0.9, marker="o", ms=2)),
    "time_delta": ("Time delta", dict(color=GREY, lw=0.9, marker="o", ms=2)),
    "alertbert": ("AlertBERT", dict(color=LIGHT_BLUE, lw=0.9, marker="o", ms=2)),
    "deepcase": ("DeepCASE", dict(color=RED, lw=0.9, marker="o", ms=2)),
}


def load():
    sw = pd.read_csv(SWEEP)
    sw = sw[(sw.scenario == SCEN) & sw.method.isin(METHODS)].copy()
    sw["n_pure_attack"] = (sw.pure_attack_frac * sw.n_groups).round()
    sw["n_pure_benign"] = (sw.pure_benign_frac * sw.n_groups).round()

    split = pd.concat(pd.read_csv(T59 / f"split_{m}.csv") for m in METHODS)
    split = split[split.scenario == SCEN].set_index("grouping")
    cells = pd.concat(pd.read_csv(T59 / f"cells_{m}.csv") for m in METHODS)
    none = cells[(cells.scenario == SCEN) & (cells.arm == "none")]
    pts = split.assign(
        n_groups=split.n_train_groups + split.n_test_groups,
        chance=split.n_test_attack_groups_any / split.n_test_groups,
        pr_auc_all=none.groupby("grouping").group_pr_auc.mean(),
        pr_auc=none[(none.model == "rf") & (none.condition == "class_weighted")]
        .groupby("grouping")
        .group_pr_auc.mean(),
    )
    # operating point in the sweep: the setting with the closest total group count
    match = {}
    for g, r in pts.iterrows():
        d = sw[sw.method == g]
        match[g] = d.loc[(d.n_groups - r.n_groups).abs().idxmin()]
    ops = pd.DataFrame(match).T
    pts = pts.assign(
        sweep_param=ops.param,
        sweep_n_groups=ops.n_groups.astype(int),
        sweep_reduction=ops.reduction.astype(float),
    )
    return sw, pts, ops


def reduction_axis(ax, lo: float, hi: float, ticks) -> None:
    """x is 1 - reduction on an inverted log scale; ticks are labelled with the reduction itself."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([1 - t for t in ticks]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{1 - v:.4g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot(sw: pd.DataFrame, pts: pd.DataFrame, ops: pd.DataFrame):
    fig, (a, ab, c) = plt.subplots(
        1, 3, figsize=(TEXTWIDTH_IN, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 0.9])
    )

    # (a, b) sweep: pure attack groups, pure benign groups; star = operating point
    for ax, col, ylab, title, xlim, ticks, ylim in (
        (
            a,
            "n_pure_attack",
            "Pure attack groups",
            r"(a) Attack evidence",
            (0.03, 5e-4),
            [0.98, 0.99, 0.995, 0.999],
            (0.8, 5000),
        ),
        (
            ab,
            "n_pure_benign",
            "Pure benign groups",
            r"(b) Benign evidence",
            (0.03, 1.5e-5),
            [0.97, 0.99, 0.999, 0.9999],
            (0.8, 2e4),
        ),
    ):
        for m, (lab, kw) in METHODS.items():
            d = sw[sw.method == m].sort_values("reduction")
            d = d[d[col] > 0]
            ax.plot(
                1 - d.reduction,
                d[col],
                label=lab,
                mec="white" if m == "cscas_grouping" else kw["color"],
                mew=0.5,
                zorder=3 if m == "cscas_grouping" else 2,
                **kw,
            )
            o = ops.loc[m]
            ax.plot(
                1 - o.reduction,
                o[col],
                ls="",
                marker="*",
                ms=8,
                mfc=kw["color"],
                mec=INK,
                mew=0.5,
                zorder=5,
            )
        ax.set_yscale("log")
        reduction_axis(ax, *xlim, ticks)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", which="major")
        ax.set_xlabel("Alert reduction, log scale")
        ax.set_ylabel(ylab)
        ax.set_title(title + ", sweep (fox)", fontsize=FS, loc="left")
    handles, _ = a.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="*",
            ms=8,
            mfc="white",
            mec=INK,
            mew=0.5,
            label="setting used in (c)",
        )
    )
    a.legend(handles=handles, loc="lower left", ncols=1)
    dc = sw[sw.method == "deepcase"]
    ab.annotate(
        r"DeepCASE: few benign groups;"
        "\n"
        r"$\approx$80\% of alerts in"
        "\n"
        r"0.5--0.7\% mixed groups",
        xy=(1 - dc.reduction.max(), dc.n_pure_benign.min()),
        xytext=(2.6e-2, 4),
        fontsize=FS_SMALL,
        color=RED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=0.5),
    )

    # (c) what the base features already capture at that setting: PR-AUC gain over random,
    # normalised so that 0 = random ranking and 1 = perfect for every grouping
    gain = (pts.pr_auc - pts.chance) / (1 - pts.chance)
    order = gain.sort_values().index
    cols = (
        (1.04, "attack\nshare", "chance"),
        (1.24, "mixed\nalerts", "share_test_alerts_in_mixed"),
    )
    for i, g in enumerate(order):
        r = pts.loc[g]
        kw = METHODS[g][1]
        c.plot(
            [0, gain[g]],
            [i, i],
            color=kw["color"],
            lw=1.6,
            solid_capstyle="butt",
            zorder=2,
        )
        c.plot(
            gain[g],
            i,
            ls="",
            marker="o",
            ms=5,
            mfc=kw["color"],
            mec=INK,
            mew=0.5,
            zorder=4,
        )
        c.text(
            gain[g] + 0.04,
            i,
            f"{gain[g]:.2f}",
            ha="left",
            va="center",
            fontsize=FS_SMALL,
            color=INK,
        )
        for x, _, col in cols:
            v = r[col]
            c.text(
                x,
                i,
                f"{v:.0%}".replace("%", r"\%"),
                transform=c.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=FS_SMALL,
                color=RED if v > 0.5 else INK,
            )
    for x, head, _ in cols:
        c.text(
            x,
            len(order) - 0.55,
            head,
            transform=c.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=FS_SMALL,
            color=MUTED,
            linespacing=1.0,
        )
    c.set_yticks(range(len(order)), [METHODS[g][0] for g in order])
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.axvline(0, color=MUTED, lw=0.6, zorder=1)
    c.set_ylim(-0.6, len(order) + 0.15)
    c.set_xlim(0, 1)
    c.grid(True, axis="x")
    c.set_xlabel(r"PR-AUC gain over random (0 = random, 1 = perfect)")
    c.set_title("(c) What the base features capture", fontsize=FS, loc="left")
    return fig


def main() -> None:
    sw, pts, ops = load()
    with pd.option_context("display.width", 220, "display.precision", 3):
        print(
            pts[
                [
                    "n_groups",
                    "sweep_param",
                    "sweep_n_groups",
                    "sweep_reduction",
                    "n_train_attack_groups",
                    "share_test_alerts_in_mixed",
                    "chance",
                    "pr_auc",
                    "pr_auc_all",
                ]
            ]
        )
    fig = plot(sw, pts, ops)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "grouping_tradeoff_fox"
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    print("saved", OUT / f"{stem}.pdf")


if __name__ == "__main__":
    main()

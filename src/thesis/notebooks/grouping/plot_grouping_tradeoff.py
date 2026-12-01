"""RQ1 figure: the grouping trade-off on AIT-ADS fox (alert reduction vs. the miner's evidence).

(a) Thesis grouping sweep (grouping_comparison_results.csv, fox): one line per method over its
    settings; x = alert reduction (1 - groups/alerts), y = pure attack groups (log).
(b) The cached operating point of each method, as used in the fresh Table 5.9 run
    (artifacts/experiments/ait_ads_table59/20261128_225839, 70/30 split, no hour_of_day):
    x = alert reduction on the test part, y = training attack groups (the miner's input),
    marker area = share of test alerts in mixed-label groups, fill = base-feature group PR-AUC
    of the `none` arm (RF, class-weighted, mean over 5 seeds -- the setting of the mining
    comparison, which gives 0.10 / 0.70 for cscas_grouping / fixed_window there); the label
    gives that PR-AUC next to chance (test attack-group share).

Plots saved results only. Style: Fig. 1 (redraw_figures.py / plot_decay_timeline.py).
    python src/thesis/notebooks/grouping/plot_grouping_tradeoff.py
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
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
CMAP = LinearSegmentedColormap.from_list("prauc", ["#ffffff", BLUE, "#0b2e66"])
NORM = Normalize(0, 1)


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
        reduction=1 - split.n_test_groups / split.n_test_alerts,
        chance=split.n_test_attack_groups_any / split.n_test_groups,
        pr_auc_all=none.groupby("grouping").group_pr_auc.mean(),
        pr_auc=none[(none.model == "rf") & (none.condition == "class_weighted")]
        .groupby("grouping")
        .group_pr_auc.mean(),
    )
    return sw, pts


def reduction_axis(ax, lo: float, hi: float, ticks) -> None:
    """x is 1 - reduction on an inverted log scale; ticks are labelled with the reduction itself."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([1 - t for t in ticks]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{1 - v:.4g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot(sw: pd.DataFrame, pts: pd.DataFrame):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH_IN, 2.15), gridspec_kw=dict(width_ratios=[1, 1.15])
    )

    # (a) sweep
    for m, (lab, kw) in METHODS.items():
        d = sw[sw.method == m].sort_values("reduction")
        d = d[d.n_pure_attack > 0]
        a.plot(
            1 - d.reduction,
            d.n_pure_attack,
            label=lab,
            mec="white" if m == "cscas_grouping" else kw["color"],
            mew=0.5,
            zorder=3 if m == "cscas_grouping" else 2,
            **kw,
        )
    a.set_yscale("log")
    reduction_axis(a, 0.03, 4e-4, [0.98, 0.99, 0.995, 0.999])
    a.set_ylim(0.8, 5000)
    a.grid(True, axis="y", which="major")
    a.set_xlabel("Alert reduction (1 $-$ groups / alerts), log scale")
    a.set_ylabel("Pure attack groups")
    a.legend(loc="lower left", ncols=1)
    a.set_title(r"(a) Sweep over each method's settings (fox)", fontsize=FS, loc="left")
    dc = sw[sw.method == "deepcase"]
    a.annotate(
        r"DeepCASE: 0.5--0.7\% of groups mixed,"
        "\n"
        r"but $\approx$80\% of the alerts",
        xy=(1 - dc.reduction.max(), dc.n_pure_attack.min()),
        xytext=(5e-3, 700),
        fontsize=FS_SMALL,
        color=RED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=0.5),
    )

    # (b) operating points
    smin, sk = 16, 260
    for g, r in pts.iterrows():
        lab, kw = METHODS[g]
        b.scatter(
            1 - r.reduction,
            r.n_train_attack_groups,
            s=smin + sk * r.share_test_alerts_in_mixed,
            c=[CMAP(NORM(r.pr_auc))],
            edgecolors=kw["color"] if g != "fixed_window" else INK,
            linewidths=1.2 if g == "cscas_grouping" else 0.8,
            zorder=3,
        )
    offs = {
        "cscas_grouping": (-7, 0, "right"),
        "fixed_window": (-7, 0, "right"),
        "time_delta": (0, 12, "center"),
        "alertbert": (-7, 0, "right"),
        "deepcase": (22, -30, "center"),
    }
    for g, r in pts.iterrows():
        dx, dy, ha = offs[g]
        mixed = (
            f"\n{r.share_test_alerts_in_mixed:.0%} of test alerts mixed".replace(
                "%", r"\%"
            )
            if r.share_test_alerts_in_mixed > 0.01
            else ""
        )
        b.annotate(
            rf"\textbf{{{METHODS[g][0]}}}{mixed}"
            "\n"
            rf"PR-AUC {r.pr_auc:.2f} (chance {r.chance:.2f})",
            (1 - r.reduction, r.n_train_attack_groups),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=FS_SMALL,
            color=INK,
            linespacing=1.1,
        )
    b.set_yscale("log")
    b.set_ylim(22, 4000)
    reduction_axis(b, 0.5, 2.5e-3, [0.8, 0.9, 0.95, 0.98, 0.99, 0.995])
    b.grid(True, axis="y", which="major")
    b.set_xlabel("Alert reduction on the test part, log scale")
    b.set_ylabel("Training attack groups")
    b.set_title(
        "(b) Operating points used downstream (fox, 70/30 split)",
        fontsize=FS,
        loc="left",
    )
    sm = mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, ax=b, pad=0.01, fraction=0.04, aspect=25)
    cb.set_label("RF PR-AUC, base features, no hour", fontsize=FS_SMALL)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=FS_SMALL, length=2)
    size_handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="white",
            mec=MUTED,
            mew=0.6,
            ms=(smin + sk * v) ** 0.5,
            label=rf"{v:.0%}".replace("%", r"\%"),
        )
        for v in (0, 0.5, 0.9)
    ]
    b.legend(
        handles=size_handles,
        title=r"alerts in mixed groups",
        title_fontsize=FS_SMALL,
        loc="lower left",
        ncols=3,
        borderpad=0.3,
        handletextpad=0.9,
        columnspacing=1.4,
        handleheight=2.2,
        alignment="left",
    )
    return fig


def main() -> None:
    sw, pts = load()
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(
            pts[
                [
                    "reduction",
                    "n_train_attack_groups",
                    "n_test_groups",
                    "n_test_mixed_groups",
                    "share_test_alerts_in_mixed",
                    "chance",
                    "pr_auc",
                    "pr_auc_all",
                ]
            ]
        )
    fig = plot(sw, pts)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "grouping_tradeoff_fox"
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    print("saved", OUT / f"{stem}.pdf")


if __name__ == "__main__":
    main()

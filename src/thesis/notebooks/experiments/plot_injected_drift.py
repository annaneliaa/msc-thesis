"""RQ4 figure: does the monitor catch rules that break? (synthetic drift, CSCAS).

Plots saved results only -- run synthetic_drift/cscas/20261125_115631 (after
the oracle-field leak fix 3636e2e). Nothing is trained or mined here.

Layout: one column per injection kind (strongest fraction of the two in the
run), the injected run (red) on top of the clean run (grey); the injected
period (h >= inject_from_h) is shaded. Filled dots = windows where that
signal fired. Rows:
  1. pattern validity, 5% audit: attack-class coverage (share of attacks on
     which some attack-direction rule fires). Fires on a drop >= 0.05 that is
     significant at 99% (one-sided); the dashed line is the 0.05 part.
     (Rule-precision drops never fire in this run, so they are not drawn.)
  2. feedback precision on escalated groups vs its logged threshold (dotted).
  3. input drift: max feature PSI relative to its calibrated threshold (=1).
Right panel: detection rate of pattern validity vs audit rate on
attack_mimics_benign (both fractions), and its false-alarm rate.

Column titles carry the injection's F1 change vs the clean run on the same
windows, so "did it matter" can be read next to "did it fire".

Usage:  python plot_injected_drift.py [--model rf|xgboost]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "artifacts/experiments/synthetic_drift/cscas/20261125_115631"
OUT = Path(__file__).resolve().parent / "img" / "paper"
MODE = "audit"  # 5% audit, the operating point
PRECISION_DROP = 0.05  # pattern_validity.PRECISION_DROP
AUDITS = [("audit1", 1), ("audit2", 2), ("audit", 5), ("audit10", 10)]

KINDS = [  # kind -> short column title
    ("attack_mimics_benign", "Attack mimics\nbenign"),
    ("benign_mimics_attack", "Benign mimics\nattack"),
    ("benign_mix_shift", "Benign mix\nshift"),
    ("new_values", "New\nvalues"),
    ("volume_shift", "Volume\nshift"),
    ("unseen_field_shift", "Unseen-field\nshift"),
]

# ---------------------------------------------------------------- style (Fig. 1)
RED, BLUE, GREY, INK, MUTED = "#e0484b", "#3a7fdc", "#a6a6a6", "#1a1a1a", "#555555"
SHADE = "#ececec"
TEXTWIDTH_IN = 7.16
FS, FS_SMALL = 7.5, 6.5
mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
        "font.size": FS,
        "axes.labelsize": FS,
        "axes.titlesize": FS_SMALL,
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
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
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

ROWS = [  # (value column, threshold, fired column, ylabel, ylim)
    (
        f"pv_{MODE}_cov_attack",
        "cov",
        f"pv_{MODE}_elevated",
        "Attack coverage\n(5\\% audit)",
        (0.45, 1.04),
    ),
    (
        "fb_precision",
        "fb_precision_thr",
        "fb_precision_elevated",
        "Feedback\nprecision",
        (0.0, 1.04),
    ),
    ("fpsi_max_ratio", 1.0, "fpsi_elevated", "Feature PSI\n/ threshold", (0.4, 200.0)),
]


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def plot(model: str) -> dict:
    d = pd.read_csv(RUN / "per_horizon_results.csv")
    d = d[(d.model == model) & (d.horizon_window_index > 0)]
    s = pd.read_csv(RUN / "detection_summary.csv")
    s = s[s.model == model].set_index("injection")
    clean = (
        d[d.injection == "none"]
        .sort_values("horizon_window_index")
        .set_index("horizon_window_index")
    )
    h0 = int(d.inject_from_h.iloc[0])
    hmax = int(d.horizon_window_index.max())

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 3.3))
    gs = fig.add_gridspec(
        len(ROWS), len(KINDS) + 1, width_ratios=[1] * len(KINDS) + [1.25]
    )
    axes = [
        [fig.add_subplot(gs[r, c]) for c in range(len(KINDS))] for r in range(len(ROWS))
    ]
    for r in range(len(ROWS)):
        for c in range(len(KINDS)):
            if r:
                axes[r][c].sharex(axes[0][c])
            if c:
                axes[r][c].sharey(axes[r][0])
                axes[r][c].tick_params(labelleft=False)
            if r < len(ROWS) - 1:
                axes[r][c].tick_params(labelbottom=False)

    report = {}
    for c, (kind, title) in enumerate(KINDS):
        sub = d[d.kind == kind]
        frac = sub.fraction.max()
        inj = (
            sub[sub.fraction == frac]
            .sort_values("horizon_window_index")
            .set_index("horizon_window_index")
        )
        name = inj.injection.iloc[0]
        row = s.loc[name]
        df1 = row.d_f1_vs_clean
        axes[0][c].set_title(
            f"{title} @{frac:g}\n$\\Delta$F1 ${df1:+.2f}$".replace("-", "-"), pad=3
        )
        report[name] = {
            "d_f1": round(df1, 3),
            "pv5_detect": row[f"pattern_validity_{MODE}_detect"],
            "fb_detect": row.feedback_precision_detect,
            "psi_detect": row.feature_psi_detect,
        }
        post = inj.loc[h0 - 1 :]  # injected line starts from the last clean window
        for r, (col, thr, fired, ylabel, ylim) in enumerate(ROWS):
            ax = axes[r][c]
            ax.axvspan(h0 - 0.5, hmax + 0.5, color=SHADE, lw=0, zorder=0)
            ax.grid(axis="y")
            for run, colr, lw, z in ((clean, GREY, 0.9, 2), (post, RED, 1.0, 3)):
                ax.plot(run.index, run[col], color=colr, lw=lw, zorder=z)
                f = run[fired].fillna(False).astype(bool)
                if run is post:
                    f &= run.index >= h0
                ax.plot(
                    run.index[f],
                    run.loc[f, col],
                    ls="none",
                    marker="o",
                    ms=2.4,
                    mfc=colr,
                    mec="white",
                    mew=0.3,
                    zorder=z + 1,
                )
            if thr == "cov":
                ref = float(clean[f"pv_{MODE}_cov_attack_ref"].iloc[0])
                ax.axhline(
                    ref - PRECISION_DROP, color=INK, lw=0.6, ls=(0, (3, 1.5)), zorder=1
                )
            elif isinstance(thr, str):
                ax.plot(
                    clean.index,
                    clean[thr],
                    color=GREY,
                    lw=0.6,
                    ls=(0, (1, 1)),
                    zorder=1,
                )
                ax.plot(
                    post.index, post[thr], color=RED, lw=0.6, ls=(0, (1, 1)), zorder=1
                )
            else:
                ax.axhline(thr, color=INK, lw=0.6, ls=(0, (3, 1.5)), zorder=1)
            if col == "fpsi_max_ratio":
                ax.set_yscale("log")
                ax.set_yticks([1, 10, 100], ["1", "10", "100"])
                ax.minorticks_off()
            ax.set_ylim(*ylim)
            if c == 0:
                ax.set_ylabel(ylabel, linespacing=1.0)
        axes[-1][c].set_xticks([1, h0, hmax])
        axes[-1][c].set_xlim(0.5, hmax + 0.5)
    fig.supxlabel(
        "Test window (injection from window %d, shaded)" % h0, fontsize=FS_SMALL, y=0.0
    )

    # ------------------------------------------------ right panel: audit rate
    axa = fig.add_subplot(gs[:, -1])
    axa.grid(axis="y")
    x = [p for _, p in AUDITS]
    for frac, ls, mk in ((0.25, (0, (3, 1.5)), "o"), (0.5, "-", "D")):
        y = [
            s.loc[f"attack_mimics_benign@{frac:g}", f"pattern_validity_{m}_detect"]
            for m, _ in AUDITS
        ]
        axa.plot(
            x,
            y,
            color=RED,
            ls=ls,
            marker=mk,
            ms=3,
            mfc="white" if mk == "o" else RED,
            mec=RED,
            mew=0.8,
            lw=1.0,
            label=f"detect, @{frac:g}",
        )
        report[f"pv_detect_vs_audit@{frac:g}"] = dict(zip(x, y))
    fa = [s.loc["none", f"pattern_validity_{m}_false_alarm"] for m, _ in AUDITS]
    axa.plot(x, fa, color=GREY, marker="s", ms=2.6, lw=1.0, label="false alarm")
    report["pv_false_alarm_vs_audit"] = dict(zip(x, fa))
    axa.axvline(5, color=INK, lw=0.5, ls=(0, (1, 1)))
    axa.text(
        4.75,
        0.62,
        "operating point",
        fontsize=FS_SMALL,
        color=MUTED,
        va="center",
        ha="right",
        rotation=90,
    )
    axa.set_xscale("log")
    axa.set_xticks(x, [f"{p}\\%" for p in x])
    axa.minorticks_off()
    axa.set_ylim(-0.04, 1.04)
    axa.set_xlabel("Audit rate")
    axa.set_ylabel("Pattern-validity firing rate", labelpad=1)
    axa.set_title("Audit budget\n(attack mimics benign)", pad=3)
    axa.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06))

    # one legend for the grid, top left above the title row
    handles = [
        Line2D([], [], color=RED, lw=1.0, label="injected"),
        Line2D([], [], color=GREY, lw=0.9, label="clean"),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=2.8,
            mfc=INK,
            mec="white",
            label="signal fired",
        ),
        Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 1.5)), label="trigger threshold"),
        Line2D([], [], color=MUTED, lw=0.6, ls=(0, (1, 1)), label="feedback threshold"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5)

    clean_row = s.loc["none"]
    report["false_alarm_clean_run"] = {
        "pv5": clean_row[f"pattern_validity_{MODE}_false_alarm"],
        "fb": clean_row.feedback_precision_false_alarm,
        "psi": clean_row.feature_psi_false_alarm,
    }
    pre = s.drop(index="none")
    report["false_alarm_pre_injection_windows"] = {
        "pv5": pre[f"pattern_validity_{MODE}_false_alarm"].iloc[0],
        "fb": pre.feedback_precision_false_alarm.iloc[0],
        "psi": pre.feature_psi_false_alarm.iloc[0],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"injected_drift_{model}"
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    report["out"] = str(OUT / f"{stem}.pdf")
    return report


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model", default="rf", help="rf (as the decay timeline) or xgboost"
    )
    a = p.parse_args()
    for k, v in plot(a.model).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

"""Rule-validity heatmap (main evaluation figure): per mined rule, per window,
does the rule still hold?

Input: <run-dir>/pattern_stats.csv from a monitor-attached run (one row per
window x mined pattern x label mode, pattern_validity.pattern_records) and,
for the update lines, <run-dir>/events.csv. Plots only saved results.

Encoding
  * rows    = mined patterns (single predicates and compound rules), attack-
              direction block above benign-direction block. One row per
              pattern_id across schema versions: ids are content-based
              (cat:<field>=<value>; rule:<hash of its conditions>), so a
              pattern a re-mine finds again stays on its row. Patterns that
              are never checked (invalid on their reference, so the monitor
              never tests them) are dropped unless --all-rules.
  * columns = horizon windows h. Reference windows (h0 = held-out part of
              W_src, and the warm-up window after every redeploy) are grey:
              the window is the reference, there is nothing to compare.
  * colour  = precision drop prec_ref - prec, clipped at 0. Not raw precision:
              benign patterns sit at ~0.99 and small attack patterns at
              0.7-0.9, so a precision colour shows differences *between*
              rules; the drop puts every rule at 0 on its own reference and
              is the quantity the monitor tests.
  * frame   = prec_drop: significant (99%, one-sided) drop of >= PRECISION_DROP;
              this is what triggers a re-mine.
  * dot     = invalid: contrast keep rule broken at 99% (explanation only).
  * hatched = pattern in the active version but not checked in that window
              (invalid on the reference, too few labels of a class, or no
              firings). Blank = pattern not in the active schema version.
  * vertical lines between h and h+1 = executed update decided at h:
              solid + diamond = REMINE_AND_RETRAIN, dotted + circle =
              RETRAIN_ONLY (both reset the reference).
  * right strip = presence per schema version V_k: filled = in V_k and in
              V_{k-1} (found again by the re-mine), open = newly mined in V_k.

Optional second panel (--broken-run-dir): the same heatmap for a run with
deliberately broken rules (e.g. a synthetic-drift injection; filter with
--broken-injection when the CSV has an `injection` column).

Usage:
  python plot_rule_validity.py --run-dir artifacts/experiments/monitor_attached/cscas/<ts>
  python plot_rule_validity.py --run-dir <run> --gran 0.05 --model rf \
      --feature-set symbolic --label-mode audit [--all-rules] [--out-stem NAME]
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "img" / "paper"
PRECISION_DROP = 0.05  # pattern_validity.PRECISION_DROP (= CALIBRATION_DRIFT_THRESHOLD)

# ---------------------------------------------------------------- style (Fig. 1)
RED, BLUE, GREY, INK, MUTED = "#e0484b", "#3a7fdc", "#a6a6a6", "#1a1a1a", "#555555"
SHADE = "#e4e4e4"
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
        "ytick.major.size": 0,
        "xtick.major.width": 0.6,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.15,
        "legend.columnspacing": 0.9,
        "hatch.linewidth": 0.4,
        "hatch.color": "#bdbdbd",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.01,
        "figure.constrained_layout.h_pad": 0.01,
        "pdf.fonttype": 42,
        "savefig.bbox": None,
    }
)
# Sequential, one hue that is neither the attack red nor the benign blue.
DROP_CMAP = LinearSegmentedColormap.from_list(
    "drop", ["#faf7f2", "#f5c98f", "#e08a2c", "#8a4300"]
)
VMAX = 0.3


# ---------------------------------------------------------------- data
@dataclass
class Panel:
    ps: pd.DataFrame  # one label mode / config, all windows
    windows: np.ndarray
    version: pd.Series  # h -> schema_version_active
    is_ref: pd.Series  # h -> signals_reference_window
    events: pd.DataFrame  # executed updates
    rows: pd.DataFrame  # pattern_id, direction, kind, label, versions (ordered)
    n_dropped: int  # never-checked patterns left out


def _sel(df: pd.DataFrame, fs: str, model: str, gran: float) -> pd.DataFrame:
    m = (df.feature_set == fs) & (df.model == model) & np.isclose(df.granularity, gran)
    return df[m]


def load_panel(
    run_dir: Path,
    fs: str,
    model: str,
    gran: float,
    label_mode: str,
    all_rules: bool,
    injection: str | None = None,
) -> Panel:
    path = run_dir / "pattern_stats.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found (runs before commit 780d942 don't write it)"
        )
    ps = _sel(pd.read_csv(path), fs, model, gran)
    if injection is not None:
        ps = ps[ps.injection == injection]
    elif "injection" in ps:
        raise SystemExit(
            f"{path} has an injection column; pick one with --broken-injection: "
            f"{sorted(ps.injection.unique())}"
        )
    if ps.empty:
        raise SystemExit(f"{path}: no rows for {fs}/{model}/gran={gran}")
    ps = ps[ps.label_mode == label_mode]
    if ps.empty:
        raise SystemExit(f"{path}: no rows in label mode {label_mode!r}")
    for c in ("checked", "invalid", "prec_drop", "signals_reference_window"):
        ps[c] = ps[c].astype(str).str.lower().eq("true")

    per_h = ps.groupby("horizon_window_index").agg(
        v=("schema_version_active", "first"), ref=("signals_reference_window", "first")
    )
    # every window up to the last one, so an empty window shows as a blank column
    windows = np.arange(int(per_h.index.min()), int(per_h.index.max()) + 1)
    per_h = per_h.reindex(windows).ffill()

    ev_path = run_dir / "events.csv"
    events = pd.DataFrame(columns=["horizon_window_index", "action"])
    if ev_path.exists() and ev_path.stat().st_size > 1:
        ev = _sel(pd.read_csv(ev_path), fs, model, gran)
        if injection is not None and "injection" in ev:
            ev = ev[ev.injection == injection]
        if not ev.empty:
            events = ev[ev.executed.astype(str).str.lower().eq("true")]
    # The first re-mine must line up with a version change in pattern_stats.
    for h in events.loc[events.action == "REMINE_AND_RETRAIN", "horizon_window_index"]:
        if h + 1 in per_h.index:
            assert (
                per_h.v[h + 1] == per_h.v[h] + 1
            ), f"re-mine at h={h} but no version bump"

    meta = (
        ps.groupby("pattern_id")
        .agg(
            direction=("direction", "first"),
            kind=("pattern_kind", "first"),
            desc=("pattern_description", "first"),
            first_v=("schema_version_active", "min"),
            versions=("schema_version_active", lambda s: tuple(sorted(set(s)))),
            ever_checked=("checked", "any"),
        )
        .reset_index()
    )
    n_dropped = 0
    if not all_rules:
        n_dropped = int((~meta.ever_checked).sum())
        meta = meta[meta.ever_checked]
    meta["label"] = [
        tex_label(d) + (r"$^\dagger$" if k == "rule" else "")
        for d, k in zip(meta.desc, meta.kind)
    ]
    meta["dir_rank"] = meta.direction.map({"attack": 0, "benign": 1})
    meta["kind_rank"] = meta.kind.map({"predicate": 0, "rule": 1}).fillna(2)
    meta = meta.sort_values(["dir_rank", "first_v", "kind_rank", "desc"]).reset_index(
        drop=True
    )
    return Panel(ps, windows, per_h.v, per_h.ref, events, meta, n_dropped)


_OPS = [
    (" != ", r" $\neq$ "),
    (" <= ", r" $\leq$ "),
    (" >= ", r" $\geq$ "),
    (" == ", "="),
    (" > ", r" $>$ "),
    (" < ", r" $<$ "),
]


_SHORT = {
    "category": "cat",
    "ruleset": "rules",
    "multi_target": "multi\\_tgt",
    "proto_mismatch": "proto\\_mism",
    "applicable_layer": "layer",
    "attr_populated": "has",
}


def tex_label(desc: str) -> str:
    """'cat:category=DNS' -> 'cat=DNS'; rule conditions joined with a
    wedge; long field names shortened; numbers to 3 decimals; LaTeX
    specials escaped. 'f == True' -> 'f', 'f != True' -> 'f=F'."""
    s = re.sub(r"^(cat|bin|num):", "", str(desc))
    s = re.sub(r"\s*(!=\s*True|==?\s*False)\b", "=F", s)
    s = re.sub(r"\s*(==?\s*True|!=\s*False)\b", "", s)
    s = re.sub(r"(\d+\.\d{3})\d+", r"\1", s)
    s = (
        s.replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )
    for a, b in _OPS:
        s = s.replace(a, b)
    for k, v in _SHORT.items():
        s = s.replace(k.replace("_", r"\_"), v)
    return s.replace(" AND ", r" $\wedge$ ")


# ---------------------------------------------------------------- drawing
def draw_panel(ax: plt.Axes, axs: plt.Axes | None, p: Panel, title: str | None) -> dict:
    rows = p.rows
    # y position per row, with a gap between the attack and the benign block
    n_att = int((rows.direction == "attack").sum())
    gap = 0.6 if 0 < n_att < len(rows) else 0.0
    y = np.arange(len(rows)) + np.where(np.arange(len(rows)) >= n_att, gap, 0.0)
    ypos = dict(zip(rows.pattern_id, y))
    norm = Normalize(0, VMAX)
    x_of = {h: i for i, h in enumerate(p.windows)}
    cells = p.ps[p.ps.pattern_id.isin(ypos)]

    counts = dict(checked=0, holding=0, prec_drop=0, invalid=0)
    for r in cells.itertuples():
        x, yy = x_of[r.horizon_window_index], ypos[r.pattern_id]
        rect = dict(xy=(x - 0.5, yy - 0.5), width=1, height=1, lw=0)
        if r.signals_reference_window:
            ax.add_patch(Rectangle(**rect, facecolor=SHADE))
            continue
        drop = r.prec_ref - r.prec
        if not r.checked or not np.isfinite(drop):
            ax.add_patch(Rectangle(**rect, facecolor="white", hatch="//////"))
            continue
        counts["checked"] += 1
        counts["holding"] += int(not (r.prec_drop or r.invalid))
        ax.add_patch(Rectangle(**rect, facecolor=DROP_CMAP(norm(max(drop, 0.0)))))
        if r.prec_drop:
            counts["prec_drop"] += 1
            ax.add_patch(
                Rectangle(
                    (x - 0.42, yy - 0.42),
                    0.84,
                    0.84,
                    fill=False,
                    ec=INK,
                    lw=1.0,
                    zorder=4,
                )
            )
        if r.invalid:
            counts["invalid"] += 1
            ax.plot(x, yy, marker="o", ms=1.6, color=INK, mew=0, zorder=5)

    # thin white grid so neighbouring cells stay apart
    ymax = y[-1] + 0.5 if len(y) else 0.5
    for x in range(len(p.windows) + 1):
        ax.plot([x - 0.5] * 2, [-0.5, ymax], color="white", lw=0.35, zorder=3)
    for yy in y:
        ax.plot(
            [-0.5, len(p.windows) - 0.5],
            [yy + 0.5] * 2,
            color="white",
            lw=0.35,
            zorder=3,
        )

    # update lines: an update decided at h is deployed for h+1
    for e in p.events.itertuples():
        if e.horizon_window_index not in x_of:
            continue
        xl = x_of[e.horizon_window_index] + 0.5
        remine = e.action == "REMINE_AND_RETRAIN"
        ax.plot(
            [xl, xl],
            [-0.5, ymax],
            color=BLUE if remine else MUTED,
            lw=1.0 if remine else 0.7,
            ls="-" if remine else (0, (1, 1)),
            zorder=6,
            clip_on=False,
        )
        ax.plot(
            xl,
            -0.95,
            ls="none",
            zorder=7,
            clip_on=False,
            mec=BLUE,
            mew=0.8,
            **(
                dict(marker="D", ms=3.0, mfc=BLUE)
                if remine
                else dict(marker="o", ms=2.8, mfc="white")
            ),
        )

    # schema version labels over their window span
    vs = p.version.reindex(p.windows).to_numpy()
    if len(set(vs)) > 1:
        starts = [0] + [i for i in range(1, len(vs)) if vs[i] != vs[i - 1]]
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else len(vs)
            if e - s < 2 and len(starts) > 4:
                continue  # too narrow to label
            ax.text(
                (s + e - 1) / 2,
                -1.55,
                rf"$V_{{{int(vs[s])}}}$",
                ha="center",
                va="bottom",
                fontsize=FS_SMALL,
                color=MUTED,
                clip_on=False,
            )

    ax.set_xlim(-0.5, len(p.windows) - 0.5)
    ax.set_ylim(ymax, -0.5)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_yticks(y, rows.label)
    for t, d in zip(ax.get_yticklabels(), rows.direction):
        t.set_color(RED if d == "attack" else BLUE)
    step = 1 if len(p.windows) <= 12 else (2 if len(p.windows) <= 30 else 5)
    ticks = [i for i, h in enumerate(p.windows) if h % step == 0]
    ax.set_xticks(ticks, [str(p.windows[i]) for i in ticks])
    ax.tick_params(axis="x", length=1.5)
    ax.set_xlabel("Window $h$")
    if title:
        ax.set_title(title, fontsize=FS, loc="left", pad=19 if len(set(vs)) > 1 else 9)

    # presence strip: one column per schema version
    versions = sorted(set(vs))
    if axs is not None:
        for j, v in enumerate(versions):
            for r in rows.itertuples():
                if v not in r.versions:
                    continue
                refound = j > 0 and versions[j - 1] in r.versions
                filled = j == 0 or refound
                axs.add_patch(
                    Rectangle(
                        (j - 0.3, ypos[r.pattern_id] - 0.3),
                        0.6,
                        0.6,
                        facecolor=MUTED if filled else "white",
                        ec=MUTED,
                        lw=0.6,
                    )
                )
        axs.set_xlim(-0.6, len(versions) - 0.4)
        axs.set_ylim(ymax, -0.5)
        axs.set_xticks(range(len(versions)), [str(int(v)) for v in versions])
        axs.set_title("$V_k$", fontsize=FS_SMALL, color=MUTED, pad=2)
        axs.tick_params(axis="x", length=0)
        axs.set_yticks([])
        axs.spines[["left", "bottom"]].set_visible(False)
        # direction brackets right of the strip
        for d, sel in (
            ("attack", rows.direction == "attack"),
            ("benign", rows.direction == "benign"),
        ):
            if sel.any():
                ys = y[sel.to_numpy()]
                xb = len(versions) - 0.25
                axs.plot(
                    [xb, xb],
                    [ys.min() - 0.35, ys.max() + 0.35],
                    color=RED if d == "attack" else BLUE,
                    lw=1.2,
                    clip_on=False,
                    solid_capstyle="butt",
                )
                axs.text(
                    xb + 0.35,
                    ys.mean(),
                    d,
                    rotation=270,
                    ha="left",
                    va="center",
                    fontsize=FS_SMALL,
                    color=RED if d == "attack" else BLUE,
                    clip_on=False,
                )

    refound = {}
    for j in range(1, len(versions)):
        a, b = versions[j - 1], versions[j]
        in_a = set(p.ps.pattern_id[p.ps.schema_version_active == a])
        in_b = set(p.ps.pattern_id[p.ps.schema_version_active == b])
        refound[f"V{a}->V{b}"] = dict(
            kept=len(in_a & in_b), new=len(in_b - in_a), gone=len(in_a - in_b)
        )
    return dict(
        rows=len(rows),
        dropped_never_checked=p.n_dropped,
        versions=[int(v) for v in versions],
        updates=[
            (int(e.horizon_window_index), e.action) for e in p.events.itertuples()
        ],
        refound=refound,
        **counts,
        prec_drop_cells=[
            (int(r.horizon_window_index), r.pattern_id)
            for r in cells[
                cells.prec_drop & ~cells.signals_reference_window
            ].itertuples()
        ],
        invalid_cells=[
            (int(r.horizon_window_index), r.pattern_id)
            for r in cells[cells.invalid & ~cells.signals_reference_window].itertuples()
        ],
    )


def legend_handles() -> list:
    return [
        Patch(facecolor=SHADE, lw=0, label="reference window"),
        Patch(
            facecolor="white", hatch="//////", ec="#bdbdbd", lw=0.4, label="not checked"
        ),
        Patch(fill=False, ec=INK, lw=1.0, label="sig.\\ precision drop"),
        Line2D(
            [], [], ls="none", marker="o", ms=2.2, color=INK, label="keep rule broken"
        ),
        Line2D([], [], color=BLUE, lw=1.0, marker="D", ms=3.0, label="re-mine"),
        Line2D(
            [],
            [],
            color=MUTED,
            lw=0.7,
            ls=(0, (1, 1)),
            marker="o",
            ms=2.8,
            mfc="white",
            mec=BLUE,
            label="retrain",
        ),
        Patch(facecolor=MUTED, ec=MUTED, label="re-found"),
        Patch(facecolor="white", ec=MUTED, label="newly mined"),
        Line2D([], [], ls="none", label=r"$^\dagger$\,tree rule (else predicate)"),
    ]


def plot(
    panels: list[tuple[Panel, str | None]],
    width: float,
    height: float | None,
    out_stem: str,
    out_dir: Path = OUT,
) -> list[dict]:
    n_rows = [len(p.rows) + 1 for p, _ in panels]
    n_v = max(len(set(p.version)) for p, _ in panels)
    n_win = max(len(p.windows) for p, _ in panels)
    if height is None:
        height = 0.8 + 0.105 * sum(n_rows) + 0.45 * (len(panels) - 1)
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(
        len(panels), 3, height_ratios=n_rows, width_ratios=[n_win, 0.7 * n_v + 1.4, 0.8]
    )
    summaries, sm = [], mpl.cm.ScalarMappable(Normalize(0, VMAX), DROP_CMAP)
    for i, (p, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i, 0])
        axs = fig.add_subplot(gs[i, 1]) if len(set(p.version)) > 1 else None
        summaries.append(draw_panel(ax, axs, p, title))
        if i == 0:
            cax = fig.add_subplot(gs[i, 2])
            cb = fig.colorbar(sm, cax=cax, extend="max")
            cb.set_label(
                r"precision drop $\mathrm{prec}_\mathrm{ref}-\mathrm{prec}$",
                fontsize=FS_SMALL,
            )
            cb.set_ticks([0, PRECISION_DROP, 0.1, 0.2, 0.3])
            cb.ax.tick_params(labelsize=FS_SMALL - 0.5, length=1.5)
            cb.outline.set_linewidth(0.4)
            cb.ax.axhline(PRECISION_DROP, color=INK, lw=0.6)
    fig.legend(
        handles=legend_handles(),
        loc="outside lower center",
        ncol=5,
        fontsize=FS_SMALL - 0.5,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{out_stem}.pdf")
    fig.savefig(out_dir / f"{out_stem}.png", dpi=300)
    plt.close(fig)
    return summaries


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="monitor_attached run dir with pattern_stats.csv",
    )
    p.add_argument("--gran", type=float, default=0.05)
    p.add_argument("--model", default="rf")
    p.add_argument("--feature-set", default="symbolic")
    p.add_argument(
        "--label-mode",
        default="audit",
        help="oracle, escalated, audit1, audit2, audit (5%%), audit10",
    )
    p.add_argument(
        "--all-rules", action="store_true", help="keep patterns that are never checked"
    )
    p.add_argument(
        "--broken-run-dir",
        type=Path,
        default=None,
        help="second panel: run with deliberately broken rules (same columns)",
    )
    p.add_argument(
        "--broken-injection", default=None, help="injection value to select in that run"
    )
    p.add_argument(
        "--broken-gran",
        type=float,
        default=None,
        help="granularity of that run (default --gran)",
    )
    p.add_argument(
        "--width",
        type=float,
        default=TEXTWIDTH_IN,
        help=f"inches (default text width {TEXTWIDTH_IN}, figure*; column is {COLUMN_W_IN})",
    )
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--out-stem", default=None)
    p.add_argument("--out-dir", type=Path, default=OUT)
    a = p.parse_args()

    run_dir = a.run_dir if a.run_dir.is_absolute() else REPO / a.run_dir
    main_panel = load_panel(
        run_dir, a.feature_set, a.model, a.gran, a.label_mode, a.all_rules
    )
    panels = [(main_panel, None)]
    if a.broken_run_dir is not None:
        bdir = (
            a.broken_run_dir
            if a.broken_run_dir.is_absolute()
            else REPO / a.broken_run_dir
        )
        bp = load_panel(
            bdir,
            a.feature_set,
            a.model,
            a.broken_gran or a.gran,
            a.label_mode,
            a.all_rules,
            a.broken_injection,
        )
        panels = [
            (main_panel, "(a) Real traffic"),
            (
                bp,
                "(b) Injected drift"
                + (f": {tex_label(a.broken_injection)}" if a.broken_injection else ""),
            ),
        ]
    stem = a.out_stem or (
        f"rule_validity_{a.feature_set}_{a.model}_g{str(a.gran).replace('.', '')}"
        f"_{a.label_mode}"
    )
    for s, (_, title) in zip(plot(panels, a.width, a.height, stem, a.out_dir), panels):
        print(f"\n=== {title or 'main'}")
        for k, v in s.items():
            print(f"  {k}: {v}")
    print(f"\n-> {a.out_dir / stem}.pdf / .png")


if __name__ == "__main__":
    main()

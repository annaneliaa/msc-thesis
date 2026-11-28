"""Fresh version of thesis Table 5.9 (AIT-ADS system robustness) on a fair protocol.

The thesis grid (baselines/ait_ads_{rf,logreg,xgboost}.py and ait_ads_mining.py)
drops mixed groups (attack + benign alerts) from training AND testing and
scores per group. Under DeepCASE grouping ~80% of a scenario's alerts sit in a
few huge mixed groups, so dropping them removes almost all benign traffic and
inflates F1; under AlertBERT grouping `hour_of_day` is a testbed shortcut
(FINDINGS.md, 2026-11-22). This module reruns the same grid with three changes:

* **Mixed groups stay in the test set.** Training uses the labelled groups only
  (a mixed group has no clean label to learn from), as before. The split is
  the AIT-ADS DeepCASE comparison's (`ait_ads_alerts.split_groups`): the
  labelled groups in time order are cut 70/30 (`mining_comparison.scenario_split`),
  and every mixed/unlabelled group that *overlaps* the test period joins the
  test set (`ait_ads_alerts.split_groups_overlapping`); only its alerts at or
  after the cut are scored. DeepCASE's huge mixed groups start early and span
  most of a scenario, so a "starts after the cut" rule would still leave them
  out. Note the thesis cut the cache order, not the time order; sorting by
  start time moves a few boundary groups (small effect, FINDINGS.md).
* **Scored at alert level (primary) and group level.** Each test alert counts
  once with its own time-window label; an alert is escalated iff its group is.
  So escalating a huge mixed group costs every benign alert in it. Group level:
  a test group is an attack iff it holds any attack alert. Flag-everything F1
  is reported next to every score. The thesis-style score (labelled test
  groups only, mixed dropped) is kept as `labelled_f1` for comparison.
* **No `hour_of_day`** by default (`keep_hour=True` restores it).

Everything else is the thesis setup: the same 5 groupings, scenarios, leakage
guard for alertbert/deepcase, base features (computed fresh from the groups,
not from the cached parquet), 3 models, random + class-weighted training pools
(`baselines/_sampling.py`), 5 seeds, `predict()` at 0.5, and single-tree
contrast mining (`baselines/_mining_modes.mining_attribute_config`) on the
training groups.

Outputs (`artifacts/experiments/ait_ads_table59/<ts>/`): `cells_<grouping>.csv`
(one row per scenario x model x condition x arm x seed), `skips_<grouping>.csv`,
`split_<grouping>.csv`, and after `summarize`: `cells_mean.csv`,
`table59_alert.csv`, `table59_group.csv`, `summary.txt`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.paths import ROOT
from thesis.schemas.groups import AlertGroup

GROUPINGS = ["fixed_window", "time_delta", "cscas_grouping", "alertbert", "deepcase"]
MODELS = ["rf", "logreg", "xgboost"]
CONDITIONS = ["random", "class_weighted"]
ARMS = ["none", "mined"]
BASE_FEATURES = ["hour_of_day", "n_alerts", "n_sigs", "n_hosts", "n_shorts"]
DEFAULT_OUT_ROOT = ROOT / "artifacts" / "experiments" / "ait_ads_table59"


@dataclass
class Table59Config:
    groupings: list[str] = field(default_factory=lambda: list(GROUPINGS))
    scenarios: list[str] | None = None  # None = every AIT-ADS scenario
    models: list[str] = field(default_factory=lambda: list(MODELS))
    conditions: list[str] = field(default_factory=lambda: list(CONDITIONS))
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    keep_hour: bool = False
    mining_mode: str = "single_tree"
    out_dir: Path | None = None

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in BASE_FEATURES if self.keep_hour or c != "hour_of_day"]


# ---------------------------------------------------------------- metrics


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def flag_all_f1(n_pos: float, n_total: float) -> float:
    """F1 of escalating everything: precision = prevalence, recall = 1."""
    if not n_total or not n_pos:
        return 0.0
    p = n_pos / n_total
    return 2 * p / (1 + p)


def _ap(y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float:
    from sklearn.metrics import average_precision_score

    if weight is not None:
        keep = weight > 0
        y, score, weight = y[keep], score[keep], weight[keep]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score, sample_weight=weight))


def score_test(
    escalate: np.ndarray,
    score: np.ndarray,
    n_attack_alerts: np.ndarray,
    n_benign_alerts: np.ndarray,
    labelled_y: np.ndarray,
) -> dict[str, float]:
    """Alert- and group-level metrics for one fitted model on the test groups.

    escalate/score: per test group. n_attack_alerts/n_benign_alerts: alert
    counts per test group. labelled_y: the group label (0/1) of labelled test
    groups, -1 for mixed/unlabelled ones (thesis-style score uses only >= 0).
    """
    esc = escalate.astype(bool)
    a, b = n_attack_alerts.astype(float), n_benign_alerts.astype(float)
    # alert level: every alert counts once, escalated iff its group is
    ap_, ar_, af_ = _prf(a[esc].sum(), b[esc].sum(), a[~esc].sum())
    y_alert = np.r_[np.ones(len(a)), np.zeros(len(b))]
    s_alert = np.r_[score, score]
    w_alert = np.r_[a, b]
    # group level: a group is an attack iff it holds any attack alert
    yg = (a > 0).astype(int)
    gp, gr, gf = _prf(
        float((esc & (yg == 1)).sum()),
        float((esc & (yg == 0)).sum()),
        float((~esc & (yg == 1)).sum()),
    )
    # thesis-style: labelled test groups only (mixed dropped)
    lab = labelled_y >= 0
    ly, lesc = labelled_y[lab], esc[lab]
    _, _, lf = _prf(
        float((lesc & (ly == 1)).sum()),
        float((lesc & (ly == 0)).sum()),
        float((~lesc & (ly == 1)).sum()),
    )
    return {
        "alert_precision": ap_,
        "alert_recall": ar_,
        "alert_f1": af_,
        "alert_pr_auc": _ap(y_alert, s_alert, w_alert),
        "group_precision": gp,
        "group_recall": gr,
        "group_f1": gf,
        "group_pr_auc": _ap(yg, score),
        "labelled_f1": lf,
        "alerts_escalated": float(a[esc].sum() + b[esc].sum()),
        "groups_escalated": float(esc.sum()),
    }


# ---------------------------------------------------------------- data


@dataclass
class CellData:
    """One (grouping, scenario): training and test groups plus their features."""

    grouping: str
    scenario: str
    train_groups: list[AlertGroup]
    test_groups: list[AlertGroup]
    train_df: pd.DataFrame  # base features + Label
    test_base: pd.DataFrame  # base features of the test groups
    n_attack_alerts: np.ndarray
    n_benign_alerts: np.ndarray
    labelled_y: np.ndarray
    cut_ts: int


def base_features(groups: list[AlertGroup]) -> pd.DataFrame:
    """The AIT-ADS base features, computed directly from the groups (never
    from the cached alert_groups_base.parquet, which once held the
    cscas_grouping base-feature bug)."""
    from thesis.encoders.baseline import compute_ait_ads_baseline_features

    return pd.DataFrame(
        [compute_ait_ads_baseline_features(g) for g in groups], columns=BASE_FEATURES
    )


def alert_counts(
    alerts: pd.DataFrame, n_test_groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """(attack alerts, benign alerts) per test group, from attach_alerts' table."""
    te = alerts[alerts["is_test"]]
    att = te.groupby("test_group")["label"].sum()
    tot = te.groupby("test_group")["label"].size()
    idx = np.arange(n_test_groups)
    n_att = att.reindex(idx, fill_value=0).to_numpy(np.int64)
    n_tot = tot.reindex(idx, fill_value=0).to_numpy(np.int64)
    return n_att, n_tot - n_att


def load_cell(grouping: str, scenario: str) -> CellData:
    from thesis.baselines._ait_ads_data import load_ait_ads_alert_groups

    # Not deepcase_ait_ads: that module imports torch, which segfaults next to
    # xgboost on macOS. ait_ads_alerts holds the same helpers without it.
    from thesis.system_eval.ait_ads_alerts import (
        _read_tokenized,
        attach_alerts,
        split_groups_overlapping,
    )

    groups = load_ait_ads_alert_groups(scenario, grouping)
    train, test, cut = split_groups_overlapping(groups)
    alerts = attach_alerts(_read_tokenized(scenario), train, test, "signature")
    # a mixed group spanning the cut is a test group, but only its alerts in
    # the test period are scored (labelled test groups start after the cut)
    n_att, n_ben = alert_counts(alerts[alerts["ts"] >= cut], len(test))
    train_df = base_features(train)
    train_df["Label"] = [1 if g.group_label == "attack" else 0 for g in train]
    labelled_y = np.array(
        [{"attack": 1, "benign": 0}.get(g.group_label, -1) for g in test], dtype=int
    )
    return CellData(
        grouping,
        scenario,
        train,
        test,
        train_df,
        base_features(test),
        n_att,
        n_ben,
        labelled_y,
        int(cut),
    )


def split_row(d: CellData) -> dict:
    mixed = d.labelled_y < 0
    return {
        "grouping": d.grouping,
        "scenario": d.scenario,
        "cut_ts": d.cut_ts,
        "n_train_groups": len(d.train_groups),
        "n_train_attack_groups": int(d.train_df["Label"].sum()),
        "n_test_groups": len(d.test_groups),
        "n_test_mixed_groups": int(mixed.sum()),
        "n_test_attack_groups_any": int((d.n_attack_alerts > 0).sum()),
        "n_test_alerts": int(d.n_attack_alerts.sum() + d.n_benign_alerts.sum()),
        "n_test_attack_alerts": int(d.n_attack_alerts.sum()),
        "share_test_alerts_in_mixed": float(
            (d.n_attack_alerts[mixed].sum() + d.n_benign_alerts[mixed].sum())
            / max(d.n_attack_alerts.sum() + d.n_benign_alerts.sum(), 1)
        ),
        "flag_all_alert_f1": flag_all_f1(
            d.n_attack_alerts.sum(), d.n_attack_alerts.sum() + d.n_benign_alerts.sum()
        ),
        "flag_all_group_f1": flag_all_f1(
            (d.n_attack_alerts > 0).sum(), len(d.test_groups)
        ),
        "flag_all_labelled_f1": flag_all_f1(
            (d.labelled_y == 1).sum(), (d.labelled_y >= 0).sum()
        ),
    }


# ---------------------------------------------------------------- models


def build_classifier(model: str, seed: int, extra_kwargs: dict):
    """The thesis AIT-ADS baselines' models (baselines/ait_ads_mining.py)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    if model == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            class_weight=extra_kwargs.get("class_weight"),
        )
    if model == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            scale_pos_weight=extra_kwargs.get("scale_pos_weight"),
        )
    if model == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=seed,
                        class_weight=extra_kwargs.get("class_weight"),
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown model {model!r}")


def mine_symbolic(
    d: CellData, mining_mode: str, work_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Single-tree contrast mining on the training groups, as ait_ads_mining.py:
    returns (symbolic train features, symbolic test features, n features)."""
    from thesis.baselines._mining_modes import mining_attribute_config
    from thesis.encoders.symbolic import SymbolicFeatureEncoder
    from thesis.features.schema_builder import build_symbolic_feature_schema
    from thesis.mining.atemporal.contrast_tree.attribute_mining_job import (
        run_alert_group_attribute_mining_job,
    )
    from thesis.pipeline.pipeline import save_alert_groups_json

    tag = f"{d.grouping}_{d.scenario}"
    path = work_dir / f"train_groups_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_alert_groups_json(d.train_groups, path)
    res = run_alert_group_attribute_mining_job(
        alert_groups_path=path,
        scenario_name=d.scenario,
        run_name=f"ait_ads_table59_{tag}",
        config=mining_attribute_config(mining_mode),
    )
    schema = build_symbolic_feature_schema(
        df=res.mined_df,
        source_label="attack",
        schema_name=f"ait_ads_table59_{tag}",
        schema_version="0.1.0",
        predicates=res.predicates,
    )
    enc = SymbolicFeatureEncoder(feature_schema=schema)
    return (
        enc.transform(d.train_groups),
        enc.transform(d.test_groups),
        len(schema.features),
    )


def run_cell(d: CellData, cfg: Table59Config, work_dir: Path) -> pd.DataFrame:
    from thesis.baselines._sampling import class_weighted_pool, random_undersample_pool

    cols = cfg.feature_cols
    train = d.train_df.reset_index(drop=True)
    sym_tr, sym_te, n_sym = mine_symbolic(d, cfg.mining_mode, work_dir)
    X_te = {
        "none": d.test_base[cols].to_numpy(float),
        "mined": np.hstack(
            [
                d.test_base[cols].to_numpy(float),
                sym_te.reset_index(drop=True).to_numpy(float),
            ]
        ),
    }
    train_full = pd.concat(
        [train, sym_tr.reset_index(drop=True).add_prefix("sym::")], axis=1
    )
    sym_cols = [c for c in train_full.columns if c.startswith("sym::")]
    # random_undersample_pool concatenates `important` as-is, so it must come
    # from the frame that already holds the mined columns.
    important = train_full[train_full["Label"] == 1]
    pools = {
        "random": lambda seed: random_undersample_pool(train_full, important, seed),
        "class_weighted": lambda seed: class_weighted_pool(train_full, seed=seed),
    }
    rows = []
    for cond in cfg.conditions:
        for seed in cfg.seeds:
            pool, kw = pools[cond](seed)
            y_tr = pool["Label"].to_numpy(int)
            for arm in ARMS:
                feats = cols if arm == "none" else cols + sym_cols
                X_tr = pool[feats].to_numpy(float)
                for model in cfg.models:
                    clf = build_classifier(model, seed, kw)
                    clf.fit(X_tr, y_tr)
                    esc = clf.predict(X_te[arm]).astype(int)
                    score = clf.predict_proba(X_te[arm])[:, 1]
                    m = score_test(
                        esc, score, d.n_attack_alerts, d.n_benign_alerts, d.labelled_y
                    )
                    rows.append(
                        {
                            "grouping": d.grouping,
                            "scenario": d.scenario,
                            "model": model,
                            "condition": cond,
                            "arm": arm,
                            "seed": seed,
                            "n_symbolic": n_sym if arm == "mined" else 0,
                            **m,
                        }
                    )
    return pd.DataFrame(rows)


def run_grouping(grouping: str, cfg: Table59Config, out_dir: Path) -> None:
    """Every scenario for one grouping; writes cells/skips/split CSVs."""
    from thesis.baselines._ait_ads_grouping import LEAKAGE_SCENARIOS, LEARNED_METHODS
    from thesis.configs import load_scenarios

    scenarios = cfg.scenarios or load_scenarios("ait-ads")
    cells, skips, splits = [], [], []
    for scenario in scenarios:
        t0 = time.time()
        if grouping in LEARNED_METHODS and scenario in LEAKAGE_SCENARIOS:
            skips.append(
                {
                    "grouping": grouping,
                    "scenario": scenario,
                    "reason": "leakage: grouping model trained on this scenario",
                }
            )
            continue
        try:
            d = load_cell(grouping, scenario)
        except Exception as exc:  # e.g. deepcase/santos unseen event types
            skips.append(
                {
                    "grouping": grouping,
                    "scenario": scenario,
                    "reason": f"load failed: {type(exc).__name__}: {exc}"[:300],
                }
            )
            print(f"  [skip] {grouping}/{scenario}: load failed ({exc})", flush=True)
            continue
        splits.append(split_row(d))
        if d.train_df["Label"].nunique() < 2:
            skips.append(
                {
                    "grouping": grouping,
                    "scenario": scenario,
                    "reason": "no attack groups in the training split",
                }
            )
            print(f"  [skip] {grouping}/{scenario}: no training attacks", flush=True)
            continue
        if d.n_attack_alerts.sum() == 0:
            skips.append(
                {
                    "grouping": grouping,
                    "scenario": scenario,
                    "reason": "no attack alerts in the test split",
                }
            )
            continue
        cells.append(run_cell(d, cfg, out_dir / "work"))
        print(f"  {grouping}/{scenario}: done ({time.time() - t0:.0f}s)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(cells).to_csv(
        out_dir / f"cells_{grouping}.csv", index=False
    ) if cells else None
    pd.DataFrame(skips, columns=["grouping", "scenario", "reason"]).to_csv(
        out_dir / f"skips_{grouping}.csv", index=False
    )
    pd.DataFrame(splits).to_csv(out_dir / f"split_{grouping}.csv", index=False)


# ---------------------------------------------------------------- summary


def pooled_table(mean: pd.DataFrame, level: str) -> pd.DataFrame:
    """Thesis Table 5.9 layout per grouping, for `level` in {alert, group, labelled}:
    cells = (model, scenario, condition) with both arms; % F1=0 (unmined);
    mean non-zero F1 unmined/mined; mean ΔF1; helps/hurts/same; mean
    flag-all F1; cells where the unmined model beats flag-all."""
    f = f"{level}_f1"
    flag = f"flag_all_{level}_f1"
    piv = mean.pivot_table(
        index=["grouping", "scenario", "model", "condition"], columns="arm", values=f
    ).dropna()
    fl = mean.groupby(["grouping", "scenario"])[flag].first()
    rows = []
    for g, sub in piv.groupby(level="grouping"):
        u, m = sub["none"], sub["mined"]
        dlt = m - u
        flg = fl.reindex(sub.index.droplevel(["model", "condition"])).to_numpy()
        rows.append(
            {
                "grouping": g,
                "cells": len(sub),
                "pct_f1_zero_unmined": 100 * float((u == 0).mean()),
                "f1_unmined_nonzero": float(u[u > 0].mean())
                if (u > 0).any()
                else float("nan"),
                "f1_mined_nonzero": float(m[m > 0].mean())
                if (m > 0).any()
                else float("nan"),
                "mean_delta_f1": float(dlt.mean()),
                "helps": int((dlt > 1e-9).sum()),
                "hurts": int((dlt < -1e-9).sum()),
                "same": int((dlt.abs() <= 1e-9).sum()),
                "flag_all_f1_mean": float(np.nanmean(flg))
                if len(flg)
                else float("nan"),
                "unmined_beats_flag_all": int((u.to_numpy() > flg).sum()),
            }
        )
    order = {g: i for i, g in enumerate(GROUPINGS)}
    return (
        pd.DataFrame(rows)
        .sort_values("grouping", key=lambda s: s.map(order))
        .reset_index(drop=True)
    )


def summarize(out_dir: Path) -> str:
    cells = pd.concat(
        [pd.read_csv(p) for p in sorted(out_dir.glob("cells_*.csv"))], ignore_index=True
    )
    splits = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted(out_dir.glob("split_*.csv"))
            if p.stat().st_size > 1
        ],
        ignore_index=True,
    )
    skips = pd.concat(
        [pd.read_csv(p) for p in sorted(out_dir.glob("skips_*.csv"))], ignore_index=True
    )
    metric_cols = [
        c
        for c in cells.columns
        if c.split("_")[0] in ("alert", "group", "labelled", "alerts", "groups")
    ]
    mean = (
        cells.groupby(["grouping", "scenario", "model", "condition", "arm"])[
            metric_cols
        ]
        .mean()
        .reset_index()
        .merge(
            splits[
                [
                    "grouping",
                    "scenario",
                    "flag_all_alert_f1",
                    "flag_all_group_f1",
                    "flag_all_labelled_f1",
                    "share_test_alerts_in_mixed",
                ]
            ],
            on=["grouping", "scenario"],
        )
    )
    mean.to_csv(out_dir / "cells_mean.csv", index=False)
    tables = {lvl: pooled_table(mean, lvl) for lvl in ("alert", "group", "labelled")}
    for lvl, t in tables.items():
        t.to_csv(out_dir / f"table59_{lvl}.csv", index=False)
    pd.set_option("display.width", 220)
    text = [
        f"Fresh Table 5.9 -- {out_dir.name}",
        "",
        "[split per grouping x scenario]",
        splits.round(3).to_string(index=False),
        "",
        "[skipped]",
        skips.to_string(index=False) if len(skips) else "(none)",
        "",
    ]
    for lvl, title in (
        (
            "alert",
            "alert level (primary): every test alert counts once, mixed groups kept",
        ),
        (
            "group",
            "group level: a group is an attack iff it holds any attack alert, mixed groups kept",
        ),
        ("labelled", "thesis-style: labelled test groups only (mixed dropped)"),
    ):
        text += [
            f"[Table 5.9, {title}]",
            tables[lvl].round(3).to_string(index=False),
            "",
        ]
    out = "\n".join(text)
    (out_dir / "summary.txt").write_text(out, encoding="utf-8")
    return out


def write_config(cfg: Table59Config, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = asdict(cfg)
    d["out_dir"] = str(out_dir)
    d["feature_cols"] = cfg.feature_cols
    (out_dir / "config.json").write_text(json.dumps(d, indent=2), encoding="utf-8")

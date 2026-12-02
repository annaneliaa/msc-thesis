"""IsolationForest(n_estimators=100, contamination=0.05) counterpart to
ait_ads_anomaly.py. It is fit on benign rows of the 5-column AIT-ADS base
schema and evaluated per (grouping_method, scenario). This isolates the
detector choice the way ait_ads_logreg.py and ait_ads_xgboost.py do for
classifiers.

It uses _ait_ads_data.load_ait_ads_baseline_split, so it scores the same rows
as the other ait_ads scripts. The single-class guard is test-side only, as in
ait_ads_anomaly.py, and the same scenario exclusions do not apply.

There are no pool conditions. IsolationForest is stochastic, so the 5-seed
protocol is used and the seed mean and per-seed breakdown are stored. Each
result also stores the seed-averaged workload_at_recall.

Existing results are skipped if they are in the current format. Set
AIT_ADS_FORCE=1 to rerun everything. AIT_ADS_SCENARIOS and
AIT_ADS_GROUPING_METHODS restrict the run.

Run from src/thesis/baselines with python ait_ads_anomaly_iforest.py.
"""

import os
import traceback

from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from thesis.baselines._ait_ads_data import (
    GROUPING_METHODS as ALL_GROUPING_METHODS,
    load_ait_ads_baseline_split,
)
from thesis.baselines._ait_ads_grouping import LEAKAGE_SCENARIOS, LEARNED_METHODS
from thesis.baselines._results import (
    anomaly_results_current,
    save_anomaly_results,
)
from thesis.configs import load_scenarios
from thesis.training.workload import (
    average_workload_at_recall,
    compute_workload_at_recall,
)

FEATURE_COLS = ["hour_of_day", "n_alerts", "n_sigs", "n_hosts", "n_shorts"]

FORCE = os.environ.get("AIT_ADS_FORCE", "0") == "1"

print("Using device: cpu")

_scenarios_env = os.environ.get("AIT_ADS_SCENARIOS")
SCENARIOS = (
    [s.strip() for s in _scenarios_env.split(",") if s.strip()]
    if _scenarios_env
    else load_scenarios("ait-ads")
)

_grouping_methods_env = os.environ.get("AIT_ADS_GROUPING_METHODS")
GROUPING_METHODS = (
    [g.strip() for g in _grouping_methods_env.split(",") if g.strip()]
    if _grouping_methods_env
    else ALL_GROUPING_METHODS
)


def run_scenario(scenario: str, grouping_method: str) -> None:
    run_tag = f"{grouping_method}_{scenario}"
    result_name = f"ait_ads_anomaly_{run_tag}_iforest"
    print(
        f"\n{'=' * 70}\n  SCENARIO: {scenario} / GROUPING: {grouping_method}\n{'=' * 70}"
    )
    if not FORCE and anomaly_results_current(result_name, require_seeds=True):
        print(
            f"  [skip] {run_tag}: {result_name}.json already exists (set AIT_ADS_FORCE=1 to re-run)."
        )
        return
    if grouping_method in LEARNED_METHODS and scenario in LEAKAGE_SCENARIOS:
        print(
            f"  [skip] {scenario}/{grouping_method}: would be self-training "
            f"leakage -- {grouping_method}'s model was trained on this scenario. "
            "See _ait_ads_grouping.py's module docstring."
        )
        return

    train, test = load_ait_ads_baseline_split(scenario, grouping_method=grouping_method)
    print(
        f"  {len(train)} train / {len(test)} test alert_groups, "
        f"{int(train['Label'].sum())} train positive, "
        f"{int(test['Label'].sum())} test positive"
    )
    if test["Label"].nunique() < 2:
        print(f"  [skip] {run_tag}: single-class test split.")
        return

    train_benign = train[train["Label"] == 0]
    if len(train_benign) == 0:
        print(f"  [skip] {run_tag}: no benign rows in train split.")
        return

    X_train = train_benign[FEATURE_COLS].values
    X_test = test[FEATURE_COLS].values
    y_test = test["Label"].values

    print(f"\n=== {run_tag} / anomaly (IsolationForest, base schema) ===")
    print(f"  Training on {len(train_benign)} benign-only rows (natural count)")

    # 5 seeds of IsolationForest(random_state=seed) on identical benign rows.
    # Metrics at the default cut and at the tuned operating point are averaged
    # over seeds before saving.
    seed_metrics: list[dict[str, float]] = []
    seed_workloads: list[dict] = []
    for seed in range(5):
        model = IsolationForest(
            n_estimators=100, contamination=0.05, random_state=seed, n_jobs=-1
        )
        model.fit(X_train)

        scores = -model.decision_function(X_test)  # higher = more anomalous
        y_pred = (model.predict(X_test) == -1).astype(int)  # 1 = anomaly = attack

        seed_metrics.append(
            {
                "auc": roc_auc_score(y_test, scores),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
            }
        )
        seed_workloads.append(compute_workload_at_recall(y_test, scores))

    workload = average_workload_at_recall(seed_workloads)
    mean = {
        k: sum(m[k] for m in seed_metrics) / len(seed_metrics)
        for k in ("auc", "precision", "recall", "f1")
    }
    w90 = workload.get("0.90")
    print(
        f"  mean of 5 seeds: AUC={mean['auc']:.3f} P={mean['precision']:.3f} "
        f"R={mean['recall']:.3f} F1={mean['f1']:.3f} (default cut)"
        + (f"  |  @recall>=0.90: P={w90['precision']:.3f}" if w90 else "")
    )

    save_anomaly_results(
        name=result_name,
        description=(
            f"AIT-ADS scenario '{scenario}' grouped with '{grouping_method}': "
            "5-column base schema, IsolationForest(n_estimators=100, "
            "contamination=0.05) fit on benign-only train rows, evaluated "
            "on the scenario's full test split. Test-side-only single-"
            "class guard -- same exemption as ait_ads_anomaly.py's "
            "OneClassSVM from the classifier baselines' train-side guard. "
            "Mean over 5 seeds (random_state=0..4); precision/recall/f1 at "
            "the default contamination=0.05 cut; workload_at_recall is the "
            "seed-averaged tuned-threshold view."
        ),
        seeds=seed_metrics,
        workload=workload,
    )


for _grouping_method in GROUPING_METHODS:
    for _scenario in SCENARIOS:
        try:
            run_scenario(_scenario, _grouping_method)
        except Exception:
            print(
                f"\n[ERROR] {_grouping_method}_{_scenario}: unhandled exception -- "
                "continuing to the next combo."
            )
            traceback.print_exc()

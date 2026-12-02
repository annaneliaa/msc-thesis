"""OneClassSVM anomaly baseline with mined features on AIT-ADS. It is the
anomaly counterpart to ait_ads_mining.py and the mining sibling of
ait_ads_anomaly.py. The 5-column base schema is extended with symbolic
features mined from the train split and fit as a one-class model on benign
rows only.

It uses load_ait_ads_baseline_split_with_groups, so it scores the same rows
as the other ait_ads_* scripts. The guard checks the test side only, as in
ait_ads_anomaly.py, so this is the only mining-based script that gives a
result for harrison, santos and russellmitchell. Their train splits are 100%
benign, so mining finds no predicates and the model falls back to the plain
base schema.

There are no pool conditions or seeds, because the fit is deterministic. The
IsolationForest version (ait_ads_mining_anomaly_iforest.py) runs 5 seeds.
Each result also stores `workload_at_recall`. A combination is skipped if its
result exists in the current format, and AIT_ADS_FORCE=1 reruns it.

Environment variables AIT_ADS_SCENARIOS and AIT_ADS_GROUPING_METHODS restrict
the run. AIT_ADS_MINING_MODE selects the tree as in cscas_mining_anomaly.py.
"two_tree" discards attack-leaning patterns before the schema is built and
writes "_twotree"-suffixed files.

Run from src/thesis/baselines with python ait_ads_mining_anomaly.py.
"""

import os
import traceback

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from thesis.baselines._ait_ads_data import (
    GROUPING_METHODS as ALL_GROUPING_METHODS,
    load_ait_ads_baseline_split_with_groups,
)
from thesis.baselines._ait_ads_grouping import LEAKAGE_SCENARIOS, LEARNED_METHODS
from thesis.baselines._mining_modes import (
    MINING_MODE_SUFFIX,
    active_mining_mode,
    discard_attack_patterns,
    mining_attribute_config_anomaly,
)
from thesis.baselines._results import (
    anomaly_results_current,
    save_anomaly_results,
)
from thesis.configs import load_scenarios
from thesis.encoders.symbolic import SymbolicFeatureEncoder
from thesis.features.schema_builder import build_symbolic_feature_schema
from thesis.mining.atemporal.contrast_tree.attribute_mining_job import (
    run_alert_group_attribute_mining_job,
)
from thesis.paths import CACHE_DIR
from thesis.pipeline.pipeline import save_alert_groups_json
from thesis.training.workload import compute_workload_at_recall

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

# Mining tree mode. AIT_ADS_MINING_MODE picks "single_tree" (default) or
# "two_tree", which writes "_twotree"-suffixed result files. See _mining_modes.py.
MINING_MODE = active_mining_mode("AIT_ADS_MINING_MODE")
MODE_SUFFIX = MINING_MODE_SUFFIX[MINING_MODE]
print(f"Mining tree mode: {MINING_MODE}")


def run_scenario(scenario: str, grouping_method: str) -> None:
    run_tag = f"{grouping_method}_{scenario}"
    result_name = f"ait_ads_mining_anomaly_{run_tag}_ocsvm{MODE_SUFFIX}"
    print(
        f"\n{'=' * 70}\n  SCENARIO: {scenario} / GROUPING: {grouping_method}\n{'=' * 70}"
    )
    if not FORCE and anomaly_results_current(result_name):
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

    train, test, train_groups, test_groups = load_ait_ads_baseline_split_with_groups(
        scenario, grouping_method=grouping_method
    )
    print(
        f"  {len(train)} train / {len(test)} test alert_groups, "
        f"{int(train['Label'].sum())} train positive, "
        f"{int(test['Label'].sum())} test positive"
    )
    # The guard checks the test side only. A train split with no attacks is fine
    # because the model fits on benign rows, and mining then yields 0 predicates.
    if test["Label"].nunique() < 2:
        print(f"  [skip] {run_tag}: single-class test split.")
        return

    train_benign = train[train["Label"] == 0]
    if len(train_benign) == 0:
        print(f"  [skip] {run_tag}: no benign rows in train split.")
        return

    # train.index equals row positions and train_groups is aligned with train, so
    # train_benign.index gives positions into symbolic_train_df.
    assert list(train.index) == list(range(len(train)))

    train_alert_groups_path = (
        CACHE_DIR
        / scenario
        / "groups"
        / grouping_method
        / "mining_anomaly"
        / "train_alert_groups.json"
    )
    train_alert_groups_path.parent.mkdir(parents=True, exist_ok=True)
    save_alert_groups_json(train_groups, train_alert_groups_path)

    print(f"  Mining attribute schema on {run_tag} train split ({MINING_MODE} mode)...")
    mining_result = run_alert_group_attribute_mining_job(
        alert_groups_path=train_alert_groups_path,
        scenario_name=scenario,
        run_name=f"ait_ads_mining_anomaly_{run_tag}{MODE_SUFFIX}",
        config=mining_attribute_config_anomaly(MINING_MODE),
    )
    print(f"    Mined {len(mining_result.predicates)} predicates from train split.")

    # In two_tree mode, discard every attack-leaning mined pattern before the
    # schema is built, so the benign-only detector gets no attack-derived features.
    # Single-tree mode keeps the mining result as is.
    if MINING_MODE == "two_tree":
        mined_df, mined_predicates = discard_attack_patterns(
            mining_result.mined_df, mining_result.predicates
        )
    else:
        mined_df, mined_predicates = mining_result.mined_df, mining_result.predicates

    symbolic_schema = build_symbolic_feature_schema(
        df=mined_df,
        source_label="attack",
        schema_name=f"ait_ads_mining_anomaly_symbolic_{run_tag}",
        schema_version="0.1.0",
        predicates=mined_predicates,
    )
    print(f"    Built {len(symbolic_schema.features)} symbolic features.")

    encoder = SymbolicFeatureEncoder(feature_schema=symbolic_schema)
    symbolic_train_df = encoder.transform(train_groups)
    symbolic_test_df = encoder.transform(test_groups)

    print(f"  Training on {len(train_benign)} benign-only rows (natural count)")
    X_train = pd.concat(
        [
            train_benign[FEATURE_COLS].reset_index(drop=True),
            symbolic_train_df.iloc[train_benign.index].reset_index(drop=True),
        ],
        axis=1,
    ).values
    X_test = pd.concat(
        [
            test[FEATURE_COLS].reset_index(drop=True),
            symbolic_test_df.reset_index(drop=True),
        ],
        axis=1,
    ).values
    y_test = test["Label"].values

    # Same estimator as model_factory's "ocsvm", built inline. The fit is
    # deterministic.
    model = Pipeline(
        [("scaler", StandardScaler()), ("clf", OneClassSVM(kernel="rbf", nu=0.05))]
    )
    model.fit(X_train)

    scores = -model.decision_function(X_test)  # higher = more anomalous
    y_pred = (model.predict(X_test) == -1).astype(int)  # 1 = anomaly = attack

    auc = roc_auc_score(y_test, scores)
    p = precision_score(y_test, y_pred, zero_division=0)
    r = recall_score(y_test, y_pred, zero_division=0)
    f = f1_score(y_test, y_pred, zero_division=0)
    workload = compute_workload_at_recall(y_test, scores)
    w90 = workload.get("0.90")
    print(
        f"  AUC={auc:.3f} P={p:.3f} R={r:.3f} F1={f:.3f} (default nu=0.05 cut)"
        + (
            f"  |  @recall>=0.90: P={w90['precision']:.3f} FP={int(w90['fp'])}"
            if w90
            else ""
        )
    )

    save_anomaly_results(
        name=result_name,
        description=(
            f"AIT-ADS scenario '{scenario}' grouped with '{grouping_method}': "
            "5-column base schema + attribute-mined symbolic features "
            f"(contrast-set + decision-tree rules, {MINING_MODE} mode, mined "
            "on the same train split"
            + (
                ", attack-leaning mined patterns discarded before schema-building"
                if MINING_MODE == "two_tree"
                else ""
            )
            + "), OneClassSVM(kernel='rbf', nu=0.05) fit on benign-only "
            "train rows, evaluated on the scenario's full test split. "
            "Test-side-only single-class guard -- recovers scenarios "
            "excluded from ait_ads_mining.py by its train-side guard. "
            "precision/recall/f1 at the default nu=0.05 cut; "
            "workload_at_recall is the tuned-threshold view."
        ),
        metrics={"auc": auc, "precision": p, "recall": r, "f1": f},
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

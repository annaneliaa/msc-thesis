"""Mining baseline on AIT-ADS. It is the counterpart to cscas_mining.py and the
mining sibling of ait_ads_rf.py. The 5-column base schema is extended with
symbolic features mined from the same train split (contrast sets and
decision-tree rules) and evaluated per (grouping_method, scenario).

It uses load_ait_ads_baseline_split_with_groups, which returns the same rows
as the other ait_ads_* scripts plus the AlertGroup objects that mining
needs. Unlike cscas_mining.py there are no excluded fields, because AIT-ADS
alert groups have no label-adjacent offline columns. The mined schema is
built in memory and does not use the on-disk registry.

The mined matrix is fit with RF (saved as ait_ads_mining_<run_tag>), LogReg
and XGBoost. Two pool conditions are run, random undersampling and
class-weighted. Guided pools are CSCAS-only.

A combination is skipped only if all three results exist. If some are
missing, the mining pass runs once and only the missing models are saved.
AIT_ADS_FORCE=1 reruns everything. AIT_ADS_SCENARIOS and
AIT_ADS_GROUPING_METHODS restrict the run.

AIT_ADS_MINING_MODE selects the tree, as CSCAS_MINING_MODE does for
cscas_mining.py. "single_tree" is the default. "two_tree" adds a deeper
attack-facing tree (see _mining_modes.py) and writes "_twotree"-suffixed
files.

Run from src/thesis/baselines with python ait_ads_mining.py.
"""

import os
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from thesis.baselines._ait_ads_data import (
    GROUPING_METHODS as ALL_GROUPING_METHODS,
    load_ait_ads_baseline_split_with_groups,
)
from thesis.baselines._ait_ads_grouping import LEAKAGE_SCENARIOS, LEARNED_METHODS
from thesis.baselines._mining_modes import (
    MINING_MODE_SUFFIX,
    active_mining_mode,
    mining_attribute_config,
)
from thesis.baselines._results import results_exist, save_baseline_results
from thesis.baselines._sampling import (
    class_weighted_pool,
    random_undersample_pool,
)
from thesis.configs import load_scenarios
from thesis.encoders.symbolic import SymbolicFeatureEncoder
from thesis.features.schema_builder import build_symbolic_feature_schema
from thesis.mining.atemporal.contrast_tree.attribute_mining_job import (
    run_alert_group_attribute_mining_job,
)
from thesis.paths import CACHE_DIR
from thesis.pipeline.pipeline import save_alert_groups_json

FEATURE_COLS = ["hour_of_day", "n_alerts", "n_sigs", "n_hosts", "n_shorts"]
N_SEEDS = 5  # same seed count as ait_ads_rf.py

# The mined feature matrix is fit with three tabular classifiers. The RF keeps
# the name ait_ads_mining_<run_tag> and the others get a model suffix. The
# base schema has no -1 sentinel, so LogReg only needs a StandardScaler, and
# the mined binary columns pass through.
MINING_MODELS = {
    "rf": "RandomForestClassifier(n_estimators=100)",
    "logreg": "StandardScaler + LogisticRegression",
    "xgboost": "XGBClassifier(n_estimators=100)",
}


def build_classifier(model: str, seed: int, extra_kwargs: dict):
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


def _result_name(model: str, run_tag: str) -> str:
    return (
        f"ait_ads_mining_{run_tag}{MODE_SUFFIX}"
        if model == "rf"
        else f"ait_ads_mining_{model}_{run_tag}{MODE_SUFFIX}"
    )


def run_scenario(scenario: str, grouping_method: str) -> None:
    run_tag = f"{grouping_method}_{scenario}"
    result_names = {m: _result_name(m, run_tag) for m in MINING_MODELS}
    print(
        f"\n{'=' * 70}\n  SCENARIO: {scenario} / GROUPING: {grouping_method}\n{'=' * 70}"
    )
    if not FORCE and all(results_exist(n) for n in result_names.values()):
        print(
            f"  [skip] {run_tag}: all mining-model results already exist "
            "(set AIT_ADS_FORCE=1 to re-run)."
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
    if train["Label"].nunique() < 2 or test["Label"].nunique() < 2:
        print(f"  [skip] {run_tag}: single-class train or test split.")
        return

    important = train[train["Label"] == 1]
    if len(important) == 0:
        print(f"  [skip] {run_tag}: no positive (attack) rows in train split.")
        return

    # train.index equals row positions and train_groups is aligned with train, so
    # pool.index gives positions into symbolic_train_df.
    assert list(train.index) == list(range(len(train)))

    train_alert_groups_path = (
        CACHE_DIR
        / scenario
        / "groups"
        / grouping_method
        / "mining"
        / "train_alert_groups.json"
    )
    train_alert_groups_path.parent.mkdir(parents=True, exist_ok=True)
    save_alert_groups_json(train_groups, train_alert_groups_path)

    print(f"  Mining attribute schema on {run_tag} train split ({MINING_MODE} mode)...")
    mining_result = run_alert_group_attribute_mining_job(
        alert_groups_path=train_alert_groups_path,
        scenario_name=scenario,
        run_name=f"ait_ads_mining_{run_tag}{MODE_SUFFIX}",
        config=mining_attribute_config(MINING_MODE),
    )
    print(f"    Mined {len(mining_result.predicates)} predicates from train split.")

    symbolic_schema = build_symbolic_feature_schema(
        df=mining_result.mined_df,
        source_label="attack",
        schema_name=f"ait_ads_mining_symbolic_{run_tag}",
        schema_version="0.1.0",
        predicates=mining_result.predicates,
    )
    print(f"    Built {len(symbolic_schema.features)} symbolic features.")

    encoder = SymbolicFeatureEncoder(feature_schema=symbolic_schema)
    symbolic_train_df = encoder.transform(train_groups)
    symbolic_test_df = encoder.transform(test_groups)

    X_test = pd.concat(
        [
            test[FEATURE_COLS].reset_index(drop=True),
            symbolic_test_df.reset_index(drop=True),
        ],
        axis=1,
    ).values
    y_test = test["Label"].values

    pool_builders = {
        "random": lambda seed: random_undersample_pool(train, important, seed),
        "class_weighted": lambda seed: class_weighted_pool(train, seed=seed),
    }

    # One mining pass feeds all three classifiers, so X_train and X_test are built
    # once.
    for model, model_desc in MINING_MODELS.items():
        result_name = result_names[model]
        if not FORCE and results_exist(result_name):
            print(f"\n  [skip] {result_name}.json already exists.")
            continue

        results: dict[str, list[dict[str, float]]] = {
            name: [] for name in pool_builders
        }

        for condition, build_pool in pool_builders.items():
            print(f"\n=== {run_tag} / {model} / {condition} (base schema + mining) ===")
            for seed in range(N_SEEDS):
                pool, extra_kwargs = build_pool(seed)
                X_tr = np.hstack(
                    [
                        pool[FEATURE_COLS].values,
                        symbolic_train_df.iloc[pool.index].values,
                    ]
                )
                y_tr = pool["Label"].values

                clf = build_classifier(model, seed, extra_kwargs)
                clf.fit(X_tr, y_tr)
                y_pred = clf.predict(X_test)

                p = precision_score(y_test, y_pred, zero_division=0)
                r = recall_score(y_test, y_pred, zero_division=0)
                f = f1_score(y_test, y_pred, zero_division=0)
                results[condition].append({"precision": p, "recall": r, "f1": f})
                print(f"  seed={seed}: P={p:.3f} R={r:.3f} F1={f:.3f}")

            avg = pd.DataFrame(results[condition]).mean()
            print(
                f"  AVERAGE: P={avg.precision:.3f} R={avg.recall:.3f} F1={avg.f1:.3f}"
            )

        save_baseline_results(
            name=result_name,
            description=(
                f"AIT-ADS scenario '{scenario}' grouped with '{grouping_method}': "
                "5-column base schema + attribute-mined symbolic features "
                f"(contrast-set + decision-tree rules, {MINING_MODE} mode, mined "
                f"on the same train split), {model_desc}, random + class-weighted "
                "training-pool conditions (no 'guided' -- CSCAS-only), evaluated "
                "on the scenario's full test split"
            ),
            results=results,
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

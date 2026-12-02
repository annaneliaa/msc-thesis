"""Second anomaly-detector family next to cscas_anomaly.py. An IsolationForest
(model_factory "iforest") is fit on benign rows of the same base schema,
split and shared eval subsample. This isolates the detector choice the same
way cscas_logreg.py and cscas_xgboost.py do for classifiers.

The model is tree based and scale invariant, so it is not wrapped in a
StandardScaler pipeline. There are no pool conditions because the fit is
benign-only. Tree bootstrapping is stochastic, so the 5-seed protocol is
used and the seed mean and per-seed breakdown are reported.

Scoring is the same as cscas_anomaly.py.
  scores = -model.decision_function(X_test)  (higher means more anomalous)
  y_pred = (model.predict(X_test) == -1)     (1 means attack)

Run from src/thesis/baselines with python cscas_anomaly_iforest.py. The
data path is relative to the working directory.
"""

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from thesis.baselines._cscas_schema import (
    SCHEMAS_ANOMALY,
    active_schema,
    cscas_feature_cols,
    grid_outputs_done,
    result_name,
    schema_blurb,
)
from thesis.baselines._results import save_anomaly_results
from thesis.baselines._sampling import get_cscas_eval_subsample
from thesis.training.workload import (
    average_workload_at_recall,
    compute_workload_at_recall,
)

print("Using device: cpu")

# 1) Load and sort dataset

df = pd.read_csv("../../../data/cscas/dataset-labeled-anon-ip.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# 2) Verify dataset against papers numbers
assert len(df) == 1_395_324, f"got {len(df)}"
assert df["Label"].sum() == 20_952, f"got {df['Label'].sum()}"
assert df["SCAS"].sum() == 72_672, f"got {df['SCAS'].sum()}"

# 3) Split into train and test sets based on timestamp
split_time = pd.Timestamp("2022-01-26 06:23:21+02:00")

train = df[df["Timestamp"] <= split_time].copy()
test = df[df["Timestamp"] > split_time].copy()

assert len(train) == 139_532, f"got {len(train)}"
assert len(test) == 1_255_792, f"got {len(test)}"
assert train["Label"].sum() == 1_765, f"got {train['Label'].sum()}"
assert test["Label"].sum() == 19_187, f"got {test['Label'].sum()}"

# 4) Feature schema. CSCAS_SCHEMA picks "base" (5 cols), "full_noscas" (40
# cols) or "full_scas" (41 cols). Keeping SCAS is circular for a one-class
# detector, so full_scas is only a diagnostic. IsolationForest is scale
# invariant, so there is no sentinel imputation. See _cscas_schema.py.
SCHEMA = active_schema(SCHEMAS_ANOMALY)
FEATURE_COLS = cscas_feature_cols(df, schema=SCHEMA)
print(f"Schema: {SCHEMA} -- {len(FEATURE_COLS)} feature columns")
print(FEATURE_COLS)

if grid_outputs_done(["cscas_anomaly_iforest"], SCHEMA):
    print(
        f"[skip] cscas_anomaly_iforest {SCHEMA} outputs already exist (CSCAS_FORCE=1 to re-run)."
    )
    raise SystemExit(0)

# 5) Benign-only training data, with no pool conditions.
train_benign = train[train["Label"] == 0]
print(f"Training on {len(train_benign)} benign-only rows (natural count)")

# 6) Eval sets for both test-set cells.
eval_df = get_cscas_eval_subsample(test)
EVAL_FRAMES = {"subsample": eval_df, "fulltest": test}
X_train = train_benign[FEATURE_COLS].values
print(
    f"Evaluating on: subsample ({len(eval_df)} rows, {int(eval_df['Label'].sum())} pos)"
    f"  +  full test ({len(test)} rows, {int(test['Label'].sum())} pos)"
)

# 7) Fit and score over 5 seeds on identical benign rows. Each fitted model is
# scored on both eval sets and the tuned operating point is averaged over
# seeds before saving.
for ek, frame in EVAL_FRAMES.items():
    X_ev = frame[FEATURE_COLS].values
    y_ev = frame["Label"].values

    seed_metrics: list[dict[str, float]] = []
    seed_workloads: list[dict] = []
    for seed in range(5):
        model = IsolationForest(
            n_estimators=100, contamination=0.05, random_state=seed, n_jobs=-1
        )
        model.fit(X_train)

        scores = -model.decision_function(X_ev)  # higher = more anomalous
        y_pred = (model.predict(X_ev) == -1).astype(int)  # 1 = anomaly = attack

        m = {
            "auc": roc_auc_score(y_ev, scores),
            "precision": precision_score(y_ev, y_pred, zero_division=0),
            "recall": recall_score(y_ev, y_pred, zero_division=0),
            "f1": f1_score(y_ev, y_pred, zero_division=0),
        }
        seed_metrics.append(m)
        seed_workloads.append(compute_workload_at_recall(y_ev, scores))
        print(
            f"  [{ek}] seed={seed}: AUC={m['auc']:.3f} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f}"
        )

    workload = average_workload_at_recall(seed_workloads)
    avg = pd.DataFrame(seed_metrics).mean()
    print(f"\n=== cscas_anomaly_iforest [{SCHEMA} / {ek}] (mean of 5 seeds) ===")
    print(
        f"AUC={avg.auc:.3f} P={avg.precision:.3f} R={avg.recall:.3f} F1={avg.f1:.3f}  (default cut)"
    )
    if workload.get("0.90"):
        w = workload["0.90"]
        print(
            f"  @recall>=0.90: P={w['precision']:.3f} FP={w['fp']:.0f} "
            f"workload_reduction={w['workload_reduction']:.3f}"
        )

    save_anomaly_results(
        name=result_name("cscas_anomaly_iforest", SCHEMA, ek),
        description=(
            "IsolationForest(n_estimators=100, contamination=0.05) fit on "
            f"benign-only rows of the {schema_blurb(SCHEMA, len(FEATURE_COLS))}, "
            "evaluated on the "
            f"{'shared 20k eval subsample' if ek == 'subsample' else 'full 1.26M-row test set'}. "
            "No attack rows used in training. Mean over 5 seeds "
            "(random_state=0..4). precision/recall/f1 at the default "
            "contamination=0.05 cut; workload_at_recall is the tuned-threshold "
            "view (seed-averaged)."
        ),
        seeds=seed_metrics,
        workload=workload,
    )

"""IsolationForest variant of cscas_mining_anomaly.py. The 5-feature reduced base
schema is extended with symbolic features mined from the train split (contrast
sets and decision-tree rules) and fit as a one-class IsolationForest on benign
rows. The model is not wrapped in a StandardScaler.

Mining uses the full train split because attack rows are needed to find
contrast predicates. Only the model fit is benign-only. It shares the train
split, LEAKY_ATTRIBUTE_FIELDS exclusion, in-memory schema and cache namespace
with cscas_mining_anomaly.py, so mined predicates are shared. There are no
pool conditions or seeds (random_state=42 in model_factory.py).

Scoring is as in cscas_anomaly.py.
  scores = -model.decision_function(X_test)  (higher means more anomalous)
  y_pred = (model.predict(X_test) == -1)     (1 means attack)

CSCAS_MINING_MODE selects the mining tree. "single_tree" (default) uses the
AttributeMiningConfig defaults and keeps all mined patterns. "two_tree" uses
mining_attribute_config_anomaly (see _mining_modes.py) and calls
discard_attack_patterns() before the schema is built, so the training matrix
carries no attack-derived information. Its results get a "_twotree" suffix.

Run from src/thesis/baselines with python
cscas_mining_anomaly_iforest.py, optionally with CSCAS_MINING_MODE=two_tree.
The data path is relative to the working directory.
"""

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from thesis.baselines._cscas_schema import (
    MINING_MODE_SUFFIX,
    SCHEMAS_ANOMALY,
    active_mining_mode,
    active_schema,
    cscas_feature_cols,
    discard_attack_patterns,
    grid_outputs_done,
    mining_attribute_config_anomaly,
    result_name,
    schema_blurb,
)
from thesis.baselines._results import save_anomaly_results
from thesis.baselines._sampling import get_cscas_eval_subsample
from thesis.encoders.symbolic import SymbolicFeatureEncoder
from thesis.features.schema_builder import build_symbolic_feature_schema
from thesis.mining.common.attribute_features import default_leaky_attribute_fields
from thesis.mining.atemporal.contrast_tree.attribute_mining_job import (
    run_alert_group_attribute_mining_job,
)
from thesis.paths import CACHE_DIR
from thesis.pipeline.pipeline import (
    rows_to_cscas_alert_groups,
    save_alert_groups_json,
)
from thesis.training.workload import (
    average_workload_at_recall,
    compute_workload_at_recall,
)

print("Using device: cpu")

# 1) Load and sort the dataset.

df = pd.read_csv("../../../data/cscas/dataset-labeled-anon-ip.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# 2) Verify the dataset against the paper's numbers.
assert len(df) == 1_395_324, f"got {len(df)}"
assert df["Label"].sum() == 20_952, f"got {df['Label'].sum()}"
assert df["SCAS"].sum() == 72_672, f"got {df['SCAS'].sum()}"

# 3) Split by timestamp, as in cscas_mining.py and cscas_base.py.
split_time = pd.Timestamp("2022-01-26 06:23:21+02:00")

train = df[df["Timestamp"] <= split_time].copy()
test = df[df["Timestamp"] > split_time].copy()

assert len(train) == 139_532, f"got {len(train)}"
assert len(test) == 1_255_792, f"got {len(test)}"
assert train["Label"].sum() == 1_765, f"got {train['Label'].sum()}"
assert test["Label"].sum() == 19_187, f"got {test['Label'].sum()}"

# The train index is an unbroken 0-based prefix of df, so its labels equal row
# positions. train_benign.index gives positions into symbolic_train_df.
assert list(train.index) == list(range(len(train)))

# 4) Feature schema. CSCAS_SCHEMA picks "base" (5 columns), "full_noscas" (40)
# or "full_scas" (41). IsolationForest is tree-based, so there is no sentinel
# imputation. Mined features are added on top.
SCHEMA = active_schema(SCHEMAS_ANOMALY)
FEATURE_COLS = cscas_feature_cols(df, schema=SCHEMA)
print(
    f"Base schema: {SCHEMA} -- {len(FEATURE_COLS)} feature columns (+ mined symbolic)"
)
print(FEATURE_COLS)

# 4c) Mining tree mode. CSCAS_MINING_MODE picks "single_tree" (default) or
# "two_tree", which writes "_twotree"-suffixed result files.
MINING_MODE = active_mining_mode()
MODE_SUFFIX = MINING_MODE_SUFFIX[MINING_MODE]
print(f"Mining tree mode: {MINING_MODE}")

# 4d) Skip early if both result files for this schema already exist.
STEM = f"cscas_mining_anomaly_iforest{MODE_SUFFIX}"
NEEDED = {ek: result_name(STEM, SCHEMA, ek) for ek in ("subsample", "fulltest")}
if grid_outputs_done([STEM], SCHEMA):
    print(f"[skip] {list(NEEDED.values())} already exist (CSCAS_FORCE=1 to re-run).")
    raise SystemExit(0)

# 5) Eval sets. Both cells of the test-set axis.
eval_df = get_cscas_eval_subsample(test)
EVAL_FRAMES = {"subsample": eval_df, "fulltest": test}
print(
    f"Evaluating on: subsample ({len(eval_df)} rows, {int(eval_df['Label'].sum())} pos)"
    f"  +  full test ({len(test)} rows, {int(test['Label'].sum())} pos)"
)

# 6) Build AlertGroups for train and eval with the parser cscas_mining.py uses.
# The full-test parse and encode is the slow step.
print("Building AlertGroups for train/eval splits...")
train_groups = rows_to_cscas_alert_groups(train.to_dict("records"))
eval_groups = {
    ek: rows_to_cscas_alert_groups(frame.to_dict("records"))
    for ek, frame in EVAL_FRAMES.items()
}
assert len(train_groups) == len(train), "row parsing dropped rows -- alignment broken"
for ek, groups in eval_groups.items():
    assert len(groups) == len(EVAL_FRAMES[ek]), f"row parsing dropped {ek} rows"

train_alert_groups_path = (
    CACHE_DIR
    / "cscas"
    / "groups"
    / "cscas_pregrouped_baseline_mining_anomaly"
    / "alert_groups"
    / "train_alert_groups.json"
)
train_alert_groups_path.parent.mkdir(parents=True, exist_ok=True)
save_alert_groups_json(train_groups, train_alert_groups_path)

# 7) Mine symbolic features on the full train split, since attack rows are
# needed to find contrast predicates. SCAS and the Similarity-derived fields
# are excluded. The run name, config and exclusions match
# cscas_mining_anomaly.py, so mined predicates are cache-shared.
LEAKY_ATTRIBUTE_FIELDS = default_leaky_attribute_fields("cscas")

print(f"Mining attribute schema on train split ({MINING_MODE} mode)...")
mining_result = run_alert_group_attribute_mining_job(
    alert_groups_path=train_alert_groups_path,
    scenario_name="cscas",
    run_name=f"cscas_baseline_mining_anomaly{MODE_SUFFIX}",
    config=mining_attribute_config_anomaly(MINING_MODE),
    exclude_fields=LEAKY_ATTRIBUTE_FIELDS,
)
print(f"  Mined {len(mining_result.predicates)} predicates from train split.")

# 7b) In two_tree mode, discard every attack-leaning mined pattern before the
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
    schema_name="cscas_mining_anomaly_symbolic",
    schema_version="0.1.0",
    predicates=mined_predicates,
)
print(f"  Built {len(symbolic_schema.features)} symbolic features.")

encoder = SymbolicFeatureEncoder(feature_schema=symbolic_schema)
symbolic_train_df = encoder.transform(train_groups)
symbolic_eval_df = {ek: encoder.transform(groups) for ek, groups in eval_groups.items()}

# 8) Benign-only training data, with no pool conditions.
train_benign = train[train["Label"] == 0]
print(f"Training on {len(train_benign)} benign-only rows (natural count)")


def _matrix(base_frame, symbolic_df):
    return pd.concat(
        [
            base_frame[FEATURE_COLS].reset_index(drop=True),
            symbolic_df.reset_index(drop=True),
        ],
        axis=1,
    ).values


# train_benign.index gives positions into symbolic_train_df.
X_train = _matrix(train_benign, symbolic_train_df.iloc[train_benign.index])

# 9) Fit and score with 5 seeds, IsolationForest(random_state=seed), on the same
# benign training rows each time. Each model is scored on both eval sets, and
# the tuned-operating-point view is averaged over seeds before saving.
for ek, frame in EVAL_FRAMES.items():
    X_ev = _matrix(frame, symbolic_eval_df[ek])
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
    print(f"\n=== cscas_mining_anomaly_iforest [{SCHEMA} / {ek}] (mean of 5 seeds) ===")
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
        name=NEEDED[ek],
        description=(
            "IsolationForest(n_estimators=100, contamination=0.05) fit on "
            f"benign-only rows of the {schema_blurb(SCHEMA, len(FEATURE_COLS))} + "
            f"attribute-mined symbolic features ({MINING_MODE} mode, mined on "
            "the same train split as cscas_mining"
            + (
                ", attack-leaning mined patterns discarded before schema-building"
                if MINING_MODE == "two_tree"
                else ""
            )
            + "; SCAS/Similarity-derived "
            "fields excluded from mining), evaluated on the "
            f"{'shared 20k eval subsample' if ek == 'subsample' else 'full 1.26M-row test set'}. "
            "No attack rows used in training. Mean over 5 seeds "
            "(random_state=0..4). precision/recall/f1 at the default "
            "contamination=0.05 cut; workload_at_recall is the tuned-threshold "
            "view (seed-averaged)."
        ),
        seeds=seed_metrics,
        workload=workload,
    )

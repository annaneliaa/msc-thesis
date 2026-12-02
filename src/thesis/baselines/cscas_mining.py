"""Mining baseline on CSCAS. It uses the setup of cscas_base.py (split, pool
sampling, seeds, eval set) and extends the 5-feature base schema with
symbolic features mined from the same train split by the attribute-mining
pipeline (contrast sets and decision-tree rules).

The mined matrix is fit with three classifiers, RF (saved as cscas_mining),
LogReg and XGBoost. LogReg uses the median imputation and StandardScaler of
cscas_logreg.py. A model is skipped if its result JSON exists, and
CSCAS_FORCE=1 recomputes it.

Mining excludes SCAS and every Similarity-derived field, as cscas_base.py
does, because a deployment cannot compute them for a fresh alert. The schema
is built in memory and does not touch the on-disk schema registry.

CSCAS_MINING_MODE selects the tree. "single_tree" is the default. "two_tree"
adds a deeper attack-facing tree (see _mining_modes.py) and writes
"_twotree"-suffixed files, so single-tree results are never overwritten.

Run from src/thesis/baselines with python cscas_mining.py, because the
data path is relative to the working directory.
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from thesis.baselines._cscas_schema import (
    MINING_MODE_SUFFIX,
    SCHEMAS_CLASSIFIER,
    active_mining_mode,
    active_schema,
    cscas_feature_cols,
    grid_outputs_done,
    mining_attribute_config,
    result_name,
    schema_blurb,
    sentinel_imputer,
)
from thesis.baselines._results import results_exist, save_baseline_results
from thesis.baselines._sampling import (
    class_weighted_pool,
    get_cscas_eval_subsample,
    guided_by_cscas_pool,
    random_undersample_pool,
)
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

print("Using device: cpu")

# 1) Load and sort the dataset.

df = pd.read_csv("../../../data/cscas/dataset-labeled-anon-ip.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# 2) Verify the dataset against the paper's numbers.
assert len(df) == 1_395_324, f"got {len(df)}"
assert df["Label"].sum() == 20_952, f"got {df['Label'].sum()}"
assert df["SCAS"].sum() == 72_672, f"got {df['SCAS'].sum()}"

# 3) Split by timestamp, as in cscas_base.py, so the baselines are comparable.
split_time = pd.Timestamp("2022-01-26 06:23:21+02:00")

train = df[df["Timestamp"] <= split_time].copy()
test = df[df["Timestamp"] > split_time].copy()

assert len(train) == 139_532, f"got {len(train)}"
assert len(test) == 1_255_792, f"got {len(test)}"
assert train["Label"].sum() == 1_765, f"got {train['Label'].sum()}"
assert test["Label"].sum() == 19_187, f"got {test['Label'].sum()}"

# The train index is an unbroken 0-based prefix of df, so its labels equal row
# positions. The pool to symbolic feature alignment below relies on this.
assert list(train.index) == list(range(len(train)))

# 4) Base feature schema. CSCAS_SCHEMA picks "base" (5 columns) or "full" (the
# paper's 42). Mined features are added on top. See _cscas_schema.py.
SCHEMA = active_schema(SCHEMAS_CLASSIFIER)
FEATURE_COLS = cscas_feature_cols(df, schema=SCHEMA)
print(
    f"Base schema: {SCHEMA} -- {len(FEATURE_COLS)} feature columns (+ mined symbolic)"
)
print(FEATURE_COLS)

# 4b) Mining tree mode. CSCAS_MINING_MODE picks "single_tree" (default) or
# "two_tree", which writes "_twotree"-suffixed result files.
MINING_MODE = active_mining_mode()
MODE_SUFFIX = MINING_MODE_SUFFIX[MINING_MODE]
print(f"Mining tree mode: {MINING_MODE}")

# Skip a model whose result file exists (CSCAS_FORCE=1 recomputes). If every
# model and eval set is done, exit before the slow mining pass.
FORCE = os.environ.get("CSCAS_FORCE", "0") == "1"
_MINING_STEMS = [
    f"cscas_mining{MODE_SUFFIX}",
    f"cscas_mining_logreg{MODE_SUFFIX}",
    f"cscas_mining_xgboost{MODE_SUFFIX}",
]
if grid_outputs_done(_MINING_STEMS, SCHEMA):
    print(
        f"[skip] all cscas_mining {SCHEMA} ({MINING_MODE}) outputs already exist "
        "(CSCAS_FORCE=1 to re-run)."
    )
    raise SystemExit(0)

# 5) Verify the training pools against Table IV.
important = train[train["Label"] == 1]
irr_inliers = train[(train["Label"] == 0) & (train["SCAS"] == 0)]
irr_outliers = train[(train["Label"] == 0) & (train["SCAS"] == 1)]

assert len(important) == 1_765, f"got {len(important)}"
assert len(irr_inliers) == 133_614, f"got {len(irr_inliers)}"
assert len(irr_outliers) == 4_153, f"got {len(irr_outliers)}"

# 6) Prepare both eval sets. The subsample is the shared frozen 20k rows and
# the full test set is the paper protocol.
eval_df = get_cscas_eval_subsample(test)
EVAL_FRAMES = {"subsample": eval_df, "fulltest": test}
print(
    f"Evaluating on: subsample ({len(eval_df)} rows, {int(eval_df['Label'].sum())} pos)"
    f"  +  full test ({len(test)} rows, {int(test['Label'].sum())} pos)"
)

# 7) Build AlertGroups for train and eval with the same per-row parser that
# ingest_cscas_scenario() uses. Parsing and encoding the full test set is the
# slow step.
print("Building AlertGroups for train/eval splits...")
train_groups = rows_to_cscas_alert_groups(train.to_dict("records"))
eval_groups = {
    ek: rows_to_cscas_alert_groups(frame.to_dict("records"))
    for ek, frame in EVAL_FRAMES.items()
}
assert len(train_groups) == len(train), "row parsing dropped rows -- alignment broken"
for ek, groups in eval_groups.items():
    assert len(groups) == len(EVAL_FRAMES[ek]), f"row parsing dropped {ek} rows"

# 8) Write train_groups to JSON, since the mining job takes a file path.
train_alert_groups_path = (
    CACHE_DIR
    / "cscas"
    / "groups"
    / "cscas_pregrouped_baseline_mining"
    / "alert_groups"
    / "train_alert_groups.json"
)
train_alert_groups_path.parent.mkdir(parents=True, exist_ok=True)
save_alert_groups_json(train_groups, train_alert_groups_path)

# 9) Mine symbolic features on the train split, excluding the SCAS and
# Similarity-derived fields. The exclusion set is shared with
# mine_or_reuse_attribute_schema.
LEAKY_ATTRIBUTE_FIELDS = default_leaky_attribute_fields("cscas")

print(f"Mining attribute schema on train split ({MINING_MODE} mode)...")
mining_result = run_alert_group_attribute_mining_job(
    alert_groups_path=train_alert_groups_path,
    scenario_name="cscas",
    run_name=f"cscas_baseline_mining{MODE_SUFFIX}",
    config=mining_attribute_config(MINING_MODE),
    exclude_fields=LEAKY_ATTRIBUTE_FIELDS,
)
print(f"  Mined {len(mining_result.predicates)} predicates from train split.")

# 10) Build an in-memory symbolic schema, with no registry writes, and encode
# train and eval AlertGroups with it.
symbolic_schema = build_symbolic_feature_schema(
    df=mining_result.mined_df,
    source_label="attack",
    schema_name="cscas_mining_symbolic",
    schema_version="0.1.0",
    predicates=mining_result.predicates,
)
print(f"  Built {len(symbolic_schema.features)} symbolic features.")

encoder = SymbolicFeatureEncoder(feature_schema=symbolic_schema)
symbolic_train_df = encoder.transform(train_groups)
symbolic_eval_df = {ek: encoder.transform(groups) for ek, groups in eval_groups.items()}

# 11) Training pools (same 3 conditions as cscas_base.py) and per-model builders.
POOL_BUILDERS = {
    "random": lambda seed: random_undersample_pool(train, important, seed),
    "class_weighted": lambda seed: class_weighted_pool(train, seed=seed),
    "guided": lambda seed: guided_by_cscas_pool(train, important, seed),
}


def build_matrix(base_df: pd.DataFrame, symbolic_df: pd.DataFrame) -> np.ndarray:
    """Return base_df rows aligned by position with symbolic_df rows. LogReg
    handles the -1 sentinel in its own pipeline, and the binary mined columns
    pass through unchanged.
    """
    return pd.concat(
        [
            base_df[FEATURE_COLS].reset_index(drop=True),
            symbolic_df.reset_index(drop=True),
        ],
        axis=1,
    ).values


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
            ("impute", sentinel_imputer()),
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


# 12) Fit each classifier on the mined matrix. The RF keeps the name
# cscas_mining, the others get a model suffix, and two_tree results get a
# "_twotree" suffix. Existing results are skipped unless CSCAS_FORCE=1.
MODELS = {
    "rf": (f"cscas_mining{MODE_SUFFIX}", "RandomForestClassifier(n_estimators=100)"),
    "logreg": (
        f"cscas_mining_logreg{MODE_SUFFIX}",
        "median-imputed -1 sentinel + StandardScaler + LogisticRegression",
    ),
    "xgboost": (
        f"cscas_mining_xgboost{MODE_SUFFIX}",
        "XGBClassifier(n_estimators=100)",
    ),
}

for model, (stem, model_desc) in MODELS.items():
    needed = {ek: result_name(stem, SCHEMA, ek) for ek in EVAL_FRAMES}
    if not FORCE and all(results_exist(n) for n in needed.values()):
        print(
            f"\n[skip] {model}: {list(needed.values())} already exist "
            "(set CSCAS_FORCE=1 to re-run)."
        )
        continue

    X_ev = {
        ek: build_matrix(EVAL_FRAMES[ek], symbolic_eval_df[ek]) for ek in EVAL_FRAMES
    }
    y_ev = {ek: EVAL_FRAMES[ek]["Label"].values for ek in EVAL_FRAMES}
    # results[eval_set][condition] is a list of per-seed metric dicts
    results: dict[str, dict[str, list[dict[str, float]]]] = {
        ek: {name: [] for name in POOL_BUILDERS} for ek in EVAL_FRAMES
    }

    for condition, build_pool in POOL_BUILDERS.items():
        print(f"\n=== {model} / {condition} ({SCHEMA} schema + mining) ===")

        for seed in range(5):
            pool, extra_kwargs = build_pool(seed)

            # pool.index gives positions into symbolic_train_df (see step 3).
            X_tr = build_matrix(pool, symbolic_train_df.iloc[pool.index])
            y_tr = pool["Label"].values

            clf = build_classifier(model, seed, extra_kwargs)
            clf.fit(X_tr, y_tr)

            row = []
            for ek in EVAL_FRAMES:
                y_pred = clf.predict(X_ev[ek])
                m = {
                    "precision": precision_score(y_ev[ek], y_pred),
                    "recall": recall_score(y_ev[ek], y_pred),
                    "f1": f1_score(y_ev[ek], y_pred),
                }
                results[ek][condition].append(m)
                row.append(f"{ek} F1={m['f1']:.3f}")
            print(f"  seed={seed}: " + "  |  ".join(row))

        for ek in EVAL_FRAMES:
            avg = pd.DataFrame(results[ek][condition]).mean()
            print(
                f"  AVERAGE [{ek}]: P={avg.precision:.3f} R={avg.recall:.3f} F1={avg.f1:.3f}"
            )

    for ek in EVAL_FRAMES:
        save_baseline_results(
            name=needed[ek],
            description=(
                f"{schema_blurb(SCHEMA, len(FEATURE_COLS))} + attribute-mined "
                f"symbolic features (contrast-set + decision-tree rules, {MINING_MODE} "
                "mode, mined on the same train split as cscas_base; SCAS/"
                f"Similarity-derived fields excluded from mining), {model_desc}, "
                "evaluated on the "
                f"{'shared 20k eval subsample' if ek == 'subsample' else 'full 1.26M-row test set'}"
            ),
            results=results[ek],
        )

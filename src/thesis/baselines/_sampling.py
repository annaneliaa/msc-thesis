"""Training-pool construction shared by the trainable CSCAS baselines, plus the
frozen evaluation subsample every CSCAS baseline scores on.

There are three pool strategies. random_undersample_pool is naive
undersampling of the majority class. guided_by_cscas_pool uses the SCAS
inlier/outlier split and is CSCAS only. class_weighted_pool keeps the natural
ratio and returns class-imbalance kwargs for sklearn and XGBoost.

All three return (pool, extra_kwargs) so callers can loop over conditions
with one call pattern.
"""

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from thesis.baselines._results import RESULTS_DIR


def random_undersample_pool(
    train: pd.DataFrame,
    important: pd.DataFrame,
    seed: int,
    label_col: str = "Label",
) -> tuple[pd.DataFrame, dict]:
    """Baseline 1, random undersampling.

    The majority class is sampled down to the size of the minority class. Some
    AIT-ADS grouping methods make the label==1 class the majority, so the
    majority is not always label==0. All minority rows are kept.
    """
    irrelevant = train[train[label_col] == 0]
    if len(irrelevant) >= len(important):
        irr_sample = irrelevant.sample(n=len(important), random_state=seed)
        return pd.concat([important, irr_sample]), {}
    important_sample = important.sample(n=len(irrelevant), random_state=seed)
    return pd.concat([important_sample, irrelevant]), {}


def guided_by_cscas_pool(
    train: pd.DataFrame,
    important: pd.DataFrame,
    seed: int,
    label_col: str = "Label",
    scas_col: str = "SCAS",
) -> tuple[pd.DataFrame, dict]:
    """Baseline 2, guided by CSCAS (Imbalanced-0.5).

    Takes len(important) // 2 SCAS inliers and the rest as outliers. CSCAS only.
    """
    irr_inliers = train[(train[label_col] == 0) & (train[scas_col] == 0)]
    irr_outliers = train[(train[label_col] == 0) & (train[scas_col] == 1)]

    n_inliers = len(important) // 2
    n_outliers = len(important) - n_inliers

    irr_inl_sample = irr_inliers.sample(n=n_inliers, random_state=seed)
    irr_out_sample = irr_outliers.sample(n=n_outliers, random_state=seed)
    return pd.concat([important, irr_inl_sample, irr_out_sample]), {}


def class_weighted_pool(
    train: pd.DataFrame,
    label_col: str = "Label",
    cap: int | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Natural-ratio pool with no undersampling.

    Returns the train pool plus class-imbalance kwargs (class_weight="balanced"
    for sklearn, scale_pos_weight for XGBoost). If cap is given, rows are
    sampled with stratified proportional capping so the natural ratio is kept.
    """
    n_positive = int((train[label_col] == 1).sum())
    n_negative = int((train[label_col] == 0).sum())
    extra_kwargs = {
        "class_weight": "balanced",
        "scale_pos_weight": n_negative / n_positive,
    }

    if cap is None or cap >= len(train):
        return train, extra_kwargs

    pool, _ = train_test_split(
        train,
        train_size=cap,
        stratify=train[label_col],
        random_state=seed,
    )
    return pool, extra_kwargs


EVAL_SUBSAMPLE_PATH = RESULTS_DIR / "cscas_eval_subsample.json"
EVAL_SUBSAMPLE_SEED = 0
EVAL_SUBSAMPLE_SIZE = 20_000


def get_cscas_eval_subsample(
    test: pd.DataFrame,
    label_col: str = "Label",
    n: int = EVAL_SUBSAMPLE_SIZE,
    seed: int = EVAL_SUBSAMPLE_SEED,
) -> pd.DataFrame:
    """Frozen stratified subsample of the CSCAS test set, shared by all baselines.

    It is built once with a fixed seed and its row index labels are saved to
    disk. Later calls load the same rows. The labels are only stable if test is
    rebuilt with the usual recipe (read_csv, parse Timestamp, sort, reset_index,
    chronological split).
    """
    if EVAL_SUBSAMPLE_PATH.exists():
        indices = json.loads(EVAL_SUBSAMPLE_PATH.read_text(encoding="utf-8"))
        return test.loc[indices]

    subsample, _ = train_test_split(
        test,
        train_size=n,
        stratify=test[label_col],
        random_state=seed,
    )
    indices = sorted(subsample.index.tolist())

    RESULTS_DIR.mkdir(exist_ok=True)
    EVAL_SUBSAMPLE_PATH.write_text(json.dumps(indices, indent=2), encoding="utf-8")

    return test.loc[indices]

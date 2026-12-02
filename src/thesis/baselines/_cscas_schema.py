"""Shared feature schema and eval-set selection for the CSCAS baseline grid.

Each baseline is placed on two axes. The schema axis picks which CSV columns
become features (see SCHEMAS). The eval axis is either "subsample", the
shared frozen 20k stratified subsample, or "fulltest", all 1.26M test rows,
which is the protocol cscas.py uses.

The schema is chosen per process with the CSCAS_SCHEMA environment variable.
Each script sweeps the eval axis itself and writes both result files.

Result files are named <stem><schema suffix><eval suffix>.json, for example
cscas_logreg (base, subsample), cscas_logreg_fulltest and
cscas_logreg_fullfeat. The RF replication pair (cscas.py and cscas_base.py)
keeps its legacy names.
"""

from __future__ import annotations

import os

import pandas as pd

from thesis.baselines._mining_modes import (  # noqa: F401
    MINING_MODE_SUFFIX,
    MINING_MODES,
    discard_attack_patterns,
    mining_attribute_config,
    mining_attribute_config_anomaly,
)
from thesis.baselines._mining_modes import (
    active_mining_mode as _active_mining_mode,
)

# Columns no CSCAS baseline uses as features. These are the split key, the raw
# signature string, the label and the two anonymised IPs.
_PAPER_DROP = ["Timestamp", "SignatureText", "Label", "ExtIP", "IntIP"]

# SignatureID is a nominal identifier, so every schema except "full" drops it.
_NOMINAL_ID = "SignatureID"
# SCAS is CSCAS's own offline outlier flag.
_OUTLIER_FLAG = "SCAS"

# Maps each schema to a label and a result-name suffix.
_SCHEMA_META = {
    # 5 numeric columns (SignatureMatchesPerDay, AlertCount, Proto, ExtPort,
    # IntPort). The deployment-realistic floor.
    "base": ("reduced base schema", ""),
    # The paper's 42 raw columns, which cscas.py replicates.
    "full": ("full paper schema (42 cols, incl. SignatureID + SCAS)", "_fullfeat"),
    # "full" minus SignatureID and SCAS (40 columns), for anomaly detectors.
    # SCAS is itself an outlier verdict, so feeding it to a detector is circular.
    "full_noscas": ("full schema minus SignatureID + SCAS (40 cols)", "_fullfeat"),
    # "full" minus SignatureID only (41 columns). This is the deliberately
    # circular variant that measures what the outlier flag buys a detector.
    "full_scas": (
        "full schema minus SignatureID, with SCAS (41 cols)",
        "_fullfeat_scas",
    ),
}

SCHEMAS = tuple(_SCHEMA_META)
EVAL_SETS = ("subsample", "fulltest")

EVAL_SUFFIX = {"subsample": "", "fulltest": "_fulltest"}

# What each script type sweeps.
SCHEMAS_CLASSIFIER = ("base", "full")
SCHEMAS_ANOMALY = ("base", "full_noscas", "full_scas")


# Attribute-mining tree mode for the CSCAS mining baselines. The definitions
# live in _mining_modes.py and are re-exported here. CSCAS_MINING_MODE selects
# the mode, and "_twotree" results get a separate suffix.


def active_mining_mode() -> str:
    """The attribute-mining tree config for this process, from CSCAS_MINING_MODE.
    Defaults to "single_tree".
    """
    return _active_mining_mode("CSCAS_MINING_MODE")


def active_schema(allowed: tuple[str, ...] = SCHEMAS) -> str:
    """The schema for this process, from CSCAS_SCHEMA. Defaults to the first entry
    of `allowed`.
    """
    default = allowed[0]
    schema = os.environ.get("CSCAS_SCHEMA", default).strip().lower()
    if schema not in allowed:
        raise ValueError(
            f"CSCAS_SCHEMA={schema!r} not valid for this script; "
            f"expected one of {allowed}"
        )
    return schema


def cscas_feature_cols(df: pd.DataFrame, *, schema: str) -> list[str]:
    """Feature-column list for one schema."""
    if schema not in _SCHEMA_META:
        raise ValueError(f"unknown schema {schema!r}; expected one of {SCHEMAS}")

    drop = list(_PAPER_DROP)
    if schema == "base":
        drop += [_NOMINAL_ID, _OUTLIER_FLAG]
        return [c for c in df.columns if c not in drop and not c.endswith("Similarity")]
    if schema == "full":
        return [c for c in df.columns if c not in drop]
    if schema == "full_noscas":
        drop += [_NOMINAL_ID, _OUTLIER_FLAG]
        return [c for c in df.columns if c not in drop]
    if schema == "full_scas":
        drop += [_NOMINAL_ID]
        return [c for c in df.columns if c not in drop]
    raise AssertionError("unreachable")


def result_name(stem: str, schema: str, eval_set: str) -> str:
    """Return <stem><schema suffix><eval suffix>. Both suffixes are empty for
    base/subsample, so legacy file names are unchanged.
    """
    if schema not in _SCHEMA_META:
        raise ValueError(f"unknown schema {schema!r}")
    if eval_set not in EVAL_SUFFIX:
        raise ValueError(f"unknown eval_set {eval_set!r}")
    return f"{stem}{_SCHEMA_META[schema][1]}{EVAL_SUFFIX[eval_set]}"


def schema_blurb(schema: str, n_features: int) -> str:
    """Short description of the active schema, for the result `description`."""
    label = _SCHEMA_META[schema][0]
    return f"{label} ({n_features} features)"


def force_recompute() -> bool:
    """True if CSCAS_FORCE=1, which recomputes existing results."""
    return os.environ.get("CSCAS_FORCE", "0") == "1"


def grid_outputs_done(
    stems: list[str], schema: str, eval_sets: tuple[str, ...] = EVAL_SETS
) -> bool:
    """True if every stem x eval set result JSON for this schema exists and
    CSCAS_FORCE is not set, so a script can exit before any expensive work.
    """
    if force_recompute():
        return False
    from thesis.baselines._results import results_exist

    return all(
        results_exist(result_name(stem, schema, ek))
        for stem in stems
        for ek in eval_sets
    )


# CSCAS marks "not applicable" values with -1 (ExtPort for a protocol with no
# port, or a Similarity column the protocol never fills). Tree models handle it
# as is. Scale-sensitive models (LogReg, OneClassSVM) add sentinel_imputer() to
# their pipeline so -1 does not skew the scaler.
SENTINEL_VALUE = -1


def sentinel_imputer():
    """First step of the scale-sensitive pipelines. It replaces the -1 sentinel with
    the train-fitted median of the applicable values before scaling. Columns
    without -1 pass through.

    keep_empty_features=True keeps columns that are -1 for every row of a
    training pool (for example Similarity columns for protocols missing from an
    undersampled pool) and fills them with 0. Without it SimpleImputer drops
    them, so the feature count would vary across seeds.
    """
    from sklearn.impute import SimpleImputer

    return SimpleImputer(
        strategy="median", missing_values=SENTINEL_VALUE, keep_empty_features=True
    )

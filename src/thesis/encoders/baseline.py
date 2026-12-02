from datetime import datetime, timezone
from typing import Any, Iterable
import pandas as pd

from thesis.schemas.groups import AlertGroup

# AlertGroup.method of CSCAS's pre-grouped rows (group_alerts.py
# CSCAS_PREGROUPED_METHOD). Every other method comes from the AIT-ADS grouping
# phase, including "cscas_grouping", which must get the AIT-ADS features.
_CSCAS_METHOD_PREFIX = "cscas_pregrouped"


def _count_items_with_prefix(items: set[str], prefix: str) -> int:
    return sum(1 for item in items if item.startswith(prefix))


def compute_ait_ads_baseline_features(tx: AlertGroup) -> dict[str, Any]:
    """Baseline features for AIT-ADS, summary statistics over one grouping basket.
    A basket aggregates many alerts instead of mirroring one CSV row.
    """
    items = set(tx.raw_items or [])
    hour_of_day = datetime.fromtimestamp(int(tx.start_ts), tz=timezone.utc).hour

    return {
        "hour_of_day": hour_of_day,
        "n_alerts": int(tx.n_alerts),
        "n_hosts": _count_items_with_prefix(items, "host:"),
        "n_shorts": _count_items_with_prefix(items, "short:"),
        "n_sigs": _count_items_with_prefix(items, "sig:"),
    }


def compute_cscas_baseline_features(tx: AlertGroup) -> dict[str, Any]:
    """Baseline features for CSCAS, the paper's per-row columns taken as-is off the
    CSV with no bucketing and no derived multi_* flags. The derived features are
    mining candidates in mining/common/attribute_features.py.

    It excludes what a real deployment could not compute for a fresh alert (see
    baselines/cscas_base.py). SignatureID is a nominal identifier and its raw
    integer would encode an arbitrary ordering. SCAS is the paper's outlier flag
    from the offline similarity pipeline. similarity, signature_id_similarity and
    the 33 attr_value:* columns are CSCAS's offline per-field similarity scores.
    """
    return {
        "proto": tx.proto if tx.proto is not None else -1,
        "ext_port": tx.ext_port if tx.ext_port is not None else -1,
        "int_port": tx.int_port if tx.int_port is not None else -1,
        "n_alerts": int(tx.n_alerts),
        "signature_matches_per_day": (
            tx.signature_matches_per_day
            if tx.signature_matches_per_day is not None
            else 0.0
        ),
    }


def compute_baseline_features(tx: AlertGroup) -> dict[str, Any]:
    if tx.method.startswith(_CSCAS_METHOD_PREFIX):
        return compute_cscas_baseline_features(tx)
    return compute_ait_ads_baseline_features(tx)


class BaselineFeatureEncoder:
    """Stateless baseline feature encoder for training and inference."""

    def transform_one(self, tx: AlertGroup) -> pd.DataFrame:
        """Encode one alert_group into a 1-row feature DataFrame."""
        features = compute_baseline_features(tx)
        return pd.DataFrame([features])

    def transform(self, alert_groups: Iterable[AlertGroup]) -> pd.DataFrame:
        """Encode many alert_groups into a feature DataFrame."""
        rows = [compute_baseline_features(tx) for tx in alert_groups]
        return pd.DataFrame(rows)

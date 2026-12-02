"""Writes alertbert and deepcase groupings to the on-disk cache format used for
fixed_window, time_delta and cscas_grouping, so nothing downstream depends on
the grouping method.

The standard pipeline cannot do this because GroupingConfig has no fields for
AlertBERT's delta and theta or DeepCASE's train_alerts and train_id. The
sweeps only persist quality metrics, so this module runs the same calls and
feeds the result through CacheIngestor and TokenCache.

The operating points are the rows with the lowest mean mixed_frac in
baselines/grouping/results/{alertbert,deepcase}.json, hardcoded below.

Both the pretrained AlertBERT checkpoint and the DeepCASE ContextBuilder were
trained on shaw, wardbeck, wheeler and wilson, so results for these methods
are only valid for fox, harrison, russellmitchell and santos.

The DeepCASE ContextBuilder has a closed event vocabulary. A scenario with an
unseen event type (santos) makes context_builder.forward() raise ValueError.
"""

from __future__ import annotations

from pathlib import Path

from thesis.caching.cache import TokenCache
from thesis.caching.ingestor import CacheIngestor
from thesis.grouping.window_sweep import load_and_tokenize

ALERTBERT_BEST = {"delta": 1.5, "theta": 1024.0}  # mean mixed_frac ~= 0.000039
DEEPCASE_BEST = {"context_length": 2, "eps": 1.0}  # mean mixed_frac ~= 0.010367

# Both the AlertBERT checkpoint and the DeepCASE ContextBuilder were trained on
# these 4, so grouping them with either method would leak.
LEAKAGE_SCENARIOS = {"shaw", "wardbeck", "wheeler", "wilson"}

LEARNED_METHODS = {"alertbert", "deepcase"}


def materialize_learned_grouping(scenario: str, method: str, cache_dir: Path) -> None:
    """Populate cache_dir with an alertbert or deepcase grouping for scenario, in the
    standard TokenCache format. Raises on a leakage scenario and skips if the
    cache is already populated.
    """
    if method not in LEARNED_METHODS:
        raise ValueError(
            f"materialize_learned_grouping only handles {LEARNED_METHODS}, got {method!r}"
        )
    if scenario in LEAKAGE_SCENARIOS:
        raise ValueError(
            f"{method} grouping on '{scenario}' would be self-training leakage -- "
            f"both the AlertBERT checkpoint and the DeepCASE ContextBuilder were "
            f"trained on {sorted(LEAKAGE_SCENARIOS)}. Use fixed_window/time_delta/"
            f"cscas_grouping for this scenario, or one of "
            f"fox/harrison/russellmitchell/santos for {method}."
        )

    group_store_dir = cache_dir / "groups"
    if group_store_dir.exists() and any(group_store_dir.glob("*.json")):
        print(f"  [skip] {method} group cache already populated at {group_store_dir}")
        return

    print(f"  Grouping '{scenario}' with {method} ({_describe(method)})...")
    alerts = load_and_tokenize(scenario)

    if method == "alertbert":
        from thesis.grouping.group_alerts import group_alerts_alertbert

        records = group_alerts_alertbert(alerts, **ALERTBERT_BEST, device="auto")
    else:  # deepcase
        from thesis.baselines.grouping._setup import (
            DEEPCASE_TRAIN_ID,
            load_deepcase_train_alerts,
        )
        from thesis.grouping.group_alerts import group_alerts_deepcase

        records = group_alerts_deepcase(
            alerts,
            load_deepcase_train_alerts(),
            DEEPCASE_TRAIN_ID,
            min_samples=5,
            threshold=0.2,
            seed=0,
            device="auto",
            **DEEPCASE_BEST,
        )

    cache = TokenCache(cache_dir=cache_dir)
    CacheIngestor(cache=cache).ingest_groups(alerts, records)
    print(f"  Cached {method} grouping for '{scenario}' -> {cache_dir}")


def _describe(method: str) -> str:
    if method == "alertbert":
        return f"delta={ALERTBERT_BEST['delta']}, theta={ALERTBERT_BEST['theta']}"
    return (
        f"context_length={DEEPCASE_BEST['context_length']}, eps={DEEPCASE_BEST['eps']}"
    )

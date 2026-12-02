"""Shared alert loading for the grouping baseline scripts. These are functions
instead of module-level globals so a script only loads what it uses.
"""

from __future__ import annotations

from thesis.grouping.deepcase_grouping import train_id_for_scenarios
from thesis.grouping.window_sweep import load_and_tokenize

TEST_SCENARIOS = ["fox", "russellmitchell"]

# DeepCASE trains its own ContextBuilder on the train scenarios because no
# pretrained checkpoint exists for this dataset.
DEEPCASE_TRAIN_SCENARIOS = ["shaw", "wardbeck", "wheeler", "wilson"]
# Canonical, order independent cache key. See train_id_for_scenarios.
DEEPCASE_TRAIN_ID = train_id_for_scenarios(DEEPCASE_TRAIN_SCENARIOS)


def load_scenario_alerts(scenario: str) -> list:
    """Load and tokenize raw alerts for a scenario, with a label field for purity
    checks. Cached to artifacts/cache/{scenario}/alerts/tokenized_raw.json.
    """
    return load_and_tokenize(scenario)


def load_test_scenario_alerts() -> tuple[dict, dict]:
    """Load alerts for every TEST_SCENARIOS entry, plus an alert_id index per
    scenario for label lookups.
    """
    alerts_by_scenario = {s: load_scenario_alerts(s) for s in TEST_SCENARIOS}
    alert_index_by_scenario = {
        s: {a.alert_id: a for a in alerts} for s, alerts in alerts_by_scenario.items()
    }
    return alerts_by_scenario, alert_index_by_scenario


def load_deepcase_train_alerts() -> list:
    """Load and tokenize the 4 DeepCASE train scenarios. Only deepcase.py calls this
    because the first call tokenizes all 4 from raw text.
    """
    train_alerts_by_scenario = {
        s: load_scenario_alerts(s) for s in DEEPCASE_TRAIN_SCENARIOS
    }
    return [a for s in DEEPCASE_TRAIN_SCENARIOS for a in train_alerts_by_scenario[s]]

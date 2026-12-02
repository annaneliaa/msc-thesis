"""CSCAS sensitivity sweep. This is a robustness check, not a search for a
better operating point. The SessionLength=300s and SessionTimeout=60s of
cscas_grouping.py are the authors' validated settings, tuned for Suricata.
Grouping is applied here to all three IDS sources, so it is fair to ask
whether they still make sense.

Each parameter is varied one at a time. session_timeout takes 30, 60 and 120
with session_length at 300, and session_length takes 150, 300 and 600 with
session_timeout at 60. The grids share the 60/300 point, so each scenario
needs 5 grouping calls instead of the 9 of a full factorial. Rows are tagged
with `varied` and `varied_value` so the grids can be filtered separately.

Results go to results/cscas_grouping_sensitivity.json. The primary point is
recomputed here instead of read from cscas_grouping.py, which avoids a
run-order dependency. Keeping these rows out of cscas_grouping.json also stops
a sensitivity setting from competing with the validated default for CSCAS's
best-reduction slot in the cross-method comparison.
"""

from __future__ import annotations

from thesis.baselines.grouping._metrics import evaluate
from thesis.baselines.grouping._results import save_grouping_results
from thesis.baselines.grouping._setup import load_test_scenario_alerts
from thesis.grouping.group_alerts import (
    CSCAS_SESSION_LENGTH_SECONDS,
    CSCAS_SESSION_TIMEOUT_SECONDS,
    group_alerts_cscas,
)

CSCAS_SENSITIVITY_TIMEOUTS = [30.0, 60.0, 120.0]
CSCAS_SENSITIVITY_LENGTHS = [150.0, 300.0, 600.0]


def _run_cscas_sensitivity_point(
    alerts, alert_index, scenario, session_timeout, session_length
) -> dict:
    records = group_alerts_cscas(
        alerts, session_length=session_length, session_timeout=session_timeout
    )
    row, _sizes = evaluate(
        "cscas_grouping",
        f"len={session_length:.0f}_timeout={session_timeout:.0f}",
        records,
        alerts,
        alert_index,
    )
    row["scenario"] = scenario
    row["session_timeout"] = session_timeout
    row["session_length"] = session_length
    return row


def main() -> None:
    alerts_by_scenario, alert_index_by_scenario = load_test_scenario_alerts()

    rows: list[dict] = []
    for scenario, alerts in alerts_by_scenario.items():
        alert_index = alert_index_by_scenario[scenario]

        # The authors' validated config. It is computed once and reused by both grids,
        # since it is the point where they meet.
        primary_row = _run_cscas_sensitivity_point(
            alerts,
            alert_index,
            scenario,
            CSCAS_SESSION_TIMEOUT_SECONDS,
            CSCAS_SESSION_LENGTH_SECONDS,
        )

        # Grid 1 varies session_timeout with session_length at its primary value.
        for session_timeout in CSCAS_SENSITIVITY_TIMEOUTS:
            if session_timeout == CSCAS_SESSION_TIMEOUT_SECONDS:
                row = dict(primary_row)
            else:
                row = _run_cscas_sensitivity_point(
                    alerts,
                    alert_index,
                    scenario,
                    session_timeout,
                    CSCAS_SESSION_LENGTH_SECONDS,
                )
            row["varied"] = "session_timeout"
            row["varied_value"] = session_timeout
            rows.append(row)

        # Grid 2 varies session_length with session_timeout at its primary value.
        for session_length in CSCAS_SENSITIVITY_LENGTHS:
            if session_length == CSCAS_SESSION_LENGTH_SECONDS:
                row = dict(primary_row)
            else:
                row = _run_cscas_sensitivity_point(
                    alerts,
                    alert_index,
                    scenario,
                    CSCAS_SESSION_TIMEOUT_SECONDS,
                    session_length,
                )
            row["varied"] = "session_length"
            row["varied_value"] = session_length
            rows.append(row)

    # 5 group_alerts_cscas calls per scenario (1 primary, 2 timeout only, 2 length
    # only) give 6 tagged rows, since the grids share the primary point.
    save_grouping_results(
        "cscas_grouping_sensitivity",
        "CSCAS sensitivity sweep (secondary): one-at-a-time robustness check on "
        "session_timeout/session_length, isolated from the primary result.",
        rows,
    )


if __name__ == "__main__":
    main()

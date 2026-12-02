"""DeepCASE grouping baseline with a two-tier sweep. The outer sweep is over
context length L, since each value needs its own preprocessing and
ContextBuilder training. The inner sweep is over DBSCAN eps, which only
affects clustering and is applied to one trained ContextBuilder's attention
vectors through group_alerts_deepcase_many_eps.

hidden_size=128, min_samples=5 and threshold=0.2 (the paper's tau_confidence)
are fixed, with one seed (0) per L. Training uses the DeepCASE train scenarios
(shaw, wardbeck, wheeler, wilson) and evaluation uses TEST_SCENARIOS (fox,
russellmitchell).

A sequence can miss every DBSCAN cluster because the ContextBuilder was not
confident enough or because DBSCAN calls it noise. Each such alert becomes a
singleton group, as in group_alerts_deepcase, and its reason
("deepcase_low_confidence" or "deepcase_dbscan_noise") feeds
build_manual_review_records. That function turns the rejected alerts at each
(scenario, L)'s DEFAULT_EPS into ManualReviewRecords, the queue an analyst
would review in DeepCASE's semi-automatic mode. They go to
results/deepcase_manual_review.json.

It runs in the plain venv, unlike alertbert_sweep.py.

GROUPING_DEVICE picks the device ("auto" tries mps, cuda, then cpu, see
grouping._device.resolve_device). GROUPING_RUN_FULL_DEEPCASE_SWEEP=1 runs the
full grid (3 context lengths and 2 scenarios, about 2 hours). Otherwise only a
smoke test runs (1 scenario, 1 context length, epochs=2).

Writes results/deepcase.json with a _sizes.npz file, and
results/deepcase_manual_review.json.
"""

from __future__ import annotations

import os
import time

import numpy as np

from thesis.baselines.grouping._metrics import evaluate
from thesis.baselines.grouping._results import save_grouping_results
from thesis.baselines.grouping._setup import (
    DEEPCASE_TRAIN_ID,
    TEST_SCENARIOS,
    load_deepcase_train_alerts,
    load_test_scenario_alerts,
)
from thesis.grouping.deepcase_grouping import (
    DEFAULT_EPS,
    group_alerts_deepcase_many_eps,
)
from thesis.grouping.group_alerts import build_manual_review_records

DEEPCASE_CONTEXT_LENGTHS_FULL = [2, 10, 20]  # short/medium/long, cut from 5 values
DEEPCASE_EPS_VALUES = [round(0.1 * i, 1) for i in range(1, 11)]

GROUPING_DEVICE = os.environ.get("GROUPING_DEVICE", "auto")
RUN_FULL_DEEPCASE_SWEEP = os.environ.get("GROUPING_RUN_FULL_DEEPCASE_SWEEP", "0") == "1"


def main() -> None:
    print(f"GROUPING_DEVICE={GROUPING_DEVICE!r}")
    print(f"RUN_FULL_DEEPCASE_SWEEP={RUN_FULL_DEEPCASE_SWEEP}")

    if RUN_FULL_DEEPCASE_SWEEP:
        deepcase_scenarios = TEST_SCENARIOS
        deepcase_context_lengths = DEEPCASE_CONTEXT_LENGTHS_FULL
        deepcase_epochs = 10
        deepcase_cluster_iterations = 100
    else:
        deepcase_scenarios = TEST_SCENARIOS[:1]
        deepcase_context_lengths = [2]
        deepcase_epochs = 2
        # cluster_iterations, the attention-query optimization step, is the real
        # bottleneck and not epochs. Reducing epochs alone still leaves a 15 to 20
        # minute smoke test.
        deepcase_cluster_iterations = 5

    alerts_by_scenario, alert_index_by_scenario = load_test_scenario_alerts()
    deepcase_train_alerts = load_deepcase_train_alerts()

    rows: list[dict] = []
    size_arrays: dict[tuple, np.ndarray] = {}
    manual_review_rows: list[dict] = []
    for scenario in deepcase_scenarios:
        alerts = alerts_by_scenario[scenario]
        alert_index = alert_index_by_scenario[scenario]
        for L in deepcase_context_lengths:
            _start = time.perf_counter()
            results_by_eps = group_alerts_deepcase_many_eps(
                alerts,
                train_alerts=deepcase_train_alerts,
                train_id=DEEPCASE_TRAIN_ID,
                eps_values=DEEPCASE_EPS_VALUES,
                context_length=L,
                min_samples=5,
                threshold=0.2,
                seed=0,
                epochs=deepcase_epochs,
                cluster_iterations=deepcase_cluster_iterations,
                device=GROUPING_DEVICE,
            )
            # Training happens once per (scenario, L), so its cost is logged identically
            # on every resulting row instead of being divided among them.
            _elapsed = time.perf_counter() - _start
            for eps, records in results_by_eps.items():
                param_label = f"L={L}_eps={eps:.1f}"
                row, sizes = evaluate(
                    "deepcase",
                    param_label,
                    records,
                    alerts,
                    alert_index,
                    train_time_seconds=_elapsed,
                )
                row["scenario"] = scenario
                rows.append(row)
                size_arrays[("deepcase", param_label, scenario)] = sizes

            # The manual-review queue only uses the default eps (DEFAULT_EPS), so it
            # reflects one representative run instead of sweep artifacts.
            for review in build_manual_review_records(
                alerts, results_by_eps[DEFAULT_EPS]
            ):
                manual_review_rows.append(
                    {
                        "scenario": scenario,
                        "context_length": L,
                        "alert_id": review.alert_id,
                        "ts": review.ts,
                        "host": review.host,
                        "reason": review.reason,
                    }
                )

    save_grouping_results(
        "deepcase",
        "DeepCASE grouping: context_length x eps two-tier sweep.",
        rows,
        size_arrays,
    )
    save_grouping_results(
        "deepcase_manual_review",
        "DeepCASE manual-review queue: outlier alerts (DBSCAN noise / low-confidence) "
        "at each (scenario, context_length)'s default eps.",
        manual_review_rows,
    )


if __name__ == "__main__":
    main()

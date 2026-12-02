"""DeepCASE grouping baseline: a two-tier sweep over context length L (outer;
each value needs its own preprocessing and ContextBuilder training) and
DBSCAN eps (inner; clustering only, applied to one trained ContextBuilder's
attention vectors via group_alerts_deepcase_many_eps).

Fixed: hidden_size=128, min_samples=5, threshold=0.2 (the paper's
tau_confidence), and one seed (0) per L.

Trained on the DeepCASE train scenarios (shaw, wardbeck, wheeler, wilson)
and evaluated on TEST_SCENARIOS (fox, russellmitchell).

Outliers: a sequence can miss every DBSCAN cluster because the ContextBuilder
was not confident enough or because DBSCAN calls it noise. Each such alert
becomes its own singleton group (group_alerts_deepcase's convention), and its
`reason` ("deepcase_low_confidence" or "deepcase_dbscan_noise") feeds
build_manual_review_records. That function turns the rejected alerts at each
(scenario, L)'s DEFAULT_EPS into ManualReviewRecords, the queue an analyst
would review (DeepCASE's semi-automatic mode), written to
results/deepcase_manual_review.json.

Runs in the plain venv, unlike alertbert_sweep.py.

Env vars:
    GROUPING_DEVICE: "auto" (default, mps->cuda->cpu), "cpu", "cuda", "mps"
        (see grouping._device.resolve_device).
    GROUPING_RUN_FULL_DEEPCASE_SWEEP: "1" runs the full grid (3 context
        lengths x 2 scenarios, about 2 hours). Unset or "0" only smoke-tests
        the code path (1 scenario, 1 context length, epochs=2).

Writes results/deepcase.json (+ _sizes.npz) and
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
        # cluster_iterations (the attention-query optimization step) is the
        # real bottleneck, not epochs -- reducing epochs alone leaves a
        # ~15-20 minute smoke test since it still runs 100 iterations over
        # every target alert.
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
            # Shared cost across every eps value in this call for this
            # (scenario, L) pair -- logged identically on each resulting
            # row rather than divided among them, since training only
            # happens once.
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

            # Manual-review queue: only at this (scenario, L)'s default eps
            # (DEFAULT_EPS), not every swept eps value -- otherwise the
            # queue would be inflated with sweep artifacts rather than
            # reflecting one representative run's actual rejections.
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

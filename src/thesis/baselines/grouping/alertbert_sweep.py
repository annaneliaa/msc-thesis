"""AlertBERT grouping baseline with delta and theta swept separately, as in the
AlertBERT paper (alertbert/eval_grouping.py). delta only does cheap
pre-clustering, so it is swept narrowly. theta is the clustering distance
threshold and is swept broadly. Pairs with theta < delta are skipped because
group_alerts_alertbert raises on them.

It uses the pretrained mlm_1l_4h_16d_original_1_60k checkpoint
(external/AlertBERT/saved_models) for inference only. The checkpoint was
trained on shaw, wardbeck, wheeler and wilson, so TEST_SCENARIOS (fox and
russellmitchell) are out of distribution, like for every other method here.

This needs the alertbert conda env because alertbert.models imports
graph_tool, and KMP_DUPLICATE_LIB_OK=TRUE because numpy and torch both bundle
libomp on macOS.

    conda activate alertbert
    KMP_DUPLICATE_LIB_OK=TRUE python3 alertbert_sweep.py

GROUPING_DEVICE picks the device ("auto" tries mps, cuda, then cpu). See
thesis.grouping._device.resolve_device. Set
GROUPING_RUN_FULL_ALERTBERT_SWEEP=1 for the full 39-pair grid (about 39
minutes). By default a 3x3 smoke subset runs (about 6 minutes).

Writes results/alertbert.json and a _sizes.npz file.
"""

from __future__ import annotations

import os
import time

import numpy as np

from thesis.baselines.grouping._metrics import evaluate
from thesis.baselines.grouping._results import save_grouping_results
from thesis.baselines.grouping._setup import load_test_scenario_alerts
from thesis.grouping.group_alerts import group_alerts_alertbert

# delta follows the AlertBERT paper's alertbert_deltas list. It is narrow on
# purpose because delta only does cheap pre-clustering.
ALERTBERT_DELTAS = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]

# theta is the real clustering distance threshold. The paper swept it from
# ~0.0078 to ~4096, and this is a coarser log-spaced subset of that range.
ALERTBERT_THETAS = [0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]

GROUPING_DEVICE = os.environ.get("GROUPING_DEVICE", "auto")
RUN_FULL_ALERTBERT_SWEEP = (
    os.environ.get("GROUPING_RUN_FULL_ALERTBERT_SWEEP", "0") == "1"
)


def main() -> None:
    print(f"GROUPING_DEVICE={GROUPING_DEVICE!r}")
    print(f"RUN_FULL_ALERTBERT_SWEEP={RUN_FULL_ALERTBERT_SWEEP}")

    if RUN_FULL_ALERTBERT_SWEEP:
        alertbert_deltas = ALERTBERT_DELTAS
        alertbert_thetas = ALERTBERT_THETAS
    else:
        alertbert_deltas = [2.0, 8.0, 24.0]
        alertbert_thetas = [4.0, 64.0, 1024.0]

    alerts_by_scenario, alert_index_by_scenario = load_test_scenario_alerts()

    rows: list[dict] = []
    size_arrays: dict[tuple, np.ndarray] = {}
    for scenario, alerts in alerts_by_scenario.items():
        alert_index = alert_index_by_scenario[scenario]
        for delta in alertbert_deltas:
            for theta in alertbert_thetas:
                if theta < delta:
                    continue
                _start = time.perf_counter()
                records = group_alerts_alertbert(
                    alerts, delta=delta, theta=theta, device=GROUPING_DEVICE
                )
                _elapsed = time.perf_counter() - _start
                param_label = f"d={delta:.4f}_t={theta:.4f}"
                row, sizes = evaluate(
                    "alertbert",
                    param_label,
                    records,
                    alerts,
                    alert_index,
                    inference_time_seconds=_elapsed,
                )
                row["scenario"] = scenario
                rows.append(row)
                size_arrays[("alertbert", param_label, scenario)] = sizes

    save_grouping_results(
        "alertbert",
        "AlertBERT grouping: delta/theta swept separately (asymmetric grid matching the paper's own protocol).",
        rows,
        size_arrays,
    )


if __name__ == "__main__":
    main()

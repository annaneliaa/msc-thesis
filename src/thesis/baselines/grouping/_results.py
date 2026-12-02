"""Save and load helpers for the grouping baseline scripts. Each script writes
one row per (method, param, scenario) setting, so the shape differs from
thesis.baselines._results. Loading gives a clear "run the script first"
error if the file is missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"

_SIZE_KEY_SEP = "||"


def save_grouping_results(
    name: str,
    description: str,
    rows: list[dict],
    size_arrays: dict[tuple, np.ndarray] | None = None,
) -> Path:
    """Write results/{name}.json with name, description and rows. If size_arrays is
    given, also write results/{name}_sizes.npz with the raw group sizes, which the
    final boxplot needs.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"

    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"name": name, "description": description, "rows": rows}, f, indent=2)
    print(f"Results written to {out_path} ({len(rows)} rows)")

    if size_arrays:
        sizes_path = RESULTS_DIR / f"{name}_sizes.npz"
        np.savez_compressed(
            sizes_path,
            **{
                _SIZE_KEY_SEP.join(map(str, key)): arr
                for key, arr in size_arrays.items()
            },
        )
        print(
            f"Group-size arrays written to {sizes_path} ({len(size_arrays)} settings)"
        )

    return out_path


def load_grouping_results(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python {name}.py` from "
            "src/thesis/baselines/grouping/ first."
        )
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data["rows"])


def load_group_size_arrays(name: str) -> dict[tuple, np.ndarray]:
    """Return {} if {name}_sizes.npz does not exist, since not every artifact has one."""
    sizes_path = RESULTS_DIR / f"{name}_sizes.npz"
    if not sizes_path.exists():
        return {}
    with np.load(sizes_path) as npz:
        return {tuple(key.split(_SIZE_KEY_SEP)): npz[key] for key in npz.files}

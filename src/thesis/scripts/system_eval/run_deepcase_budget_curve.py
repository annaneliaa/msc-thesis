"""
Label-budget curve, ours vs DeepCASE (DeepCASE comparison plan step 5.7).
Reads our frozen runs (run_deepcase_ours.sh, variants stratified_x<m> +
stratified_b0) and the DeepCASE step-5.2 run; writes budget_curve.csv,
budget_curve_per_seed.csv, budget_curve.png plus the B4 tables for those runs.

  python src/thesis/scripts/system_eval/run_deepcase_budget_curve.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO / "src"))

from thesis.system_eval.deepcase_budget_curve import run_budget_curve  # noqa: E402

_EXP = _REPO / "artifacts" / "experiments"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--deepcase-run",
        type=Path,
        default=_EXP / "deepcase_comparison" / "cscas" / "20261123_200913",
    )
    p.add_argument(
        "--ours-root",
        type=Path,
        default=_EXP / "deepcase_comparison_ours" / "cscas" / "never_audit-auto",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()
    out_dir = args.output_dir or (
        _EXP
        / "deepcase_budget_curve"
        / "cscas"
        / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_budget_curve(args.deepcase_run, args.ours_root, out_dir)
    cols = [
        "system",
        "model",
        "multiplier",
        "labels_mean",
        "e2e_f1_mean",
        "e2e_f1_std",
        "e2e_recall_mean",
        "recall_at_500_mean",
        "analyst_items_per_day_mean",
    ]
    text = summary[[c for c in cols if c in summary]].round(3).to_string(index=False)
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Saved → {out_dir}")


if __name__ == "__main__":
    main()

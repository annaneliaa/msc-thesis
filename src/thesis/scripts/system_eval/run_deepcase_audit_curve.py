"""
Audit-rate sweep for our system in the DeepCASE comparison: F1, updates and
label budget per audit rate, for retrain-every-window and our monitor.
Reads run_deepcase_ours.sh folders (stratified_b0). Writes audit_curve.csv,
audit_curve_per_seed.csv, audit_curve.png, summary.txt.

  python src/thesis/scripts/system_eval/run_deepcase_audit_curve.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO / "src"))

from thesis.system_eval.deepcase_audit_curve import run_audit_curve  # noqa: E402

_EXP = _REPO / "artifacts" / "experiments"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--ours-root", type=Path, default=_EXP / "deepcase_comparison_ours" / "cscas"
    )
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()
    out_dir = args.output_dir or (
        _EXP
        / "deepcase_audit_curve"
        / "cscas"
        / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    summary = run_audit_curve(args.ours_root, out_dir)
    cols = [
        "model",
        "policy",
        "audit_rate",
        "n_seeds",
        "f1_mean",
        "f1_std",
        "recall_mean",
        "updates_mean",
        "remines_mean",
        "budget_labels_mean",
        "audit_labels_mean",
    ]
    text = summary[cols].round(3).to_string(index=False)
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Saved → {out_dir}")


if __name__ == "__main__":
    main()

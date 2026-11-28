"""
Fresh thesis Table 5.9 (AIT-ADS system robustness) on a fair protocol -- see
thesis.system_eval.ait_ads_table59: mixed groups stay in the test set, scores at
alert level (and group level) with flag-everything next to them, no hour_of_day.

Writes cells_<grouping>.csv, skips_<grouping>.csv, split_<grouping>.csv and,
with --summarize, cells_mean.csv, table59_{alert,group,labelled}.csv and
summary.txt under artifacts/experiments/ait_ads_table59/<ts>/ (or --out-dir).

Usage:
    python src/thesis/scripts/system_eval/run_ait_ads_table59.py --summarize
    # one grouping into an existing run folder (e.g. alertbert from its conda env):
    python src/thesis/scripts/system_eval/run_ait_ads_table59.py --groupings alertbert --out-dir <dir>
    # only rebuild the tables of a finished run:
    python src/thesis/scripts/system_eval/run_ait_ads_table59.py --summarize-only --out-dir <dir>
    # smoke test:
    python src/thesis/scripts/system_eval/run_ait_ads_table59.py --groupings cscas_grouping \
        --scenarios fox --seeds 0 --summarize
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve()
_REPO = next(p for p in _HERE.parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(_REPO / "src"))

from thesis.system_eval.ait_ads_table59 import (  # noqa: E402
    CONDITIONS,
    DEFAULT_OUT_ROOT,
    GROUPINGS,
    MODELS,
    Table59Config,
    run_grouping,
    summarize,
    write_config,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--groupings", nargs="+", default=GROUPINGS, choices=GROUPINGS)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument(
        "--keep-hour", action="store_true", help="keep hour_of_day (thesis features)"
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--summarize", action="store_true", help="build the tables after running"
    )
    ap.add_argument(
        "--summarize-only",
        action="store_true",
        help="only build the tables of --out-dir",
    )
    args = ap.parse_args()

    if args.summarize_only:
        if args.out_dir is None:
            ap.error("--summarize-only needs --out-dir")
        print(summarize(args.out_dir))
        return

    out_dir = args.out_dir or DEFAULT_OUT_ROOT / datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )
    cfg = Table59Config(
        groupings=args.groupings,
        scenarios=args.scenarios,
        models=args.models,
        conditions=args.conditions,
        seeds=args.seeds,
        keep_hour=args.keep_hour,
        out_dir=out_dir,
    )
    if not (out_dir / "config.json").exists():
        write_config(cfg, out_dir)
    print(f"Output: {out_dir}  features: {cfg.feature_cols}", flush=True)
    for grouping in args.groupings:
        print(f"== {grouping}", flush=True)
        run_grouping(grouping, cfg, out_dir)
    if args.summarize:
        print(summarize(out_dir))
    print(f"Saved → {out_dir}")


if __name__ == "__main__":
    main()

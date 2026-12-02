"""
Is CSCAS's SignatureMatchesPerDay computed from past data only, or does it
use the future (e.g. an average over all 60 days, as the original protocol says)?

Fast data check (~1 min, no mining or models). For every row it compares SMPD
with two candidate definitions computed from the dataset's own AlertCount:
  * past-only: the signature's alerts so far / days elapsed since the start.
  * full-period: the signature's alerts over all 60 days / 60.
and reports which one SMPD tracks (median |log ratio|, and the share of rows
where it is closer to each). The decisive test is a signature whose rate
jumps mid-timeline: a full-period SMPD is high BEFORE the jump, a past-only
one only after it.

Usage: python src/thesis/scripts/checks/check_smpd_past_only.py [csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path(__file__).resolve().parents[4] / "data/cscas/dataset-labeled-anon-ip.csv"
MIN_DAYS = 3.0  # skip the first days, where any running rate is noisy


def main(path: Path = CSV) -> None:
    df = pd.read_csv(
        path,
        usecols=["Timestamp", "SignatureID", "AlertCount", "SignatureMatchesPerDay"],
    )
    df["ts"] = pd.to_datetime(df.Timestamp, utc=True, format="mixed")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    t0, t1 = df.ts.min(), df.ts.max()
    span = (t1 - t0).total_seconds() / 86400
    days = (df.ts - t0).dt.total_seconds() / 86400
    cum = df.groupby("SignatureID").AlertCount.cumsum()
    past = cum / np.maximum(days, 1e-9)
    full = df.SignatureID.map(df.groupby("SignatureID").AlertCount.sum()) / span
    smpd = df.SignatureMatchesPerDay

    m = (days >= MIN_DAYS) & (smpd > 0)
    e_past = np.abs(np.log(smpd[m] / past[m]))
    e_full = np.abs(np.log(smpd[m] / full[m]))
    print(
        f"{len(df):,} rows, {span:.1f} days; rows after day {MIN_DAYS:g}: {m.sum():,}"
    )
    print(f"median |log(SMPD / past-only rate)|   = {e_past.median():.3f}")
    print(f"median |log(SMPD / full-period rate)| = {e_full.median():.3f}")
    print(f"rows closer to past-only: {(e_past < e_full).mean():.1%}")

    # Decisive cases: signatures whose final rate is >= 10x their rate at
    # mid-timeline (a late burst). Before the burst, which does SMPD match?
    mid = days.between(span * 0.25, span * 0.5) & m
    late = df[mid].assign(past=past[mid], full=full[mid])
    burst = late[late.full >= 10 * late.past]
    if len(burst):
        closer_past = (
            np.abs(np.log(burst.SignatureMatchesPerDay / burst.past))
            < np.abs(np.log(burst.SignatureMatchesPerDay / burst.full))
        ).mean()
        print(
            f"late-burst signatures: {burst.SignatureID.nunique()} "
            f"({len(burst):,} rows before the burst); "
            f"SMPD closer to past-only on {closer_past:.1%} of them"
        )
    verdict = (
        "PAST-ONLY (no future leak)"
        if e_past.median() < e_full.median()
        else "USES FUTURE DATA"
    )
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CSV)

"""Pre-mine attribute schemas for CSCAS over a grid of mining parameters.

The alert groups are loaded once and the grid is run through a thread pool,
so the large load is not repeated per combination. Threads rather than
processes: they share the loaded groups, and sklearn/numpy release the GIL.
Per-job stdout goes through a thread-local stream proxy so concurrent jobs
do not overwrite each other's log files.

Window slice files are materialized once per (mine_frac, window) group and
deleted after every config for that window has finished, so at most one
slice exists on disk at a time.

The grid is organized by mining stage. Step 1 (contrast-set filter) and
Step 2 (decision trees) are independent, so each axis is swept against a
single anchor in the other stage instead of crossing the two. Every
(window, config) result is cached, so reruns only mine what is missing, and
duplicate jobs produced by overlapping axes are removed in `build_jobs`.

Usage:
  python src/thesis/scripts/mining_sweep/sweep_attribute_schema.py --workers 8
  python src/thesis/scripts/mining_sweep/sweep_attribute_schema.py --repair-missing

--repair-missing re-mines only the combinations without a valid run
directory, bypassing the schema cache for them.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import threading
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from thesis.grouping.group_alerts import CSCAS_PREGROUPED_METHOD
from thesis.mining.atemporal.contrast_tree.attribute_schema_cache import (
    compute_fingerprint_from_identity,
    lookup,
    mine_or_reuse_attribute_schema,
)
from thesis.paths import CACHE_DIR
from thesis.pipeline.pipeline import (
    compute_window_bounds,
    ensure_feature_manifest,
    ingest_cscas_scenario,
    load_or_build_alert_groups,
    resolve_window_alert_groups_path,
)
from thesis.schemas.mining import AttributeMiningConfig

SCENARIO = "cscas"

MINE_FRACS = [0.1, 0.25, 0.5]

# Anchors: each stage's fixed default while the *other* stage's axes vary --
# see the module docstring above for why one anchor point per stage is
# sufficient rather than a cross product. STEP1_DEFAULT_GROWTH_RATE/coverage/
# STEP2_DEFAULT_CLASS_WEIGHT/min_samples_leaf match the freeze/vary analysis
# in summaries/ATTRIBUTE_MINING_PARAMETER_ANALYSIS.md (built on the old
# single-tree data, but nothing there depended on Step 2 being one tree
# rather than two -- growth_rate/coverage never touched Step 2 either way).
# STEP2_DEFAULT_MAX_DEPTH=1 and STEP2_DEFAULT_MAX_DEPTH_ATTACK=2 are the
# two-tree EDA's resolved operating point (attribute_mining_sweep_eda.ipynb
# sections 5.1/5.2): recall_benign collapses with depth so the benign tree
# stays at 1 (the only depth that clears the recall floor with low
# per-window variance); precision_attack plateaus flat across
# max_depth_attack in {2,3,4} with no interior peak, so the attack tree
# takes the shallowest of that plateau (2 -- simplest, lowest
# precision_attack_std). This replaces the earlier =3 anchor, which was the
# single-tree analysis's best guess and left sections 5.3/6.3 unable to
# measure class_weight / min_growth_rate_attack at the depth actually
# recommended -- moving the anchor to 2 closes those caveats.
STEP1_DEFAULT_GROWTH_RATE = 3.0
STEP1_DEFAULT_ATTACK_COVERAGE = 0.05
STEP1_DEFAULT_BENIGN_COVERAGE = 0.05
STEP2_DEFAULT_MAX_DEPTH = 1
STEP2_DEFAULT_MAX_DEPTH_ATTACK = 2
STEP2_DEFAULT_CLASS_WEIGHT = "balanced"
# min_samples_leaf: EDA section 5.4 found a small real gain (+0.02-0.03
# precision_attack) at 10 vs 20, so the downstream grid
# (configs/screening_mining_settings.yaml) uses 10. The sweep anchor stays
# 20 (the value the bulk of the on-disk grid was mined at; msl is proven
# ~inert on every other axis, and the sweep mines through a different cache
# key than the downstream experiments, so re-mining this grid at 10 buys
# nothing). The {5,10} min_samples_leaf sweep below still brackets 10.
STEP2_DEFAULT_MIN_SAMPLES_LEAF = 20

# Step 1 grid (contrast-set filter).
# growth_rate: EDA sections 3.1/3.3 proved it has zero effect on any Step-2
# tree metric, and section 2.1 showed the swept range sits in a flat part of
# the real candidate distribution (the elbow is near 1.0-1.5, not 3-5). It
# is not a quality axis. The two endpoints kept here exist only to keep the
# section 6.4 schema-size / compression tradeoff visible (gr=3.0 default vs
# gr=10.0 ~= 2x smaller schema, at zero known precision/recall cost). The
# interior points {2.0, 5.0} added nothing and are dropped.
STEP1_GROWTH_RATES = [3.0, 10.0]
# min_attack_coverage / min_benign_coverage: NO LONGER SWEPT. EDA section 4.2
# found n_contrast (Step-1 survivor count) moves a lot with either threshold
# but every Step-2 tree metric stays flat to 3 decimals -- coverage is a
# pure Step-1 size lever, redundant with growth_rate for that purpose. Both
# are frozen at 0.05 (the add() default below). This list is retained
# because attribute_mining_sweep_eda.ipynb imports it (its section 2.2/2.3
# baseline draws these as reference lines over the un-windowed candidate
# distribution) -- it is a reference grid, not an active sweep. Revisit the
# freeze only if a later analysis needs to reason about *which* features
# survive, not how many (mechanically the two filters select on different
# properties -- see section 2.4).
STEP1_COVERAGE_GRID = [0.0, 0.05, 0.15, 0.30]
# min_growth_rate_attack, swept alone at the min_growth_rate (benign-facing)
# anchor -- see ContrastSetFilterConfig for why this split exists (mirrors
# max_depth/max_depth_attack: min_growth_rate stays the benign-facing
# threshold, min_growth_rate_attack is the optional attack-facing override).
# EDA section 4.3 found this a hard zero on every attack-tree metric at the
# (old) max_depth_attack=3 anchor -- a second free schema-size lever. Reduced
# to a single point (10.0): its purpose now is only to confirm that
# zero-cost property still holds at the recommended max_depth_attack=2 anchor
# (section 6.3 flagged that this was never measured there). 3.0 stays
# excluded: identical filtering to leaving it unset (None), which every
# other job already does, but fingerprints as a hash-distinct duplicate.
STEP1_GROWTH_RATES_ATTACK = [10.0]

# Step 2 grid (decision tree, two trees now -- see module docstring).
# max_depth (benign tree): EDA section 5.1 -- recall_benign crashes
# 0.989 -> 0.528 -> 0.326 at depth 1/2/3, and only depth 1 clears the 0.5
# floor with low per-window variance (depth 2 passes on the mean only, std
# 0.123). Depth 3 is dropped (well below the floor, nothing to learn); depth
# 2 is kept purely as the per-window variance check that is the actual
# argument for pinning the anchor at 1.
STEP2_MAX_DEPTHS = [1, 2]
# max_depth_attack (attack tree): EDA section 5.2 -- precision_attack is
# 0.585 / 0.697 / 0.700 / 0.703 / 0.555 for depths 1..5. {2,3,4} are a flat
# plateau, 1 and 5 clearly worse. This is the one remaining genuine quality
# axis; the extremes are dropped, {2,3,4} kept.
STEP2_MAX_DEPTHS_ATTACK = [2, 3, 4]
# class_weight: EDA section 5.3 found "balanced" vs "none" interacts with
# depth (gap spans ~0.26, flips sign), so it can't be characterised by one
# anchored sweep and frozen blind. Kept as a 2-point sweep, now anchored at
# the resolved operating point (max_depth=1, max_depth_attack=2) -- this
# gives the direct balanced-vs-none measurement there that section 5.3 had
# to interpolate. The earlier off-anchor class_weight="none" depth-check
# points (max_depth in {2,3}, max_depth_attack in {1,5}) are already mined,
# still on disk, and still back section 5.3's interaction plot -- they are
# absolute measurements, not anchor-relative, so they are not re-mined here.
STEP2_CLASS_WEIGHTS = ["balanced", "none"]
# min_samples_leaf: EDA section 5.4 -- nearly inert, small precision_attack
# gain at <= 10. Swept {5, 10} around the (unchanged) anchor of 20 so the
# operating point has {5, 10, 20} coverage; the shipped config takes 10.
STEP2_MIN_SAMPLES_LEAVES = [5, 10]

MAX_WORKERS = 6

REPO_ROOT = Path(__file__).resolve().parents[4]
LOG_DIR = REPO_ROOT / "artifacts" / "logs" / "attribute_schema_sweep"
MINING_ROOT = REPO_ROOT / "artifacts" / "mining"

# Matches both the old "symbolic_cscas_gran{g}_win{w}" run names and the
# current run_job-produced ones, which insert the full config (gr/md/cw/msl/
# ac/bc) between the scenario and "gran{g}_win{w}" -- see run_job's
# docstring. Kept in sync with attribute_mining_sweep_eda.ipynb's copy.
RUN_NAME_RE = re.compile(
    rf"^\d{{8}}_\d{{6}}_symbolic_{SCENARIO}_.*gran([\d.]+)_win(\d+)$"
)


class _ThreadLocalStream:
    """Proxy that makes print()/traceback output dispatch per-thread instead
    of globally -- see the module docstring for why plain
    contextlib.redirect_stdout is unsafe once multiple worker threads are
    each redirecting to their own log file at the same time. Install once
    (as sys.stdout/sys.stderr) before starting the pool; each worker sets
    its own `.target` for the duration of one mining call and clears it
    after, in a try/finally.
    """

    def __init__(self, fallback):
        self._local = threading.local()
        self._fallback = fallback

    def _target(self):
        return getattr(self._local, "target", None) or self._fallback

    def write(self, s: str) -> int:
        return self._target().write(s)

    def flush(self) -> None:
        self._target().flush()

    def set(self, target) -> None:
        self._local.target = target

    def clear(self) -> None:
        self._local.target = None


def build_config(
    growth_rate: float,
    max_depth: int,
    max_depth_attack: int,
    class_weight: str,
    min_samples_leaf: int,
    attack_coverage: float,
    benign_coverage: float,
    growth_rate_attack: float | None = None,
) -> AttributeMiningConfig:
    config = AttributeMiningConfig()
    config.contrast.min_attack_coverage = attack_coverage
    config.contrast.min_benign_coverage = benign_coverage
    config.contrast.min_growth_rate = growth_rate
    config.contrast.min_growth_rate_attack = growth_rate_attack
    config.tree.max_depth = max_depth
    config.tree.max_depth_attack = max_depth_attack
    config.tree.min_samples_leaf = min_samples_leaf
    config.tree.class_weight = None if class_weight == "none" else class_weight
    return config


@dataclass
class MineJob:
    tag: str
    mine_frac: float
    win_idx: int
    config: AttributeMiningConfig


def window_fingerprint(
    alert_groups_path: Path,
    mine_frac: float,
    win_idx: int,
    slice_start: int,
    slice_end: int,
    config: AttributeMiningConfig,
) -> str:
    """Fingerprint a (window, config) input against the raw alert-groups file and
    the slicing parameters, not the per-run slice file (whose mtime changes each
    time it is recreated and would defeat the cache across runs).
    """
    stat = alert_groups_path.stat()
    identity = {
        "raw_alert_groups_path": str(alert_groups_path.resolve()),
        "raw_alert_groups_size": stat.st_size,
        "raw_alert_groups_mtime": stat.st_mtime,
        "gran": mine_frac,
        "win_idx": win_idx,
        "slice_start": slice_start,
        "slice_end": slice_end,
        "tag": "full",
    }
    return compute_fingerprint_from_identity(identity, config)


def build_jobs(mine_fracs_windows: dict[float, int]) -> list[MineJob]:
    jobs: list[MineJob] = []
    # Both stages' grids hold every axis but one at the *other* stage's
    # anchor value -- whenever a swept axis's own grid also contains its
    # stage's anchor value (e.g. 0.05 sitting in STEP1_COVERAGE_GRID, or
    # STEP2_DEFAULT_MAX_DEPTH sitting in STEP2_MAX_DEPTHS), that call
    # produces the exact (mine_frac, win_idx, config) combination another
    # axis's sweep already queued. Tracked here instead of hand-tuning each
    # grid to dodge the anchor, since that's what actually caused duplicate
    # "cache hit" log lines for two different-looking tags in an earlier
    # version of this script -- same config, same window, mined/cached
    # twice for no reason.
    seen: set[tuple] = set()

    def add(
        growth_rate,
        max_depth,
        max_depth_attack,
        mine_frac,
        class_weight,
        min_samples_leaf=STEP2_DEFAULT_MIN_SAMPLES_LEAF,
        attack_coverage=0.05,
        benign_coverage=0.05,
        growth_rate_attack=None,
    ):
        key = (
            growth_rate,
            max_depth,
            max_depth_attack,
            mine_frac,
            class_weight,
            min_samples_leaf,
            attack_coverage,
            benign_coverage,
            growth_rate_attack,
        )
        if key in seen:
            return
        seen.add(key)

        config = build_config(
            growth_rate,
            max_depth,
            max_depth_attack,
            class_weight,
            min_samples_leaf,
            attack_coverage,
            benign_coverage,
            growth_rate_attack=growth_rate_attack,
        )
        # Only jobs that actually set growth_rate_attack get the extra tag
        # segment -- keeps every other job's tag (and thus its log file name)
        # unchanged from before this axis existed.
        gra_tag = f"_gra{growth_rate_attack}" if growth_rate_attack is not None else ""
        base_tag = (
            f"{SCENARIO}_gr{growth_rate}{gra_tag}_md{max_depth}_mda{max_depth_attack}_cw{class_weight}"
            f"_msl{min_samples_leaf}_ac{attack_coverage}_bc{benign_coverage}_gran{mine_frac:g}"
        )
        for win_idx in range(mine_fracs_windows[mine_frac]):
            jobs.append(
                MineJob(
                    tag=f"{base_tag}_win{win_idx}",
                    mine_frac=mine_frac,
                    win_idx=win_idx,
                    config=config,
                )
            )

    # Step 1 grid: growth_rate x granularity, at Step 2's anchor -- growth_rate's
    # own effect on Step-1 metrics doesn't depend on either tree's depth/
    # class_weight (EDA sections 3.1/3.3, confirmed under two-tree fitting), so
    # one Step-2 anchor point is enough; no cross product with
    # STEP2_MAX_DEPTHS/STEP2_MAX_DEPTHS_ATTACK needed here.
    for growth_rate in STEP1_GROWTH_RATES:
        for mine_frac in MINE_FRACS:
            add(
                growth_rate,
                STEP2_DEFAULT_MAX_DEPTH,
                STEP2_DEFAULT_MAX_DEPTH_ATTACK,
                mine_frac,
                STEP2_DEFAULT_CLASS_WEIGHT,
            )

    # Step 1: min_attack_coverage / min_benign_coverage are NO LONGER SWEPT --
    # frozen at their 0.05 default (EDA section 4.2: pure Step-1 size lever,
    # zero effect on any Step-2 metric, redundant with growth_rate for size).
    # See STEP1_COVERAGE_GRID's comment.

    # Step 1 grid: min_growth_rate_attack, swept alone at the min_growth_rate
    # (benign-facing) anchor and the Step-2 anchor -- see
    # STEP1_GROWTH_RATES_ATTACK's own comment for why 3.0 isn't in this list.
    for growth_rate_attack in STEP1_GROWTH_RATES_ATTACK:
        for mine_frac in MINE_FRACS:
            add(
                STEP1_DEFAULT_GROWTH_RATE,
                STEP2_DEFAULT_MAX_DEPTH,
                STEP2_DEFAULT_MAX_DEPTH_ATTACK,
                mine_frac,
                STEP2_DEFAULT_CLASS_WEIGHT,
                growth_rate_attack=growth_rate_attack,
            )

    # Step 2 grid: max_depth (benign-facing tree) x granularity, at Step 1's
    # anchor and the attack tree's default depth -- {1, 2} only, see
    # STEP2_MAX_DEPTHS's comment (depth 2 kept purely as the per-window
    # variance check behind pinning the anchor at 1).
    for max_depth in STEP2_MAX_DEPTHS:
        for mine_frac in MINE_FRACS:
            add(
                STEP1_DEFAULT_GROWTH_RATE,
                max_depth,
                STEP2_DEFAULT_MAX_DEPTH_ATTACK,
                mine_frac,
                STEP2_DEFAULT_CLASS_WEIGHT,
                attack_coverage=STEP1_DEFAULT_ATTACK_COVERAGE,
                benign_coverage=STEP1_DEFAULT_BENIGN_COVERAGE,
            )

    # Step 2 grid: max_depth_attack (attack-facing tree) x granularity, at
    # Step 1's anchor and the benign tree's default depth -- {2, 3, 4}, the
    # precision_attack plateau (EDA section 5.2); the extremes 1 and 5 are
    # dropped. This is the one remaining genuine quality axis.
    for max_depth_attack in STEP2_MAX_DEPTHS_ATTACK:
        for mine_frac in MINE_FRACS:
            add(
                STEP1_DEFAULT_GROWTH_RATE,
                STEP2_DEFAULT_MAX_DEPTH,
                max_depth_attack,
                mine_frac,
                STEP2_DEFAULT_CLASS_WEIGHT,
                attack_coverage=STEP1_DEFAULT_ATTACK_COVERAGE,
                benign_coverage=STEP1_DEFAULT_BENIGN_COVERAGE,
            )

    # Step 2 grid: class_weight, one axis at a time, same Step-1 anchor and
    # both trees' default depths -- which are now the resolved operating point
    # (max_depth=1, max_depth_attack=2), so this IS the direct
    # balanced-vs-none measurement there that EDA section 5.3 had to
    # interpolate. The earlier off-anchor class_weight="none" depth-check
    # points (max_depth in {2,3}, max_depth_attack in {1,5}) are already on
    # disk and still back section 5.3's interaction plot as absolute
    # measurements -- not re-mined here.
    for mine_frac in MINE_FRACS:
        for class_weight in STEP2_CLASS_WEIGHTS:
            add(
                STEP1_DEFAULT_GROWTH_RATE,
                STEP2_DEFAULT_MAX_DEPTH,
                STEP2_DEFAULT_MAX_DEPTH_ATTACK,
                mine_frac,
                class_weight,
                attack_coverage=STEP1_DEFAULT_ATTACK_COVERAGE,
                benign_coverage=STEP1_DEFAULT_BENIGN_COVERAGE,
            )

    # Step 2 grid: min_samples_leaf -- {5, 10} around the anchor of 20, so the
    # operating point has {5, 10, 20} coverage (EDA section 5.4: small
    # precision_attack gain at <= 10).
    for mine_frac in MINE_FRACS:
        for min_samples_leaf in STEP2_MIN_SAMPLES_LEAVES:
            add(
                STEP1_DEFAULT_GROWTH_RATE,
                STEP2_DEFAULT_MAX_DEPTH,
                STEP2_DEFAULT_MAX_DEPTH_ATTACK,
                mine_frac,
                STEP2_DEFAULT_CLASS_WEIGHT,
                min_samples_leaf=min_samples_leaf,
                attack_coverage=STEP1_DEFAULT_ATTACK_COVERAGE,
                benign_coverage=STEP1_DEFAULT_BENIGN_COVERAGE,
            )

    # The growth_rate x max_depth_attack cross-check is dropped: EDA section
    # 3.3 ran it and its assert passed (spread < 0.01 on both Step-2 metrics
    # across growth_rate, jointly with max_depth_attack) -- the orthogonality
    # argument is now verified under two-tree fitting, same call the
    # single-tree script made once it was confirmed there.

    return jobs


def job_key(config: AttributeMiningConfig, mine_frac: float, win_idx: int) -> tuple:
    """Identity of a (config, window) mining input, independent of run_name/
    timestamp -- the same fields --repair-missing reads back out of an
    existing run_dir's config.yaml in scan_existing_job_keys, so the two are
    directly comparable."""
    return (
        config.contrast.min_growth_rate,
        config.contrast.min_growth_rate_attack,
        config.tree.max_depth,
        config.tree.max_depth_attack,
        config.tree.class_weight,
        config.tree.min_samples_leaf,
        config.contrast.min_attack_coverage,
        config.contrast.min_benign_coverage,
        mine_frac,
        win_idx,
    )


# CSVs attribute_mining_sweep_eda.ipynb reads out of every run_dir -- kept in
# sync with that notebook's cells 4/5 (mined_attribute_features.csv,
# contrast_stats_all.csv) and its Step-1-vs-survivors sections
# (contrast_survivors.csv).
_RUN_DIR_CSVS = [
    "mined_attribute_features.csv",
    "contrast_stats_all.csv",
    "contrast_survivors.csv",
]


def _run_dir_is_valid(mining_dir: Path) -> bool:
    """True if every CSV read from this run directory parses cleanly. Concurrent
    writers to the same path can interleave bytes into a corrupt file.
    """
    for fname in _RUN_DIR_CSVS:
        path = mining_dir / fname
        if not path.exists():
            return False
        try:
            df = pd.read_csv(path)
        except Exception:
            return False
        if "itemset" in df.columns:
            try:
                df["itemset"].apply(ast.literal_eval)
            except Exception:
                return False
    return True


def scan_existing_job_keys() -> set[tuple]:
    """(config, window) combos that already have a valid run_dir on disk,
    read from each run_dir's own config.yaml -- not inferred from the
    run_name -- since the collision run_job's docstring describes could
    leave a directory whose *contents* belong to a different config than an
    old-style name would imply. Used by --repair-missing to skip everything
    that's already fine and only force-remine what isn't.
    """
    keys: set[tuple] = set()
    if not MINING_ROOT.exists():
        return keys
    for run_dir in MINING_ROOT.iterdir():
        m = RUN_NAME_RE.match(run_dir.name)
        if m is None:
            continue
        mining_dir = run_dir / "attribute_mining"
        cfg_path, meta_path = mining_dir / "config.yaml", mining_dir / "metadata.json"
        if not (cfg_path.exists() and meta_path.exists()):
            continue
        if not _run_dir_is_valid(mining_dir):
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        keys.add(
            (
                cfg["contrast"]["min_growth_rate"],
                cfg["contrast"].get("min_growth_rate_attack"),
                cfg["tree"]["max_depth"],
                cfg["tree"].get("max_depth_attack"),
                cfg["tree"]["class_weight"],
                cfg["tree"]["min_samples_leaf"],
                cfg["contrast"]["min_attack_coverage"],
                cfg["contrast"]["min_benign_coverage"],
                float(m.group(1)),
                int(m.group(2)),
            )
        )
    return keys


def run_job(
    job: MineJob, window_path: Path, run_ts: str, fingerprint: str, force: bool = False
) -> tuple[str, str | None]:
    """Run one mining job against an already-materialized window file, logging to
    its own file. Returns (status_line, error), with error None on success. The
    caller owns the window file's lifecycle.

    run_name is the job's unique tag so concurrent jobs sharing a window never
    write to the same run directory. `force` bypasses the fingerprint cache so a
    missing run directory is rebuilt (used by --repair-missing).
    """
    log_file = LOG_DIR / f"{run_ts}_{job.tag}.log"
    lf = log_file.open("w")
    sys.stdout.set(lf)
    sys.stderr.set(lf)
    try:
        schema_path, _run_dir, mining_stats = mine_or_reuse_attribute_schema(
            scenario=SCENARIO,
            alert_groups_path=window_path,
            run_name=f"symbolic_{job.tag}",
            attribute_mining_config=job.config,
            fingerprint=fingerprint,
            force=force,
        )
        status = "cache hit" if mining_stats.get("cache_hit") else "mined fresh"
        return f"{status} → {schema_path}", None
    except Exception:
        error = traceback.format_exc()
        print(error)
        return "", error
    finally:
        sys.stdout.clear()
        sys.stderr.clear()
        lf.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Thread pool size (default {MAX_WORKERS}; use 1 to run serially).",
    )
    parser.add_argument(
        "--repair-missing",
        action="store_true",
        help=(
            "Only (re)mine (config, window) combos that don't already have a "
            "valid run_dir on disk, forcing past the fingerprint cache -- see "
            "the module docstring and run_job's docstring."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Load alert_groups and build the grid, then report per (config, "
            "window) whether the fingerprint cache would hit or mine fresh -- "
            "and flag any EXISTING result that would be re-mined. No windows "
            "materialized, nothing mined."
        ),
    )
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Installed once, single-threaded, before the pool starts -- see
    # _ThreadLocalStream's docstring for why this is safe under threads
    # while contextlib.redirect_stdout per-call is not.
    sys.stdout = _ThreadLocalStream(sys.stdout)
    sys.stderr = _ThreadLocalStream(sys.stderr)

    cache_dir = CACHE_DIR / SCENARIO / "groups" / CSCAS_PREGROUPED_METHOD
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 60}\n  Loading {SCENARIO} alert_groups (once)\n{'=' * 60}")
    ingest_cscas_scenario(cache_dir=cache_dir)
    ensure_feature_manifest(SCENARIO)
    alert_groups = load_or_build_alert_groups(SCENARIO, cache_dir)
    alert_groups.sort(key=lambda t: t.start_ts or "")
    alert_groups_path = cache_dir / "alert_groups" / "alert_groups_raw.json"
    print(f"  Loaded {len(alert_groups)} alert_groups")

    mine_fracs_windows: dict[float, int] = {}
    print(
        "\nWindow counts per granularity (slice files are materialized "
        "per-window during the run below, not up front -- see module docstring):"
    )
    for gran in MINE_FRACS:
        _, _, n_windows = compute_window_bounds(len(alert_groups), gran, 0)
        mine_fracs_windows[gran] = n_windows
        print(f"  granularity={gran:g} -> {n_windows} window(s)")

    jobs = build_jobs(mine_fracs_windows)

    if args.repair_missing:
        existing = scan_existing_job_keys()
        n_grid = len(jobs)
        jobs = [
            j for j in jobs if job_key(j.config, j.mine_frac, j.win_idx) not in existing
        ]
        print(
            f"\n--repair-missing: {n_grid - len(jobs)}/{n_grid} combos already have a "
            f"valid run_dir, {len(jobs)} to force-remine"
        )

    if args.dry_run:
        _window_bounds: dict[tuple[float, int], tuple[int, int]] = {}
        cache_hit, would_mine = [], []
        for job in jobs:
            wk = (job.mine_frac, job.win_idx)
            if wk not in _window_bounds:
                s0, s1, _ = compute_window_bounds(
                    len(alert_groups), job.mine_frac, job.win_idx
                )
                _window_bounds[wk] = (s0, s1)
            s0, s1 = _window_bounds[wk]
            fp = window_fingerprint(
                alert_groups_path, job.mine_frac, job.win_idx, s0, s1, job.config
            )
            (cache_hit if lookup(SCENARIO, fp) is not None else would_mine).append(job)

        prior_keys = scan_existing_job_keys()
        mine_new = [
            j
            for j in would_mine
            if job_key(j.config, j.mine_frac, j.win_idx) not in prior_keys
        ]
        mine_stale = [
            j
            for j in would_mine
            if job_key(j.config, j.mine_frac, j.win_idx) in prior_keys
        ]

        scope = (
            "after --repair-missing filtering"
            if args.repair_missing
            else "in the full grid"
        )
        print(
            f"\n{'=' * 60}\n  DRY RUN -- cache check, nothing mined ({scope})\n{'=' * 60}"
        )
        print(f"  {len(jobs):>4} (config, window) combos queued")
        print(
            f"  {len(cache_hit):>4} fingerprint cache hit  -> schema reused, no mining"
        )
        print(
            f"  {len(would_mine):>4} would be mined         -> {len(mine_new)} genuinely new "
            f"(no run_dir), {len(mine_stale)} existing run_dir but stale fingerprint"
        )
        if mine_stale and not args.repair_missing:
            print(
                "\n  NOTE: the stale-fingerprint combos below have a valid run_dir already;"
            )
            print(
                "  a plain run re-mines them (same data + config -> identical output, wasted"
            )
            print(
                "  compute). Run with --repair-missing to mine ONLY the genuinely-new combos:"
            )
            for tag in sorted({j.tag.rsplit("_win", 1)[0] for j in mine_stale})[:20]:
                print(f"    ~ {tag}")
            more = len({j.tag.rsplit("_win", 1)[0] for j in mine_stale}) - 20
            if more > 0:
                print(f"    ... and {more} more config(s)")
        if mine_stale and args.repair_missing:
            raise SystemExit(
                "dry-run: --repair-missing still wants to re-mine an existing run_dir -- "
                "its config.yaml disagrees with the grid; investigate"
            )
        print(
            f"\n  A real run{' with --repair-missing' if args.repair_missing else ''} mines "
            f"{len(would_mine)} combo(s):"
        )
        for tag in sorted({j.tag.rsplit("_win", 1)[0] for j in would_mine}):
            print(f"    + {tag}")
        return

    total = len(jobs)
    print(f"\n{total} mining attempts queued, {args.workers} worker thread(s)\n")

    if total == 0:
        print("Nothing to do.")
        return

    # Grouped by (mine_frac, win_idx): materialize that window's slice file
    # once, run every config sharing it through the pool, delete it, move on
    # -- at most one window's slice file exists on disk at a time. See the
    # module docstring for why this replaced materializing all windows
    # up front (disk exhaustion).
    groups: dict[tuple[float, int], list[MineJob]] = defaultdict(list)
    for job in jobs:
        groups[(job.mine_frac, job.win_idx)].append(job)

    failed: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (mine_frac, win_idx), group_jobs in groups.items():
            window_path = resolve_window_alert_groups_path(
                alert_groups, alert_groups_path, gran=mine_frac, win_idx=win_idx
            )
            slice_start, slice_end, _ = compute_window_bounds(
                len(alert_groups), mine_frac, win_idx
            )
            try:
                futures = {
                    pool.submit(
                        run_job,
                        job,
                        window_path,
                        run_ts,
                        window_fingerprint(
                            alert_groups_path,
                            mine_frac,
                            win_idx,
                            slice_start,
                            slice_end,
                            job.config,
                        ),
                        args.repair_missing,
                    ): job
                    for job in group_jobs
                }
                for future in as_completed(futures):
                    job = futures[future]
                    done += 1
                    status_line, error = future.result()
                    if error is None:
                        print(f"[{done}/{total}] {job.tag}\n    {status_line}")
                    else:
                        log_file = LOG_DIR / f"{run_ts}_{job.tag}.log"
                        print(
                            f"[{done}/{total}] {job.tag}\n    FAILED — see {log_file}"
                        )
                        failed.append(job.tag)
            finally:
                window_path.unlink(missing_ok=True)

    print()
    print("=" * 60)
    print(f"  SWEEP SUMMARY: {total - len(failed)}/{total} succeeded")
    print("=" * 60)
    if failed:
        print("Failed combinations:")
        for tag in failed:
            print(f"  - {tag}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

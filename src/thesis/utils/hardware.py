"""
Hardware and machine-load snapshot for runs that report timings.

`write_hardware_info(out_dir)` writes hardware.json next to a run's
config.json: CPU model and core count, total memory, GPU(s), OS, Python, the
git commit, whether it ran in a container, and the machine's load (load
average, available memory) twice -- when this module was first imported
(~process start) and when the file is written. The DGX is shared, so the load
says whether other users' work may have slowed the timed steps. Load average
and /proc/meminfo are host-wide even inside the thesis-run container.

Every probe is best-effort: a missing tool or file gives null, never an error.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _meminfo_gb(key: str) -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 1024**2, 2)
    except OSError:
        pass
    return None


def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    lscpu = _run(["lscpu"])
    if lscpu:
        names = [
            line.split(":", 1)[1].strip()
            for line in lscpu.splitlines()
            if line.startswith("Model name:")
        ]
        if names:
            # Hybrid ARM chips (e.g. the GB10) list one model per core cluster.
            return " + ".join(dict.fromkeys(names))
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _total_memory_gb() -> float | None:
    if sys.platform == "darwin":
        b = _run(["sysctl", "-n", "hw.memsize"])
        return round(int(b) / 1024**3, 2) if b else None
    return _meminfo_gb("MemTotal")


def _gpus() -> list[str] | None:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return [g.strip() for g in out.splitlines()] if out else None


def _git_commit() -> str | None:
    return _run(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"])


def load_snapshot() -> dict:
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "loadavg_1_5_15": load,
        "mem_available_gb": _meminfo_gb("MemAvailable"),
    }


# Taken at import, i.e. when the experiment module loads at process start.
# The commit too: a `git pull` during a long run must not relabel it.
_START = load_snapshot()
_START_COMMIT = _git_commit()


def hardware_info() -> dict:
    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "cpus_usable": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "memory_total_gb": _total_memory_gb(),
        "gpus": _gpus(),
        "in_container": Path("/.dockerenv").exists(),
        "python": sys.version.split()[0],
        "git_commit": _START_COMMIT,
        "load_at_start": _START,
        "load_at_write": load_snapshot(),
    }


def write_hardware_info(out_dir: Path) -> Path:
    path = Path(out_dir) / "hardware.json"
    path.write_text(json.dumps(hardware_info(), indent=2))
    return path

"""Real macOS telemetry helpers for Project MotionForge (zero invented measurements)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from creatoros.resource_guard import get_eco_status_payload


def get_swap_used_mb() -> float | None:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        m = re.search(r"used\s*=\s*([0-9.]+)M", proc.stdout or "")
        return round(float(m.group(1)), 2) if m else None
    except Exception:
        return None


def sample_system_state() -> dict:
    eco = get_eco_status_payload()
    th = eco.get("thermal") or {}
    return {
        "ts": round(time.time(), 2),
        "swap_used_mb": get_swap_used_mb(),
        "thermal_status": th.get("thermal_status"),
        "memory_pressure_level": th.get("memory_pressure_level"),
        "battery_percent": (eco.get("battery") or {}).get("percent"),
        "on_ac": (eco.get("battery") or {}).get("on_ac"),
    }


def parse_macos_time_l_rss_gb(stderr_text: str) -> float | None:
    """Parse `/usr/bin/time -l` 'maximum resident set size' (bytes on macOS -> GB)."""
    m = re.search(r"^\s*(\d+)\s+maximum resident set size", stderr_text, re.MULTILINE)
    if not m:
        return None
    return round(int(m.group(1)) / (1024 ** 3), 3)


def run_timed_subprocess(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None, timeout: float = 900.0) -> dict:
    """Execute command wrapped in `/usr/bin/time -l` and capture exact elapsed time & peak RSS."""
    before = sample_system_state()
    t0 = time.perf_counter()
    wrapped = ["/usr/bin/time", "-l", *cmd]
    proc = subprocess.run(
        wrapped,
        env=env,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    after = sample_system_state()
    peak_rss_gb = parse_macos_time_l_rss_gb(proc.stderr or "")
    mlx_peak_gb = None
    m = re.search(r"__MOTIONFORGE_MLX_PEAK_GB__=([0-9.]+)", proc.stdout or "")
    if m:
        mlx_peak_gb = round(float(m.group(1)), 3)
    swap_delta = (
        round(after["swap_used_mb"] - before["swap_used_mb"], 2)
        if before["swap_used_mb"] is not None and after["swap_used_mb"] is not None
        else None
    )
    return {
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "peak_rss_gb": peak_rss_gb,
        "peak_mlx_gb": mlx_peak_gb,
        "swap_before_mb": before["swap_used_mb"],
        "swap_after_mb": after["swap_used_mb"],
        "swap_delta_mb": swap_delta,
        "thermal_before": before["thermal_status"],
        "thermal_after": after["thermal_status"],
        "mem_pressure_before": before["memory_pressure_level"],
        "mem_pressure_after": after["memory_pressure_level"],
        "battery_after_pct": after["battery_percent"],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

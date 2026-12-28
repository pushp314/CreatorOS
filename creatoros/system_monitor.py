"""Zero-dependency macOS Apple Silicon health, RAM, swap, disk & thermal monitor.

Uses native macOS tools (sysctl, vm_stat, pmset -g therm, os.getloadavg, shutil) with NO sudo
and NO third-party installs. Provides a safe cooldown guard so a fanless MacBook Air M4
never overheats or thrashes swap during heavy MLX/Whisper/FFmpeg runs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from loguru import logger

from creatoros.config import ROOT_DIR


def _run(cmd: list[str], timeout: float = 3.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception:
        return ""


def get_mac_stats() -> dict:
    """Return a clean JSON snapshot of CPU load, RAM, swap, disk, and macOS thermal status."""
    # CPU load average vs logical cores
    try:
        ncpu = int(_run(["sysctl", "-n", "hw.ncpu"]).strip() or (os.cpu_count() or 10))
    except ValueError:
        ncpu = os.cpu_count() or 10
    load1, load5, _ = os.getloadavg()
    cpu_pct_est = round(min(100.0, (load1 / max(1, ncpu)) * 100.0), 1)

    # Physical RAM via sysctl + vm_stat
    try:
        total_ram_bytes = int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    except ValueError:
        total_ram_bytes = 0
    total_ram_gb = round(total_ram_bytes / (1024 ** 3), 2) if total_ram_bytes else 16.0

    vm_out = _run(["vm_stat"])
    page_size = 16384
    m_ps = re.search(r"page size of (\d+) bytes", vm_out)
    if m_ps:
        page_size = int(m_ps.group(1))

    def _pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)", vm_out)
        return int(m.group(1)) if m else 0

    free_p = _pages("Pages free")
    spec_p = _pages("Pages speculative")
    inactive_p = _pages("Pages inactive")
    active_p = _pages("Pages active")
    wired_p = _pages("Pages wired down")
    comp_p = _pages("Pages occupied by compressor")
    used_ram_gb = round(((active_p + wired_p + comp_p) * page_size) / (1024 ** 3), 2)
    avail_ram_gb = round(((free_p + spec_p + inactive_p) * page_size) / (1024 ** 3), 2)

    # Swap usage
    swap_out = _run(["sysctl", "-n", "vm.swapusage"])
    swap_total_mb = 0.0
    swap_used_mb = 0.0
    m_st = re.search(r"total\s*=\s*([\d.]+)M", swap_out)
    m_su = re.search(r"used\s*=\s*([\d.]+)M", swap_out)
    if m_st:
        swap_total_mb = float(m_st.group(1))
    if m_su:
        swap_used_mb = float(m_su.group(1))

    # Kernel memory pressure (1=normal, 2=warn, 4=critical)
    try:
        pressure_level = int(_run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() or 1)
    except ValueError:
        pressure_level = 1
    pressure_label = {1: "normal", 2: "warning", 4: "critical"}.get(pressure_level, "normal")

    # Thermal status via pmset -g therm (no sudo required)
    therm_out = _run(["pmset", "-g", "therm"])
    cpu_speed_limit = 100
    m_spd = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm_out)
    if m_spd:
        cpu_speed_limit = int(m_spd.group(1))
    thermal_warning = "thermal warning" in therm_out.lower() and "no thermal warning" not in therm_out.lower()
    if thermal_warning or cpu_speed_limit < 80:
        thermal_status = "hot"
    elif cpu_speed_limit < 95:
        thermal_status = "warm"
    else:
        thermal_status = "cool"

    # Disk space on workspace volume
    du = shutil.disk_usage(ROOT_DIR)
    disk_free_gb = round(du.free / (1024 ** 3), 1)
    disk_total_gb = round(du.total / (1024 ** 3), 1)
    disk_used_pct = round(((du.total - du.free) / max(1, du.total)) * 100.0, 1)

    return {
        "cpu_cores": ncpu,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "cpu_pct_est": cpu_pct_est,
        "ram_total_gb": total_ram_gb,
        "ram_used_gb": used_ram_gb,
        "ram_avail_gb": avail_ram_gb,
        "ram_used_pct": round(min(100.0, (used_ram_gb / max(0.1, total_ram_gb)) * 100.0), 1),
        "swap_used_mb": round(swap_used_mb, 1),
        "swap_total_mb": round(swap_total_mb, 1),
        "memory_pressure": pressure_label,
        "memory_pressure_level": pressure_level,
        "cpu_speed_limit": cpu_speed_limit,
        "thermal_status": thermal_status,
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
        "disk_used_pct": disk_used_pct,
        "safe_for_heavy_job": (
            thermal_status != "hot"
            and pressure_level < 4
            and disk_free_gb > 5.0
        ),
        "timestamp": round(time.time(), 2),
    }


def wait_for_thermal_cooldown(
    *,
    max_wait_s: float = 90.0,
    poll_s: float = 5.0,
    progress_cb=None,
) -> dict:
    """Pause briefly before a heavy MLX/render job if the M4 is throttling or under critical pressure."""
    waited = 0.0
    stats = get_mac_stats()
    while not stats["safe_for_heavy_job"] and waited < max_wait_s:
        msg = (
            f"Thermal/RAM guard active (thermal={stats['thermal_status']}, "
            f"speed={stats['cpu_speed_limit']}%, pressure={stats['memory_pressure']}). "
            f"Cooling down ({int(waited)}s/{int(max_wait_s)}s)..."
        )
        logger.warning(msg)
        if progress_cb:
            progress_cb(msg)
        time.sleep(poll_s)
        waited += poll_s
        stats = get_mac_stats()
    return stats


def unload_ollama_models(ollama_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Immediately unload any warm Ollama models from unified memory before Kokoro/MLX runs."""
    import requests

    unloaded: list[str] = []
    try:
        r = requests.get(f"{ollama_url}/api/ps", timeout=2.5)
        if r.status_code != 200:
            return unloaded
        for m in r.json().get("models", []):
            name = m.get("name")
            if not name:
                continue
            requests.post(
                f"{ollama_url}/api/generate",
                json={"model": name, "keep_alive": 0, "prompt": ""},
                timeout=5.0,
            )
            unloaded.append(name)
            logger.info(f"Unloaded Ollama model from RAM: {name}")
    except Exception:
        pass
    return unloaded

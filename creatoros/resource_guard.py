"""Eco-Cap Resource Governor for Apple Silicon (strict fixed-RAM + E-core + thermal duty-cycle).

Works with ZERO extra dependencies in both `.venv-core` and `.venv-mflux`.
Does NOT require sudo and never tries to bypass macOS limits.

What it actually enforces on a 16 GB MacBook Air M4 (4P + 6E cores):
1. Hard MLX allocator & buffer-cache caps (`mx.set_memory_limit` + `mx.set_cache_limit`)
2. Background QoS / Efficiency-core scheduling (`taskpolicy -b`) + `nice -n <level>`
3. Thread caps across OpenMP / OpenBLAS / Accelerate / MKL / NumExpr / FFmpeg
4. Inter-step thermal, memory-pressure, and battery duty-cycle cooling pauses
5. Cooperative stop-file flag so long training runs save a resumable checkpoint cleanly
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ECO_CONFIG_PATH = ROOT_DIR / "config" / "eco_profile.json"
LORAS_DIR = ROOT_DIR / "assets" / "loras"
GB = 1024 ** 3


@dataclass(frozen=True)
class EcoProfile:
    id: str
    label: str
    description: str
    memory_limit_gb: float
    cache_limit_gb: float
    cpu_threads: int
    e_cores_only: bool
    nice_level: int
    duty_sleep_s: float
    duty_every_n_steps: int
    max_thermal: str  # "cool" | "warm" | "hot"
    max_pressure_level: int  # 1=normal, 2=warning, 4=critical
    battery_stop_pct: int
    vae_tile_size: int
    train_max_res: int
    train_grad_accum: int
    train_lora_rank: int
    train_quantize: int


ECO_PROFILES: dict[str, EcoProfile] = {
    "eco_4gb": EcoProfile(
        id="eco_4gb",
        label="Eco 4 GB",
        description="Slow & ultra-cool background mode. Keeps ~11+ GB free for macOS and apps.",
        memory_limit_gb=4.0,
        cache_limit_gb=0.75,
        cpu_threads=2,
        e_cores_only=True,
        nice_level=20,
        duty_sleep_s=3.5,
        duty_every_n_steps=1,
        max_thermal="warm",
        max_pressure_level=2,
        battery_stop_pct=30,
        vae_tile_size=256,
        train_max_res=512,
        train_grad_accum=8,
        train_lora_rank=8,
        train_quantize=4,
    ),
    "balanced_6gb": EcoProfile(
        id="balanced_6gb",
        label="Balanced 6 GB",
        description="Default for 16 GB M4. Smooth multitasking with strong memory headroom.",
        memory_limit_gb=6.0,
        cache_limit_gb=1.25,
        cpu_threads=3,
        e_cores_only=True,
        nice_level=15,
        duty_sleep_s=1.5,
        duty_every_n_steps=2,
        max_thermal="hot",
        max_pressure_level=3,
        battery_stop_pct=20,
        vae_tile_size=256,
        train_max_res=512,
        train_grad_accum=4,
        train_lora_rank=16,
        train_quantize=4,
    ),
    "fast_8gb": EcoProfile(
        id="fast_8gb",
        label="Fast 8 GB",
        description="Dedicated overnight/solo run. Higher cap (close heavy browser tabs first).",
        memory_limit_gb=8.0,
        cache_limit_gb=1.5,
        cpu_threads=6,
        e_cores_only=False,
        nice_level=5,
        duty_sleep_s=0.3,
        duty_every_n_steps=4,
        max_thermal="hot",
        max_pressure_level=4,
        battery_stop_pct=10,
        vae_tile_size=256,
        train_max_res=768,
        train_grad_accum=2,
        train_lora_rank=16,
        train_quantize=4,
    ),
}

DEFAULT_PROFILE_ID = "balanced_6gb"
_THERMAL_RANK = {"cool": 0, "warm": 1, "hot": 2}


def _clamp_overrides(base: EcoProfile, overrides: dict | None) -> EcoProfile:
    if not overrides:
        return base
    d = asdict(base)
    # Keep strict 16 GB MacBook Air safety guardrails so macOS never freezes/swaps
    if "memory_limit_gb" in overrides:
        d["memory_limit_gb"] = round(max(2.5, min(9.5, float(overrides["memory_limit_gb"]))), 2)
    if "cache_limit_gb" in overrides:
        cap = max(0.25, min(2.5, float(overrides["cache_limit_gb"])))
        d["cache_limit_gb"] = round(min(cap, d["memory_limit_gb"] * 0.45), 2)
    if "cpu_threads" in overrides:
        d["cpu_threads"] = max(1, min(8, int(overrides["cpu_threads"])))
    if "e_cores_only" in overrides:
        d["e_cores_only"] = bool(overrides["e_cores_only"])
    if "nice_level" in overrides:
        d["nice_level"] = max(0, min(20, int(overrides["nice_level"])))
    if "duty_sleep_s" in overrides:
        d["duty_sleep_s"] = round(max(0.0, min(15.0, float(overrides["duty_sleep_s"]))), 2)
    if "duty_every_n_steps" in overrides:
        d["duty_every_n_steps"] = max(1, min(20, int(overrides["duty_every_n_steps"])))
    if "battery_stop_pct" in overrides:
        d["battery_stop_pct"] = max(5, min(80, int(overrides["battery_stop_pct"])))
    if "vae_tile_size" in overrides:
        t = int(overrides["vae_tile_size"])
        d["vae_tile_size"] = max(128, min(512, (t // 16) * 16))
    if "train_max_res" in overrides:
        r = int(overrides["train_max_res"])
        d["train_max_res"] = max(256, min(1024, (r // 64) * 64))
    if "train_grad_accum" in overrides:
        d["train_grad_accum"] = max(1, min(32, int(overrides["train_grad_accum"])))
    if "train_lora_rank" in overrides:
        d["train_lora_rank"] = max(4, min(64, int(overrides["train_lora_rank"])))
    if "max_thermal" in overrides and overrides["max_thermal"] in _THERMAL_RANK:
        d["max_thermal"] = str(overrides["max_thermal"])
    if "max_pressure_level" in overrides:
        d["max_pressure_level"] = max(1, min(4, int(overrides["max_pressure_level"])))
    return EcoProfile(**d)


def load_active_eco_profile(profile_id: str | None = None, overrides: dict | None = None) -> EcoProfile:
    """Resolve active EcoProfile from arg > env > config/eco_profile.json > balanced_6gb."""
    saved_id = DEFAULT_PROFILE_ID
    saved_ov: dict = {}
    if ECO_CONFIG_PATH.is_file():
        try:
            raw = json.loads(ECO_CONFIG_PATH.read_text(encoding="utf-8"))
            if raw.get("active_profile") in ECO_PROFILES:
                saved_id = raw["active_profile"]
            if isinstance(raw.get("overrides"), dict):
                saved_ov = raw["overrides"]
        except Exception:
            pass
    env_id = os.environ.get("CREATOROS_ECO_PROFILE", "").strip()
    pid = profile_id if profile_id in ECO_PROFILES else (env_id if env_id in ECO_PROFILES else saved_id)
    merged_ov = {**(saved_ov if pid == saved_id and not overrides else {}), **(overrides or {})}
    return _clamp_overrides(ECO_PROFILES[pid], merged_ov)


def save_active_eco_profile(profile_id: str, overrides: dict | None = None) -> EcoProfile:
    if profile_id not in ECO_PROFILES:
        raise ValueError(f"Unknown Eco profile '{profile_id}'. Choose from: {', '.join(ECO_PROFILES)}")
    prof = _clamp_overrides(ECO_PROFILES[profile_id], overrides)
    ECO_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_profile": profile_id,
        "overrides": overrides or {},
        "resolved": asdict(prof),
        "updated_at": round(time.time(), 2),
    }
    ECO_CONFIG_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return prof


def get_battery_status() -> dict:
    """Read macOS battery percentage & power source via `pmset -g batt` (zero sudo)."""
    try:
        r = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=3.0, check=False)
        out = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return {"has_battery": False, "on_ac": True, "percent": 100, "state": "unknown"}
    m_pct = re.search(r"(\d{1,3})%", out)
    on_ac = "AC Power" in out
    has_batt = m_pct is not None
    state = "charging" if "charging" in out.lower() and "discharging" not in out.lower() else ("ac" if on_ac else "battery")
    return {
        "has_battery": has_batt,
        "on_ac": on_ac,
        "percent": int(m_pct.group(1)) if m_pct else 100,
        "state": state,
    }


def _quick_thermal_and_pressure() -> dict:
    """Self-contained thermal + memory-pressure check (works even inside .venv-mflux without loguru)."""
    thermal_status = "cool"
    cpu_speed_limit = 100
    pressure_level = 1
    try:
        r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=2.5, check=False)
        tout = (r.stdout or "") + (r.stderr or "")
        m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", tout)
        if m:
            cpu_speed_limit = int(m.group(1))
        twarn = "thermal warning" in tout.lower() and "no thermal warning" not in tout.lower()
        thermal_status = "hot" if (twarn or cpu_speed_limit < 80) else ("warm" if cpu_speed_limit < 95 else "cool")
    except Exception:
        pass
    try:
        r = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True, timeout=2.0, check=False)
        pressure_level = int((r.stdout or "1").strip() or "1")
    except Exception:
        pass
    return {
        "thermal_status": thermal_status,
        "cpu_speed_limit": cpu_speed_limit,
        "memory_pressure_level": pressure_level,
        "memory_pressure": {1: "normal", 2: "warning", 4: "critical"}.get(pressure_level, "normal"),
    }


def get_eco_status_payload() -> dict:
    active = load_active_eco_profile()
    return {
        "active_profile": active.id,
        "active": asdict(active),
        "profiles": [asdict(p) for p in ECO_PROFILES.values()],
        "battery": get_battery_status(),
        "thermal": _quick_thermal_and_pressure(),
        "taskpolicy_available": shutil.which("taskpolicy") is not None,
        "nice_available": shutil.which("nice") is not None,
        "hard_limits_note": (
            "Memory caps (`mx.set_memory_limit` + `mx.set_cache_limit`), E-core QoS (`taskpolicy -b`), "
            "`nice`, CPU thread caps, and duty-cycle pauses are enforced strictly. "
            "macOS Metal does not expose a hard '% GPU shader' cgroup; duty-cycle sleeps bound average GPU power & heat."
        ),
    }


# --- MLX Hard Memory Caps (call inside .venv-mflux processes!) ---
def apply_mlx_caps(profile: EcoProfile | None = None) -> dict:
    """Enforce hard MLX memory & cache limits directly on the Metal allocator."""
    prof = profile or load_active_eco_profile()
    import mlx.core as mx

    mem_bytes = int(prof.memory_limit_gb * GB)
    cache_bytes = int(prof.cache_limit_gb * GB)
    prev_mem = mx.set_memory_limit(mem_bytes) if hasattr(mx, "set_memory_limit") else None
    prev_cache = mx.set_cache_limit(cache_bytes) if hasattr(mx, "set_cache_limit") else None
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    return {
        "profile": prof.id,
        "memory_limit_gb": prof.memory_limit_gb,
        "cache_limit_gb": prof.cache_limit_gb,
        "prev_memory_limit_gb": round(prev_mem / GB, 2) if isinstance(prev_mem, int) else None,
        "prev_cache_limit_gb": round(prev_cache / GB, 2) if isinstance(prev_cache, int) else None,
    }


def get_mlx_memory_snapshot() -> dict:
    try:
        import mlx.core as mx
        return {
            "active_gb": round(mx.get_active_memory() / GB, 3),
            "peak_gb": round(mx.get_peak_memory() / GB, 3),
            "cache_gb": round(mx.get_cache_memory() / GB, 3),
        }
    except Exception:
        return {"active_gb": 0.0, "peak_gb": 0.0, "cache_gb": 0.0}


def trim_mlx_cache() -> dict:
    gc.collect()
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass
    return get_mlx_memory_snapshot()


# --- Process Scheduling & Environment Throttling ---
def build_eco_env(profile: EcoProfile | None = None, base_env: dict | None = None) -> dict[str, str]:
    prof = profile or load_active_eco_profile()
    env = dict(os.environ if base_env is None else base_env)
    thr = str(prof.cpu_threads)
    env.update({
        "CREATOROS_ECO_PROFILE": prof.id,
        "OMP_NUM_THREADS": thr,
        "OPENBLAS_NUM_THREADS": thr,
        "VECLIB_MAXIMUM_THREADS": thr,
        "MKL_NUM_THREADS": thr,
        "NUMEXPR_NUM_THREADS": thr,
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_XET": "1",
    })
    return env


def wrap_command(cmd: list[str], profile: EcoProfile | None = None) -> list[str]:
    """Prefix subprocess with macOS `taskpolicy -b` (E-cores / background QoS) + `nice -n <level>`."""
    prof = profile or load_active_eco_profile()
    prefix: list[str] = []
    if prof.e_cores_only:
        tp = shutil.which("taskpolicy") or ("/usr/sbin/taskpolicy" if Path("/usr/sbin/taskpolicy").is_file() else None)
        if tp:
            prefix.extend([tp, "-b"])
    if prof.nice_level > 0:
        nc = shutil.which("nice") or ("/usr/bin/nice" if Path("/usr/bin/nice").is_file() else None)
        if nc:
            prefix.extend([nc, "-n", str(prof.nice_level)])
    return prefix + list(cmd)


def ffmpeg_thread_args(profile: EcoProfile | None = None) -> list[str]:
    prof = profile or load_active_eco_profile()
    return ["-threads", str(prof.cpu_threads)]


def run_eco_subprocess(
    cmd: list[str],
    *,
    profile: EcoProfile | None = None,
    cwd: str | Path | None = None,
    env: dict | None = None,
    timeout: float = 1800.0,
    capture_output: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess:
    prof = profile or load_active_eco_profile()
    wrapped = wrap_command(cmd, prof)
    eco_env = build_eco_env(prof, env)
    return subprocess.run(
        wrapped,
        cwd=str(cwd) if cwd else None,
        env=eco_env,
        timeout=timeout,
        capture_output=capture_output,
        text=text,
        check=False,
    )


# --- Duty-Cycle Cooling & Cooperative Stop Check ---
def duty_cycle_pause(
    profile: EcoProfile | None = None,
    *,
    step: int = 0,
    stop_file: Path | None = None,
    clear_mlx: bool = True,
    max_cool_wait_s: float = 120.0,
    progress_cb=None,
) -> dict:
    """Trim caches, sleep duty-cycle interval, pause if Mac heats up, or request clean stop.

    Returns dict with `should_stop` (bool), `stop_reason`, `mem`, `thermal`, `battery`, `slept_s`.
    """
    prof = profile or load_active_eco_profile()

    if stop_file and stop_file.is_file():
        return {
            "should_stop": True,
            "stop_reason": "Stop requested via Studio / stop file — saving resumable checkpoint.",
            "mem": get_mlx_memory_snapshot(),
            "thermal": _quick_thermal_and_pressure(),
            "battery": get_battery_status(),
            "slept_s": 0.0,
        }

    mem = trim_mlx_cache() if clear_mlx else get_mlx_memory_snapshot()
    slept = 0.0
    if prof.duty_sleep_s > 0:
        time.sleep(prof.duty_sleep_s)
        slept += prof.duty_sleep_s

    batt = get_battery_status()
    if batt["has_battery"] and not batt["on_ac"] and batt["percent"] <= prof.battery_stop_pct:
        return {
            "should_stop": True,
            "stop_reason": f"Battery at {batt['percent']}% (limit {prof.battery_stop_pct}% on battery) — saving checkpoint.",
            "mem": mem,
            "thermal": _quick_thermal_and_pressure(),
            "battery": batt,
            "slept_s": slept,
        }

    th = _quick_thermal_and_pressure()
    # Hard stop if kernel memory pressure hits critical (4) — prevents swap crash
    if th["memory_pressure_level"] >= 4 and prof.max_pressure_level < 4:
        return {
            "should_stop": True,
            "stop_reason": "Critical macOS memory pressure — saving resumable checkpoint before swap thrash.",
            "mem": mem,
            "thermal": th,
            "battery": batt,
            "slept_s": slept,
        }

    # Wait politely if thermal exceeds profile ceiling
    waited = 0.0
    max_t_rank = _THERMAL_RANK.get(prof.max_thermal, 2)
    while (
        (_THERMAL_RANK.get(th["thermal_status"], 0) >= max_t_rank and th["thermal_status"] != "cool")
        or th["memory_pressure_level"] > prof.max_pressure_level
    ) and waited < max_cool_wait_s:
        if stop_file and stop_file.is_file():
            return {
                "should_stop": True,
                "stop_reason": "Stop requested during thermal pause — saving checkpoint.",
                "mem": mem,
                "thermal": th,
                "battery": batt,
                "slept_s": round(slept + waited, 2),
            }
        msg = (
            f"[eco-guard] Cooling pause (step={step}, thermal={th['thermal_status']}, "
            f"speed={th['cpu_speed_limit']}%, pressure={th['memory_pressure']}, active={mem['active_gb']} GB)"
        )
        if progress_cb:
            progress_cb(msg)
        time.sleep(5.0)
        waited += 5.0
        th = _quick_thermal_and_pressure()
        mem = trim_mlx_cache() if clear_mlx else get_mlx_memory_snapshot()

    return {
        "should_stop": False,
        "stop_reason": "",
        "mem": mem,
        "thermal": th,
        "battery": batt,
        "slept_s": round(slept + waited, 2),
    }


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Inspect or set CreatorOS Eco-Cap profile.")
    p.add_argument("--set", dest="set_profile", choices=list(ECO_PROFILES.keys()), default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.set_profile:
        save_active_eco_profile(args.set_profile)
    print(json.dumps(get_eco_status_payload(), indent=2))


if __name__ == "__main__":
    _main()

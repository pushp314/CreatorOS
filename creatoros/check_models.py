"""CreatorOS System, Level & AI Model Health Checker.

Checks hardware headroom, required CLI tools, isolated Python venvs, cached AI models,
commercial vs. non-commercial license status, and Ollama availability. Never prints secrets.

Usage:
    .venv-core/bin/python -m creatoros.check_models
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

import requests

from creatoros.config import MLX_MODEL_LICENSES, ROOT_DIR, resolve_ffmpeg, resolve_ffprobe
from creatoros.system_monitor import get_mac_stats

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def _dir_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    seen: set[tuple[int, int]] = set()
    total = 0
    for p in path.rglob("*"):
        try:
            rp = p.resolve()
            if rp.is_file():
                st = rp.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    seen.add(key)
                    total += st.st_size
        except OSError:
            pass
    return round(total / (1024 ** 3), 2)


def _hf_present(repo_id: str) -> tuple[bool, float]:
    folder = HF_HUB / f"models--{repo_id.replace('/', '--')}"
    if not folder.is_dir():
        return False, 0.0
    snaps = folder / "snapshots"
    if not snaps.is_dir() or not any(snaps.iterdir()):
        return False, 0.0
    return True, _dir_gb(folder)


def _cmd_ver(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, check=False)
        line = ((p.stdout or "") + (p.stderr or "")).strip().splitlines()
        return line[0][:60] if line else "found"
    except Exception:
        return "missing"


def check_all() -> int:
    print("\n=== CreatorOS System, Levels & AI Model Check ===\n")

    # 1. Hardware & Thermals
    stats = get_mac_stats()
    print(f"Platform : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"CPU/RAM  : {stats['cpu_cores']} cores | {stats['ram_used_gb']}/{stats['ram_total_gb']} GB used | Swap {stats['swap_used_mb']} MB")
    print(f"Thermal  : {stats['thermal_status'].upper()} (CPU speed limit: {stats['cpu_speed_limit']}%) | Pressure: {stats['memory_pressure']}")
    print(f"Disk Free: {stats['disk_free_gb']} GB / {stats['disk_total_gb']} GB\n")

    # 2. Core CLI Toolchain
    print("--- CLI Toolchain ---")
    tools = [
        ("ffmpeg-full", lambda: _cmd_ver([resolve_ffmpeg(), "-version"])),
        ("ffprobe", lambda: _cmd_ver([resolve_ffprobe(), "-version"])),
        ("espeak-ng", lambda: _cmd_ver(["espeak-ng", "--version"]) if shutil.which("espeak-ng") else "missing"),
        ("sox", lambda: _cmd_ver(["sox", "--version"]) if shutil.which("sox") else "missing"),
        ("uv", lambda: _cmd_ver(["uv", "--version"]) if shutil.which("uv") else "missing"),
        ("ollama", lambda: _cmd_ver(["ollama", "--version"]) if shutil.which("ollama") else "missing"),
    ]
    missing_core = 0
    for name, fn in tools:
        try:
            ver = fn()
        except Exception:
            ver = "missing"
        ok = ver != "missing"
        if not ok and name in ("ffmpeg-full", "ffprobe", "espeak-ng"):
            missing_core += 1
        tag = "[OK]     " if ok else "[MISSING]"
        print(f"  {tag} {name:<13} {ver}")

    # 3. Isolated Python Virtual Environments
    print("\n--- Isolated Python Environments ---")
    venvs = [
        (".venv-core", "Studio UI, FastAPI, Whisper, Orchestrator", True),
        (".venv-kokoro", "Kokoro-82M TTS voice engine", True),
        (".venv-mflux", "MLX image generation + 2.5D Depth Parallax", True),
        (".venv-qwen-tts", "Optional Qwen3-TTS voice engine", False),
    ]
    for vname, desc, required in venvs:
        py = ROOT_DIR / vname / "bin" / "python"
        ok = py.is_file()
        if not ok and required:
            missing_core += 1
        tag = "[OK]     " if ok else ("[MISSING]" if required else "[OPT]    ")
        print(f"  {tag} {vname:<15} {desc}")

    # 4. AI Models & Licenses
    print("\n--- Cached AI Models & Commercial Licenses ---")
    models = [
        ("FLUX.2 Klein 4B q4", MLX_MODEL_LICENSES["flux2-klein-4b"]["repo"], "Apache-2.0 (COMMERCIAL SAFE)"),
        ("FLUX.1 Schnell q4", MLX_MODEL_LICENSES["schnell"]["repo"], "Apache-2.0 (COMMERCIAL SAFE)"),
        ("Anima-Turbo q4", MLX_MODEL_LICENSES["anima-turbo"]["repo"], "CircleStone NC (NON-COMMERCIAL ONLY)"),
        ("Depth-Anything-V2-Small", "depth-anything/Depth-Anything-V2-Small-hf", "Apache-2.0 (COMMERCIAL SAFE)"),
        ("Faster-Whisper tiny.en", "Systran/faster-whisper-tiny.en", "MIT (COMMERCIAL SAFE)"),
        ("Kokoro-82M", "hexgrad/Kokoro-82M", "Apache-2.0 (COMMERCIAL SAFE)"),
        ("Qwen3-TTS 0.6B (opt)", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "Apache-2.0 (COMMERCIAL SAFE)"),
    ]
    for label, repo, lic in models:
        ok, gb = _hf_present(repo)
        size_txt = f"{gb:.2f} GB" if ok else "not downloaded"
        tag = "[CACHED] " if ok else "[ABSENT] "
        print(f"  {tag} {label:<24} {size_txt:<15} | {lic}")

    # 5. Ollama Local LLM Server
    print("\n--- Local Ollama Script Director ---")
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
        if r.status_code == 200:
            olist = [m["name"] for m in r.json().get("models", [])]
            print(f"  [OK]      Ollama running with {len(olist)} model(s): {', '.join(olist[:5])}")
        else:
            print("  [WARN]    Ollama HTTP error:", r.status_code)
    except Exception:
        print("  [OFFLINE] Ollama not running (optional — you can still paste JSON in Studio)")

    # 6. Optional Cloud Kaggle Token (existence only — NEVER prints secret)
    print("\n--- Optional Cloud GPU (Level 2 Kaggle) ---")
    k_tok = (Path.home() / ".kaggle" / "access_token").is_file() or (Path.home() / ".kaggle" / "kaggle.json").is_file()
    print(f"  {'[OK]     ' if k_tok else '[OPT]    '} Kaggle credentials {'configured' if k_tok else 'not configured (not needed for local Levels)'}")

    # 7. Levels Readiness Summary
    print("\n--- CreatorOS Levels Readiness ---")
    has_core = (ROOT_DIR / ".venv-core/bin/python").is_file() and (ROOT_DIR / ".venv-kokoro/bin/python").is_file()
    has_mflux = (ROOT_DIR / ".venv-mflux/bin/python").is_file()
    has_img = _hf_present(MLX_MODEL_LICENSES["flux2-klein-4b"]["repo"])[0] or _hf_present(MLX_MODEL_LICENSES["schnell"]["repo"])[0] or _hf_present(MLX_MODEL_LICENSES["anima-turbo"]["repo"])[0]
    has_depth = _hf_present("depth-anything/Depth-Anything-V2-Small-hf")[0]
    print(f"  {'[READY]  ' if has_core else '[NEED]   '} Level 0 — Classic Horror/Story Stills (pipeline.py)")
    print(f"  {'[READY]  ' if has_core else '[NEED]   '} Level 1 — 2D Audio-Driven Talking Narrator (character_anim.py)")
    print(f"  {'[READY]  ' if (has_core and k_tok) else '[OPT]    '} Level 2 — Cloud Kaggle MuseTalk Lip-Sync (kaggle_runner.py)")
    print(f"  {'[READY]  ' if (has_core and has_mflux and has_img) else '[NEED]   '} Level 3 — Story-Cut Anime + Animated UI (story_cut.py)")
    print(f"  {'[READY]  ' if (has_core and has_mflux and has_img) else '[NEED]   '} Level 4 — Cartoon-Fable + Neon Kiosk (cartoon_engine.py)")
    print(f"  {'[READY]  ' if (has_mflux and has_depth) else '[OPT]    '} Bonus   — 2.5D Depth Parallax Demo (depth_parallax.py)")
    print(f"  {'[READY]  ' if has_core else '[NEED]   '} Studio  — Standalone Web UI (./Start CreatorOS.command)\n")

    return 0 if missing_core == 0 else 1


if __name__ == "__main__":
    raise SystemExit(check_all())

"""Telemetry history, Mac storage breakdown, model registry & training dataset helpers for Studio v2."""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from creatoros.config import OUTPUT_DIR, ROOT_DIR
from creatoros.eco_train_runner import inspect_dataset_readiness, list_loras_and_checkpoints, write_dataset_train_config
from creatoros.resource_guard import load_active_eco_profile
from creatoros.system_monitor import get_mac_stats

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
TRAINING_DIR = ROOT_DIR / "assets" / "training"

# Ring buffer of recent Mac health snapshots for live UI sparklines (last ~2 minutes)
_history: collections.deque[dict] = collections.deque(maxlen=30)
_hist_lock = threading.Lock()
_sampler_started = False


def start_telemetry_sampler(interval_s: float = 4.0) -> None:
    global _sampler_started
    if _sampler_started:
        return
    _sampler_started = True

    def _loop() -> None:
        while True:
            try:
                snap = get_mac_stats()
                with _hist_lock:
                    _history.append({
                        "t": time.strftime("%H:%M:%S"),
                        "cpu": snap["cpu_pct_est"],
                        "ram": snap["ram_used_pct"],
                        "swap_mb": round(snap["swap_used_mb"]),
                        "speed": snap["cpu_speed_limit"],
                        "thermal": snap["thermal_status"],
                    })
            except Exception:
                pass
            time.sleep(interval_s)

    threading.Thread(target=_loop, daemon=True, name="creatoros-telemetry").start()


def get_telemetry_history() -> list[dict]:
    with _hist_lock:
        if not _history:
            snap = get_mac_stats()
            _history.append({
                "t": time.strftime("%H:%M:%S"),
                "cpu": snap["cpu_pct_est"],
                "ram": snap["ram_used_pct"],
                "swap_mb": round(snap["swap_used_mb"]),
                "speed": snap["cpu_speed_limit"],
                "thermal": snap["thermal_status"],
            })
        return list(_history)


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _hf_model_info(repo_id: str) -> tuple[bool, float]:
    folder = HF_HUB / f"models--{repo_id.replace('/', '--')}"
    if not folder.is_dir():
        return False, 0.0
    snaps = folder / "snapshots"
    if not snaps.is_dir() or not any(snaps.iterdir()):
        return False, 0.0
    seen: set[tuple[int, int]] = set()
    total = 0
    for p in folder.rglob("*"):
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
    return True, round(total / (1024 ** 3), 2)


MODEL_CATALOG = [
    {
        "id": "flux2-klein-4b",
        "name": "FLUX.2 [klein] 4B q4",
        "role": "Primary Anime & Scene Generator + Multi-Ref Edit",
        "repo": "mflux-community/flux2-klein-4b-mflux-q4",
        "download_gb": 4.62,
        "speed_m4": "41s / image",
        "ram_peak": "3.18 GB",
        "license_mode": "commercial",
        "license": "Apache 2.0",
        "recommended": True,
        "deletable": True,
    },
    {
        "id": "anima-turbo",
        "name": "Anima-Turbo q4",
        "role": "Dedicated 2B Cel-Shaded Anime Specialist",
        "repo": "mflux-community/anima-turbo-mflux-q4",
        "download_gb": 3.11,
        "speed_m4": "40s / image (8 steps)",
        "ram_peak": "3.90 GB",
        "license_mode": "non_commercial",
        "license": "CircleStone NC + NVIDIA Open",
        "recommended": False,
        "deletable": True,
    },
    {
        "id": "schnell",
        "name": "FLUX.1 Schnell q4",
        "role": "Legacy Commercial Backup (Chunked Batch)",
        "repo": "mflux-community/flux-1-schnell-mflux-q4",
        "download_gb": 8.89,
        "speed_m4": "170s / image",
        "ram_peak": "8.22 GB",
        "license_mode": "commercial",
        "license": "Apache 2.0",
        "recommended": False,
        "deletable": True,
    },
    {
        "id": "depth-anything-v2-small",
        "name": "Depth-Anything-V2-Small",
        "role": "2.5D Depth Parallax & Layered Rain",
        "repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "download_gb": 0.10,
        "speed_m4": "1.03s / frame (MPS)",
        "ram_peak": "< 1.0 GB",
        "license_mode": "commercial",
        "license": "Apache 2.0",
        "recommended": True,
        "deletable": True,
    },
    {
        "id": "birefnet-lite-onnx",
        "name": "BiRefNet-lite ONNX",
        "role": "Foreground Cutout & Kinetic Text-Behind-Hero",
        "repo": "onnx-community/BiRefNet_lite-ONNX",
        "download_gb": 0.22,
        "speed_m4": "~2–4s / frame (CPU ORT)",
        "ram_peak": "< 1.0 GB",
        "license_mode": "commercial",
        "license": "MIT",
        "recommended": True,
        "deletable": True,
    },
    {
        "id": "audiogen-medium-mlx",
        "name": "AudioGen Medium MLX (Optional)",
        "role": "Neural Text-to-SFX & Horror Ambience (NC)",
        "repo": "mlx-community/audiogen-medium-mlx",
        "download_gb": 5.25,
        "speed_m4": "~6–12s / cue (MLX)",
        "ram_peak": "~6.0 GB",
        "license_mode": "non_commercial",
        "license": "CC-BY-NC-4.0 (Non-Commercial)",
        "recommended": False,
        "deletable": True,
    },
    {
        "id": "stable-audio-open-small",
        "name": "Stable Audio Open Small (Gated)",
        "role": "Neural Text-to-SFX on MPS (requires HF_TOKEN)",
        "repo": "stabilityai/stable-audio-open-small",
        "download_gb": 2.40,
        "speed_m4": "~3–8s / cue (MPS)",
        "ram_peak": "~3.5 GB",
        "license_mode": "commercial",
        "license": "Stability Community (Gated)",
        "recommended": False,
        "deletable": True,
    },
    {
        "id": "kokoro-82m",
        "name": "Kokoro-82M TTS",
        "role": "Local Narration Voices (am_michael, af_heart, bm_george)",
        "repo": "hexgrad/Kokoro-82M",
        "download_gb": 0.33,
        "speed_m4": "8–11s / 30s audio",
        "ram_peak": "< 1.0 GB",
        "license_mode": "commercial",
        "license": "Apache 2.0",
        "recommended": True,
        "deletable": False,
    },
    {
        "id": "faster-whisper-tiny-en",
        "name": "Faster-Whisper tiny.en",
        "role": "Word-Level Subtitle Timing & Sync",
        "repo": "Systran/faster-whisper-tiny.en",
        "download_gb": 0.07,
        "speed_m4": "2–3s / Short",
        "ram_peak": "< 0.5 GB",
        "license_mode": "commercial",
        "license": "MIT",
        "recommended": True,
        "deletable": False,
    },
    {
        "id": "qwen3-tts-0.6b",
        "name": "Qwen3-TTS 0.6B (Optional)",
        "role": "Alternative Expressive Voice Synthesis",
        "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "download_gb": 2.33,
        "speed_m4": "~29s / 38s audio",
        "ram_peak": "~2.5 GB",
        "license_mode": "commercial",
        "license": "Apache 2.0",
        "recommended": False,
        "deletable": True,
    },
]


def get_models_status() -> list[dict]:
    items = []
    for m in MODEL_CATALOG:
        cached, gb = _hf_model_info(m["repo"])
        items.append({**m, "installed": cached, "disk_gb": gb})
    return items


def delete_hf_model(model_id: str) -> dict:
    match = next((m for m in MODEL_CATALOG if m["id"] == model_id), None)
    if not match:
        raise ValueError(f"Unknown model id: {model_id}")
    if not match["deletable"]:
        raise ValueError(f"Core model '{model_id}' is protected")
    folder = HF_HUB / f"models--{match['repo'].replace('/', '--')}"
    if not folder.exists():
        return {"deleted": False, "freed_gb": 0.0, "model_id": model_id}
    freed = _dir_bytes(folder)
    # Also resolve symlinked blobs inside HF hub cache safely
    shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": True, "freed_gb": round(freed / (1024 ** 3), 2), "model_id": model_id}


def get_storage_breakdown() -> dict:
    hf_gb = round(_dir_bytes(HF_HUB) / (1024 ** 3), 2)
    venv_bytes = sum(_dir_bytes(p) for p in ROOT_DIR.glob(".venv-*"))
    venvs_gb = round(venv_bytes / (1024 ** 3), 2)
    outputs_gb = round(_dir_bytes(OUTPUT_DIR) / (1024 ** 3), 2)
    assets_gb = round(_dir_bytes(ROOT_DIR / "assets") / (1024 ** 3), 2)
    du = shutil.disk_usage(ROOT_DIR)
    total_gb = round(du.total / (1024 ** 3), 1)
    free_gb = round(du.free / (1024 ** 3), 1)
    used_gb = round(total_gb - free_gb, 1)
    return {
        "total_gb": total_gb,
        "free_gb": free_gb,
        "used_gb": used_gb,
        "creatoros": [
            {"label": "AI Models (HF Cache)", "gb": hf_gb, "color": "#7c3aed"},
            {"label": "Python Venvs", "gb": venvs_gb, "color": "#22d3ee"},
            {"label": "Videos & Outputs", "gb": outputs_gb, "color": "#34d399"},
            {"label": "Library & Training", "gb": assets_gb, "color": "#f59e0b"},
        ],
    }


def get_levels_readiness() -> list[dict]:
    models = {m["id"]: m["installed"] for m in get_models_status()}
    has_core = (ROOT_DIR / ".venv-core/bin/python").is_file() and (ROOT_DIR / ".venv-kokoro/bin/python").is_file()
    has_mflux = (ROOT_DIR / ".venv-mflux/bin/python").is_file()
    has_any_img = models.get("flux2-klein-4b") or models.get("anima-turbo") or models.get("schnell")
    has_kaggle = (Path.home() / ".kaggle/access_token").is_file() or (Path.home() / ".kaggle/kaggle.json").is_file()
    return [
        {"id": "L0", "name": "Classic Horror Stills", "ready": has_core, "desc": "Procedural dark scenes + zoompan + Kokoro"},
        {"id": "L1", "name": "2D Talking Narrator", "ready": has_core, "desc": "Audio-driven lip sync + blinking + twist freeze"},
        {"id": "L2", "name": "Cloud Kaggle Lip-Sync", "ready": has_core and has_kaggle, "desc": "Optional free T4 MuseTalk portrait pipeline", "optional": True},
        {"id": "L3", "name": "Story-Cut Anime + UI", "ready": has_core and has_mflux and has_any_img, "desc": "Rapid 2–4s cuts: MLX anime + 30 FPS phone UI"},
        {"id": "L4", "name": "Cartoon-Fable + Kiosk", "ready": has_core and has_mflux and has_any_img, "desc": "Vector character Mina + neon kiosk + MLX bgs"},
        {"id": "25D", "name": "2.5D Depth Parallax", "ready": has_mflux and models.get("depth-anything-v2-small", False), "desc": "3D camera shift + depth-split rain (~1s/shot)"},
        {"id": "FX", "name": "BiRefNet Cutout & Titles", "ready": has_core and models.get("birefnet-lite-onnx", False), "desc": "MIT ONNX RGBA cutout + kinetic text-behind-hero"},
        {"id": "SFX", "name": "Multi-Backend Horror SFX", "ready": has_core, "desc": "Hallway reverb DSP (always ready) + Stable Audio / AudioGen adapters"},
    ]


# --- Local Character / LoRA Training Dataset Builder ---
def _safe_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")[:32] or "character"


def list_training_datasets() -> list[dict]:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = list_loras_and_checkpoints()
    out = []
    for d in sorted(TRAINING_DIR.iterdir()):
        if not d.is_dir():
            continue
        imgs = [p for p in sorted(d.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        cfg_p = d / "train_config.json"
        meta_p = d / "dataset.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        ready = inspect_dataset_readiness(d)
        run_ckpts = [c for c in artifacts["checkpoints"] if d.name in c["run_dir"]]
        run_loras = [l for l in artifacts["loras"] if d.name in l["run_dir"]]
        out.append({
            "name": d.name,
            "trigger_word": meta.get("trigger_word", d.name),
            "base_model": meta.get("base_model", "flux2-klein-4b"),
            "image_count": len(imgs),
            "missing_captions": ready["missing_captions"],
            "ready_for_dry_run": ready["ready_for_dry_run"],
            "images": [{"name": p.name, "url": f"/training/{d.name}/{p.name}"} for p in imgs],
            "has_config": cfg_p.is_file(),
            "config_path": str(cfg_p.relative_to(ROOT_DIR)) if cfg_p.is_file() else "",
            "latest_checkpoint": run_ckpts[0] if run_ckpts else None,
            "lora_count": len(run_loras),
            "size_mb": round(_dir_bytes(d) / (1024 * 1024), 2),
        })
    return out


def create_training_dataset(name: str, trigger_word: str = "", base_model: str = "flux2-klein-4b") -> dict:
    slug = _safe_name(name)
    d = TRAINING_DIR / slug
    d.mkdir(parents=True, exist_ok=True)
    trig = trigger_word.strip() or f"ohwx_{slug}"
    meta = {
        "name": slug,
        "trigger_word": trig,
        "base_model": base_model,
        "created_at": round(time.time(), 1),
    }
    (d / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    prof = load_active_eco_profile()
    cfg_p = write_dataset_train_config(d, slug=slug, base_model=base_model, profile=prof)
    return {"name": slug, "trigger_word": trig, "base_model": base_model, "path": str(d), "config_path": str(cfg_p)}

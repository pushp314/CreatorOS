"""Isolated Qwen3-TTS local worker subprocess (`.venv-qwen-tts`).

Invoked by `creatoros.tts_client` so 100% of PyTorch/Metal memory is reclaimed when it exits.
Uses cached `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0, zero network downloads required).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024, 2)


def _resolve_local_model_dir() -> str:
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice" / "snapshots"
    if snap_root.is_dir():
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir() and (p / "model.safetensors").is_file()])
        if snaps:
            return str(snaps[-1])
    return MODEL_ID


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="mps")
    args = p.parse_args()

    req = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if (args.device == "cpu" or torch.backends.mps.is_available()) else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    t_load0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(_resolve_local_model_dir(), device_map=device, dtype=dtype)
    load_s = round(time.perf_counter() - t_load0, 3)

    speaker = str(req.get("voice_id") or "aiden").lower()
    instruct = str(req.get("instruct") or "").strip() or None
    speed = float(req.get("speed") or 1.0)
    results = []
    t_gen0 = time.perf_counter()

    for seg in req["segments"]:
        sid = seg["id"]
        text = str(seg.get("narration") or seg.get("text") or "").strip()
        if not text:
            continue
        seg_speaker = str(seg.get("speaker") or seg.get("voice_id") or speaker).lower()
        seg_instruct = str(seg.get("instruct") if seg.get("instruct") is not None else (instruct or "")).strip() or None
        seg_lang = str(seg.get("language") or req.get("language") or "English")
        pause_after = float(seg.get("pause_after", 0.30))
        t_s0 = time.perf_counter()
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=seg_lang,
            speaker=seg_speaker,
            instruct=seg_instruct,
        )
        audio = np.asarray(wavs[0], dtype=np.float32)
        seg_gen_s = round(time.perf_counter() - t_s0, 3)
        # NOTE: Intentionally DO NOT apply crude np.interp resampling speed hacks (they distort pitch!).
        fade = min(int(int(sr) * 0.015), len(audio) // 4)
        if fade > 0:
            audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-4:
            audio = audio * min(0.71 / peak, 2.0)
        if pause_after > 0:
            audio = np.concatenate([audio, np.zeros(int(int(sr) * pause_after), dtype=np.float32)])
        lead_in = float(seg.get("lead_in", 0.0))
        if lead_in > 0:
            audio = np.concatenate([np.zeros(int(int(sr) * lead_in), dtype=np.float32), audio])
        out_wav = out_dir / f"{sid}.wav"
        sf.write(str(out_wav), audio, int(sr), subtype="PCM_16")
        results.append({
            "id": sid,
            "voice_id": seg_speaker,
            "language": seg_lang,
            "instruct": seg_instruct,
            "wav_path": str(out_wav),
            "sample_rate": int(sr),
            "duration": round(len(audio) / float(sr), 4),
            "gen_seconds": seg_gen_s,
            "peak_amp": round(float(np.max(np.abs(audio))) if audio.size else 0.0, 4),
            "text": text,
        })

    gen_s = round(time.perf_counter() - t_gen0, 3)
    summary = {
        "provider": "qwen3_tts",
        "model": MODEL_ID,
        "model_version": "0.6B-CustomVoice",
        "license": "Apache-2.0",
        "voice_id": speaker,
        "device": device,
        "speed": speed,
        "load_seconds": load_s,
        "gen_seconds": gen_s,
        "peak_rss_mb": _peak_rss_mb(),
        "segments": results,
    }
    (out_dir / "tts_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

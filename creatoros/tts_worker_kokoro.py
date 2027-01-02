"""Isolated Kokoro-82M subprocess worker (runs inside .venv-kokoro)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import soundfile as sf
import torch


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    return round(raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024, 2)


def synthesize_segments(manifest_path: Path, out_dir: Path, device: str) -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from kokoro import KPipeline

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    voice = data["voice_id"]
    lang_code = data.get("lang_code", "a")
    speed = float(data.get("speed", 1.0))
    segments = data["segments"]

    out_dir.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    pipeline = KPipeline(lang_code=lang_code, device=device, repo_id="hexgrad/Kokoro-82M")
    load_s = round(time.perf_counter() - t_load0, 3)
    sr = 24_000

    results = []
    t_gen0 = time.perf_counter()
    for seg in segments:
        seg_id = seg["id"]
        text = seg["narration"].strip()
        seg_voice = str(seg.get("voice_id") or voice)
        seg_speed = float(seg.get("speed", speed))
        pause_after = float(seg.get("pause_after", 0.35))
        t_s0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        phonemes_list: list[str] = []
        for _, ps, audio in pipeline(text, voice=seg_voice, speed=seg_speed):
            if ps:
                phonemes_list.append(str(ps))
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(arr.astype(np.float32))
        if not chunks:
            raise RuntimeError(f"Kokoro returned empty audio for segment {seg_id}")
        wav = np.concatenate(chunks)
        seg_gen_s = round(time.perf_counter() - t_s0, 3)

        # Gentle 15ms fade-in/out to eliminate clicks at segment boundaries
        fade = min(int(sr * 0.015), len(wav) // 4)
        if fade > 0:
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        # Peak-normalize gentle headroom (-3 dBFS) per segment before adding tail pause
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-4:
            wav = wav * min(0.71 / peak, 2.0)

        if pause_after > 0:
            wav = np.concatenate([wav, np.zeros(int(sr * pause_after), dtype=np.float32)])

        # Optional lead-in silence for dramatic first-frame hook timing
        lead_in = float(seg.get("lead_in", 0.0))
        if lead_in > 0:
            wav = np.concatenate([np.zeros(int(sr * lead_in), dtype=np.float32), wav])

        wav_path = out_dir / f"{seg_id}.wav"
        sf.write(str(wav_path), wav, sr, subtype="PCM_16")
        results.append(
            {
                "id": seg_id,
                "voice_id": seg_voice,
                "wav_path": str(wav_path),
                "sample_rate": sr,
                "duration": round(len(wav) / sr, 4),
                "gen_seconds": seg_gen_s,
                "peak_amp": round(float(np.max(np.abs(wav))), 4),
                "phonemes": " ".join(phonemes_list),
                "text": text,
            }
        )

    gen_s = round(time.perf_counter() - t_gen0, 3)
    summary_path = out_dir / "tts_manifest.json"
    summary_path.write_text(
        json.dumps(
            {
                "provider": "kokoro",
                "model": "hexgrad/Kokoro-82M",
                "model_version": "f3ff3571791e39611d31c381e3a41a3af07b4987",
                "license": "Apache-2.0",
                "voice_id": voice,
                "device": device,
                "speed": speed,
                "load_seconds": load_s,
                "gen_seconds": gen_s,
                "peak_rss_mb": _peak_rss_mb(),
                "segments": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del pipeline
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = parser.parse_args()
    synthesize_segments(args.manifest, args.out_dir, args.device)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

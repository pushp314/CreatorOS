"""Isolated Kokoro-82M subprocess worker (runs inside .venv-kokoro)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def synthesize_segments(manifest_path: Path, out_dir: Path, device: str) -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from kokoro import KPipeline

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    voice = data["voice_id"]
    lang_code = data.get("lang_code", "a")
    speed = float(data.get("speed", 1.0))
    segments = data["segments"]

    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = KPipeline(lang_code=lang_code, device=device, repo_id="hexgrad/Kokoro-82M")
    sr = 24_000

    results = []
    for seg in segments:
        seg_id = seg["id"]
        text = seg["narration"].strip()
        seg_speed = float(seg.get("speed", speed))
        pause_after = float(seg.get("pause_after", 0.35))
        chunks: list[np.ndarray] = []
        for _, _, audio in pipeline(text, voice=voice, speed=seg_speed):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(arr.astype(np.float32))
        if not chunks:
            raise RuntimeError(f"Kokoro returned empty audio for segment {seg_id}")
        wav = np.concatenate(chunks)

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
                "wav_path": str(wav_path),
                "sample_rate": sr,
                "duration": round(len(wav) / sr, 4),
                "peak_amp": round(float(np.max(np.abs(wav))), 4),
            }
        )

    summary_path = out_dir / "tts_manifest.json"
    summary_path.write_text(
        json.dumps(
            {
                "provider": "kokoro",
                "model": "hexgrad/Kokoro-82M",
                "license": "Apache-2.0",
                "voice_id": voice,
                "device": device,
                "speed": speed,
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

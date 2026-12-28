"""M1 voice benchmark for Kokoro-82M (hexgrad/Kokoro-82M, Apache 2.0)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def peak_rss_mb() -> float:
    # On macOS ru_maxrss is in bytes.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024.0


def run_benchmark(device: str, script_path: Path, out_dir: Path, voice: str) -> dict:
    from kokoro import KPipeline

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = script_path.read_text(encoding="utf-8").strip()
    segments = [line.strip() for line in text.splitlines() if line.strip()]

    t0 = time.perf_counter()
    pipeline = KPipeline(lang_code="a", device=device)
    load_seconds = time.perf_counter() - t0

    # Warmup tiny call excluded from main RTF measurement? Keep transparent: record both!
    sr = 24000
    all_audio: list[np.ndarray] = []
    seg_metrics = []
    gen_start = time.perf_counter()
    for idx, seg in enumerate(segments, start=1):
        st = time.perf_counter()
        chunks = []
        for _, _, audio in pipeline(seg, voice=voice, speed=1.0):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(arr.astype(np.float32))
        seg_audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        seg_elapsed = time.perf_counter() - st
        seg_dur = len(seg_audio) / sr
        seg_path = out_dir / f"kokoro_{device}_seg_{idx:03d}.wav"
        sf.write(str(seg_path), seg_audio, sr)
        all_audio.append(seg_audio)
        # 0.25s natural pause between segments
        all_audio.append(np.zeros(int(sr * 0.25), dtype=np.float32))
        seg_metrics.append(
            {
                "segment": idx,
                "text": seg,
                "elapsed_s": round(seg_elapsed, 3),
                "audio_s": round(seg_dur, 3),
                "rtf": round(seg_elapsed / seg_dur, 3) if seg_dur > 0 else None,
            }
        )
    gen_seconds = time.perf_counter() - gen_start

    full = np.concatenate(all_audio[:-1]) if all_audio else np.zeros(0, dtype=np.float32)
    full_path = out_dir / f"kokoro_{device}_full.wav"
    sf.write(str(full_path), full, sr)
    audio_seconds = len(full) / sr
    peak_amp = float(np.max(np.abs(full))) if len(full) else 0.0

    del pipeline
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "model": "hexgrad/Kokoro-82M",
        "license": "Apache-2.0",
        "voice": voice,
        "device": device,
        "sample_rate": sr,
        "load_seconds": round(load_seconds, 3),
        "generation_seconds": round(gen_seconds, 3),
        "audio_seconds": round(audio_seconds, 3),
        "rtf": round(gen_seconds / audio_seconds, 3) if audio_seconds > 0 else None,
        "peak_amp": round(peak_amp, 4),
        "clipped": peak_amp >= 0.999,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "output_wav": str(full_path),
        "segments": seg_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--voice", default="am_michael")
    parser.add_argument("--script", type=Path, default=Path("benchmarks/m1_script.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/m1_benchmark/kokoro"))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    result = run_benchmark(args.device, args.script, args.out_dir, args.voice)
    print(json.dumps(result, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

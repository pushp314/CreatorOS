"""M1 voice benchmark for Qwen3-TTS (Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice, Apache 2.0)."""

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
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024.0


def parse_dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--speaker", default="Ryan")
    parser.add_argument(
        "--instruct",
        default="Speak clearly, confidently, and conversationally like a cybersecurity technical presenter.",
    )
    parser.add_argument("--script", type=Path, default=Path("benchmarks/m1_script.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/m1_benchmark/qwen3_0.6b"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--max-segments", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from qwen_tts import Qwen3TTSModel

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = args.script.read_text(encoding="utf-8").strip()
    segments = [line.strip() for line in text.splitlines() if line.strip()]
    if args.max_segments > 0:
        segments = segments[: args.max_segments]

    dtype = parse_dtype(args.dtype)
    device_map = args.device

    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=device_map,
        dtype=dtype,
    )
    load_seconds = time.perf_counter() - t0

    supported_speakers = None
    if hasattr(model, "get_supported_speakers"):
        try:
            supported_speakers = model.get_supported_speakers()
        except Exception:
            supported_speakers = None

    speaker = args.speaker
    if supported_speakers and speaker not in supported_speakers:
        speaker = supported_speakers[0]

    all_audio: list[np.ndarray] = []
    seg_metrics = []
    sample_rate = 24000
    gen_start = time.perf_counter()

    for idx, seg in enumerate(segments, start=1):
        st = time.perf_counter()
        wavs, sr = model.generate_custom_voice(
            text=seg,
            language="English",
            speaker=speaker,
            instruct=args.instruct,
        )
        if args.device == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        seg_elapsed = time.perf_counter() - st
        sample_rate = int(sr)
        arr = np.asarray(wavs[0], dtype=np.float32).squeeze()
        seg_dur = len(arr) / sample_rate
        seg_path = args.out_dir / f"qwen3_{args.device}_{args.dtype}_seg_{idx:03d}.wav"
        sf.write(str(seg_path), arr, sample_rate)
        all_audio.append(arr)
        all_audio.append(np.zeros(int(sample_rate * 0.25), dtype=np.float32))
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
    full_path = args.out_dir / f"qwen3_{args.device}_{args.dtype}_full.wav"
    sf.write(str(full_path), full, sample_rate)
    audio_seconds = len(full) / sample_rate
    peak_amp = float(np.max(np.abs(full))) if len(full) else 0.0

    result = {
        "model": args.model,
        "license": "Apache-2.0",
        "speaker": speaker,
        "supported_speakers": supported_speakers,
        "device": args.device,
        "dtype": args.dtype,
        "sample_rate": sample_rate,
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

    del model
    gc.collect()
    if args.device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print(json.dumps(result, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

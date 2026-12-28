"""Render Level 1 animated character + audio lip-sync demo (midnight-mirror-002-animated).

Reuses the verified Kokoro-82M WAV masters from midnight-mirror-001 (leaves Video #1 untouched).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from creatoros.config import OUTPUT_DIR
from creatoros.qa import run_qa
from creatoros.renderer import build_final_video
from creatoros.subtitles import align_segments_words, write_srt_and_ass


def main() -> None:
    t0 = time.perf_counter()
    src_dir = OUTPUT_DIR / "midnight-mirror-001"
    out_dir = OUTPUT_DIR / "midnight-mirror-002-animated"
    audio_dir = out_dir / "audio"
    visual_dir = out_dir / "visuals"
    cache_dir = out_dir / ".cache"
    log_dir = out_dir / "logs"
    for d in (out_dir, audio_dir, visual_dir, cache_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy existing WAV masters + BGM + still visuals (for hybrid opening/closing scenes)
    for f in (src_dir / "audio").glob("*.wav"):
        shutil.copy2(f, audio_dir / f.name)
    for f in (src_dir / "visuals").glob("*.png"):
        shutil.copy2(f, visual_dir / f.name)

    tts_manifest = json.loads((src_dir / "audio" / "tts_manifest.json").read_text(encoding="utf-8"))
    # Rewrite wav_path to point to local audio_dir
    for seg in tts_manifest["segments"]:
        seg["wav_path"] = str(audio_dir / f"{seg['id']}.wav")

    # Re-align subtitles with the 3:14 formatting fix applied!
    words = align_segments_words(tts_manifest["segments"], model_size="tiny.en", device="cpu", compute_type="int8")
    keywords = {
        "3:14", "mirror", "reflection", "half", "second", "breathing",
        "blink", "late", "smiled", "closer", "glass", "wins", "slow",
    }
    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    write_srt_and_ass(words, srt_path, ass_path, out_dir / "alignment.json", keywords=keywords)

    # Hybrid cinematic mix: animated talking narrator on scenes 1, 3, 5 + eerie atmospheric scenes 2, 4, 6
    scenes = [
        {"id": "scene_001", "mode": "animated_character", "theme": "dark_storyteller", "eerie_mode": False, "freeze_blink": False},
        {"id": "scene_002", "mode": "still", "motion": "pan_down"},
        {"id": "scene_003", "mode": "animated_character", "theme": "cold_hall", "eerie_mode": False, "freeze_blink": False},
        {"id": "scene_004", "mode": "still", "motion": "zoom_in_tense"},
        {"id": "scene_005", "mode": "animated_character", "theme": "crimson_twist", "eerie_mode": True, "freeze_blink": True},
        {"id": "scene_006", "mode": "still", "motion": "zoom_out_slow"},
    ]

    log_file = log_dir / "rendering.log"
    log_file.write_text("", encoding="utf-8")
    render_info = build_final_video(
        scenes=scenes,
        audio_dir=audio_dir,
        visual_dir=visual_dir,
        bgm_path=audio_dir / "horror_bed.wav",
        ass_path=ass_path,
        out_mp4=out_dir / "final.mp4",
        thumbnail_path=out_dir / "thumbnail.jpg",
        cache_dir=cache_dir,
        log_file=log_file,
        width=1080,
        height=1920,
        fps=30,
        bgm_volume=0.34,
        thumbnail_time_s=35.5,
    )
    qa = run_qa(out_dir / "final.mp4", min_duration=38.0, max_duration=52.0)
    meta = {
        "project": "midnight-mirror-002-animated",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "render": render_info,
        "qa": qa,
    }
    (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

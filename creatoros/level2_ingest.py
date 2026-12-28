"""Ingest Level 2 (MuseTalk/LivePortrait) MP4 clips from Kaggle into CreatorOS.

Usage:
    .venv-core/bin/python -m creatoros.level2_ingest \
        --zip /path/to/level2_clips.zip \
        --base-project midnight-mirror-001 \
        --out-project midnight-mirror-003-photoreal
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from loguru import logger

from creatoros.config import OUTPUT_DIR, resolve_ffprobe
from creatoros.qa import run_qa
from creatoros.renderer import build_final_video


def _validate_clip(path: Path) -> dict:
    ffprobe = resolve_ffprobe()
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    info = json.loads(proc.stdout)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        raise ValueError(f"No video stream in {path}")
    return {
        "file": path.name,
        "width": int(v["width"]),
        "height": int(v["height"]),
        "duration": round(float(info["format"]["duration"]), 3),
        "codec": v.get("codec_name"),
    }


def ingest_and_render(zip_path: Path, base_project: str, out_project: str) -> dict:
    t0 = time.perf_counter()
    src_dir = OUTPUT_DIR / base_project
    out_dir = OUTPUT_DIR / out_project
    audio_dir = out_dir / "audio"
    visual_dir = out_dir / "visuals"
    incoming_dir = out_dir / "incoming_level2"
    cache_dir = out_dir / ".cache"
    log_dir = out_dir / "logs"
    for d in (out_dir, audio_dir, visual_dir, incoming_dir, cache_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract zip safely (no path traversal)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            if not name or member.is_dir():
                continue
            if not name.endswith((".mp4", ".png", ".jpg", ".json")):
                continue
            target = incoming_dir / name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    # 2. Validate clips
    validated = {}
    for mp4 in sorted(incoming_dir.glob("scene_*.mp4")):
        meta = _validate_clip(mp4)
        sid = mp4.stem
        shutil.copy2(mp4, visual_dir / mp4.name)
        validated[sid] = meta
        logger.info(f"Validated {mp4.name}: {meta['width']}x{meta['height']} {meta['duration']}s ({meta['codec']})")

    if not validated:
        raise RuntimeError(f"No scene_*.mp4 clips found inside {zip_path}")

    # 3. Copy master audio, stills (for fallback/hybrid scenes), and verified subtitles
    for f in (src_dir / "audio").glob("*.wav"):
        shutil.copy2(f, audio_dir / f.name)
    for f in (src_dir / "visuals").glob("*.png"):
        shutil.copy2(f, visual_dir / f.name)
    for fname in ("subtitles.srt", "subtitles.ass", "alignment.json", "script.txt"):
        if (src_dir / fname).is_file():
            shutil.copy2(src_dir / fname, out_dir / fname)

    # Prefer fixed 3:14 subtitles from midnight-mirror-002-animated if available
    v2_sub = OUTPUT_DIR / "midnight-mirror-002-animated"
    if (v2_sub / "subtitles.ass").is_file():
        for fname in ("subtitles.srt", "subtitles.ass", "alignment.json"):
            if (v2_sub / fname).is_file():
                shutil.copy2(v2_sub / fname, out_dir / fname)

    proj = json.loads((src_dir / "project.json").read_text(encoding="utf-8"))
    scenes = []
    for sc in proj["scenes"]:
        sid = sc["id"]
        if sid in validated:
            scenes.append({"id": sid, "mode": "video_clip", "clip_path": str(visual_dir / f"{sid}.mp4")})
        else:
            scenes.append({"id": sid, "mode": "still", "motion": sc.get("motion", "zoom_in_slow")})

    log_file = log_dir / "rendering.log"
    log_file.write_text("", encoding="utf-8")
    render_info = build_final_video(
        scenes=scenes,
        audio_dir=audio_dir,
        visual_dir=visual_dir,
        bgm_path=audio_dir / "horror_bed.wav",
        ass_path=out_dir / "subtitles.ass",
        out_mp4=out_dir / "final.mp4",
        thumbnail_path=out_dir / "thumbnail.jpg",
        cache_dir=cache_dir,
        log_file=log_file,
        width=int(proj.get("width", 1080)),
        height=int(proj.get("height", 1920)),
        fps=int(proj.get("fps", 30)),
        bgm_volume=float(proj.get("bgm_volume", 0.34)),
        thumbnail_time_s=35.5,
    )
    qa = run_qa(
        out_dir / "final.mp4",
        expected_width=int(proj.get("width", 1080)),
        expected_height=int(proj.get("height", 1920)),
        expected_fps=int(proj.get("fps", 30)),
        min_duration=float(proj.get("min_duration", 35.0)),
        max_duration=float(proj.get("max_duration", 55.0)),
    )
    meta = {
        "project": out_project,
        "level": "level2_photoreal_lip_sync",
        "ingested_clips": validated,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "render": render_info,
        "qa": qa,
    }
    (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True, help="Path to level2_clips.zip from Kaggle")
    parser.add_argument("--base-project", default="midnight-mirror-001")
    parser.add_argument("--out-project", default="midnight-mirror-003-photoreal")
    args = parser.parse_args()
    result = ingest_and_render(args.zip, args.base_project, args.out_project)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

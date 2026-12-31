"""End-to-end CreatorOS Media Engine CLI pipeline (runs in .venv-core)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from loguru import logger

from creatoros.audio_fx import generate_horror_bed
from creatoros.config import OUTPUT_DIR, VOICE_PROFILES
from creatoros.qa import run_qa
from creatoros.render_sandbox import archive_project_output
from creatoros.renderer import build_final_video
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments
from creatoros.visuals import render_scene


def run_project(project_json_path: Path, *, device: str = "mps", archive_to_sandbox: bool = False) -> dict:
    t_start = time.perf_counter()
    proj = json.loads(project_json_path.read_text(encoding="utf-8"))
    name = proj["project_name"]
    out_dir = OUTPUT_DIR / name
    audio_dir = out_dir / "audio"
    visual_dir = out_dir / "visuals"
    cache_dir = out_dir / ".cache"
    log_dir = out_dir / "logs"
    for d in (out_dir, audio_dir, visual_dir, cache_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "rendering.log"
    log_file.write_text("", encoding="utf-8")

    # Preserve input manifest & full plain script
    shutil.copy2(project_json_path, out_dir / "project.json")
    full_script = "\n\n".join(sc["narration"].strip() for sc in proj["scenes"])
    (out_dir / "script.txt").write_text(full_script + "\n", encoding="utf-8")

    profile = VOICE_PROFILES[proj["voice_profile"]]
    width = int(proj.get("width", 1080))
    height = int(proj.get("height", 1920))
    fps = int(proj.get("fps", 30))

    # Stage 1: Voice generation (isolated subprocess so RAM is 100% reclaimed)
    tts_summary = synthesize_project_segments(
        proj["scenes"], profile, audio_dir, device=device
    )

    # Calculate twist timestamp from actual segment durations
    twist_scene_id = proj.get("twist_scene_id")
    twist_time_s = 30.0
    elapsed = 0.0
    for seg_info in tts_summary["segments"]:
        if seg_info["id"] == twist_scene_id:
            twist_time_s = elapsed
            break
        elapsed += seg_info["duration"]
    total_voice_s = sum(s["duration"] for s in tts_summary["segments"])

    # Stage 2: Visual scene generation (1.2x oversampled PNGs for smooth zoompan)
    t_vis = time.perf_counter()
    for sc in proj["scenes"]:
        img_out = visual_dir / f"{sc['id']}.png"
        render_scene(sc["visual_kind"], img_out, width=1296, height=2304)
    vis_seconds = round(time.perf_counter() - t_vis, 3)
    logger.info(f"Generated {len(proj['scenes'])} scenes in {vis_seconds:.2f}s")

    # Stage 3: Per-segment word-level alignment via faster-whisper (zero skipped intros!)
    t_sub = time.perf_counter()
    words = align_segments_words(
        tts_summary["segments"],
        model_size=proj.get("whisper_model", "tiny.en"),
        device="cpu",
        compute_type="int8",
    )
    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    write_srt_and_ass(
        words,
        srt_path,
        ass_path,
        out_dir / "alignment.json",
        width=width,
        height=height,
        font_name=proj.get("subtitle_font", "Georgia"),
        font_size=int(proj.get("subtitle_font_size", 62)),
        keywords=set(proj.get("keywords", [])),
    )
    sub_seconds = round(time.perf_counter() - t_sub, 3)

    # Stage 4: Synthesize original copyright-safe horror ambient drone & sting
    bgm_path = audio_dir / "horror_bed.wav"
    generate_horror_bed(bgm_path, duration_s=total_voice_s + 2.0, twist_time_s=twist_time_s)

    # Stage 5: Pure-FFmpeg final render (cached scene clips + ducking + loudnorm + ASS)
    t_ren = time.perf_counter()
    out_mp4 = out_dir / "final.mp4"
    thumb_path = out_dir / "thumbnail.jpg"
    render_info = build_final_video(
        proj["scenes"],
        audio_dir,
        visual_dir,
        bgm_path,
        ass_path,
        out_mp4,
        thumb_path,
        cache_dir,
        log_file,
        width=width,
        height=height,
        fps=fps,
        bgm_volume=float(proj.get("bgm_volume", 0.34)),
        thumbnail_time_s=twist_time_s + 1.5,
    )
    ren_seconds = round(time.perf_counter() - t_ren, 3)

    # Stage 6: Automated QA
    qa_result = run_qa(
        out_mp4,
        expected_width=width,
        expected_height=height,
        expected_fps=fps,
        min_duration=float(proj.get("min_duration", 35.0)),
        max_duration=float(proj.get("max_duration", 55.0)),
    )

    metadata = {
        "project_name": name,
        "title": proj["title"],
        "voice_profile": profile.name,
        "tts_provider": profile.provider,
        "tts_model": tts_summary["model"],
        "tts_license": tts_summary["license"],
        "tts_seconds": tts_summary["elapsed_seconds"],
        "visuals_seconds": vis_seconds,
        "subtitles_seconds": sub_seconds,
        "render_seconds": ren_seconds,
        "total_pipeline_seconds": round(time.perf_counter() - t_start, 3),
        "twist_time_s": round(twist_time_s, 3),
        "render": render_info,
        "qa": qa_result,
    }
    meta_path = out_dir / "render_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if archive_to_sandbox:
        try:
            metadata["sandbox_archive"] = archive_project_output(
                name,
                result="Passed" if qa_result["passed"] else "Failed",
                tag_secondary="Kokoro TTS" if profile.provider == "kokoro" else "Qwen3 TTS",
            )
        except Exception as exc:
            logger.warning(f"Render Sandbox archiving skipped for {name}: {exc}")
            metadata["sandbox_archive"] = {"status": "error", "error": str(exc)}
    logger.success(
        f"Pipeline finished in {metadata['total_pipeline_seconds']:.2f}s | "
        f"duration={qa_result['format_duration_s']}s | size={qa_result['file_size_mb']} MB | "
        f"QA passed={qa_result['passed']}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--archive-sandbox", action="store_true", help="Copy rendered final.mp4 into Render Sandbox.")
    args = parser.parse_args()
    meta = run_project(args.project, device=args.device, archive_to_sandbox=args.archive_sandbox)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

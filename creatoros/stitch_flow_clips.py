"""One-command stitcher for Pushp's 3x10s Google Flow (Veo) anime fight MP4s.

Drop `clip1.mp4`, `clip2.mp4`, `clip3.mp4` into `output/ash-and-thunder-flow/clips/`, then run:
    .venv-core/bin/python -m creatoros.stitch_flow_clips --project ash-and-thunder-flow

Automatically applies tightened `anime_fx.py` (animate-on-twos, sparse speed lines, 2-frame
impact flashes, shake, letterbox), stitches seamlessly, layers our epic taiko/blade/lightning
score (OR preserves Flow's native audio if `--keep-flow-audio`), adds -14 LUFS mastering,
and runs 11/11 QA.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from loguru import logger

from creatoros.anime_fx import apply_anime_fx
from creatoros.ash_and_thunder import TRAILER_SCENES, _synth_trailer_score
from creatoros.config import AUDIO_SAMPLE_RATE, OUTPUT_DIR, resolve_ffmpeg, resolve_ffprobe
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="ash-and-thunder-flow")
    p.add_argument("--keep-flow-audio", action="store_true", help="Keep Veo's native clip audio instead of replacing with procedural trailer score.")
    p.add_argument("--step-fps", type=int, default=12, help="Use 12 for animate-on-twos anime snap, or 24 for smoother Veo motion.")
    args = p.parse_args()

    proj_dir = OUTPUT_DIR / args.project
    clips_dir = proj_dir / "clips"
    fx_dir = proj_dir / "fx_clips"
    fx_dir.mkdir(parents=True, exist_ok=True)
    clips = [clips_dir / f"clip{i}.mp4" for i in (1, 2, 3)]
    missing = [str(c) for c in clips if not c.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Google Flow clips: {missing}")

    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()

    fx_configs = [
        {"impact": [2.2, 6.0], "speed": [[2.2, 9.5]], "lb": [[0.0, 10.0]]},
        {"impact": [4.5, 7.8], "speed": [[2.0, 8.8]], "lb": [[0.0, 10.0]]},
        {"impact": [3.5], "speed": [[1.2, 6.5]], "lb": [[0.0, 10.0]]},
    ]

    fx_paths: list[Path] = []
    timeline: list[dict] = []
    cursor = 0.0
    for idx, (clip, cfg) in enumerate(zip(clips, fx_configs), start=1):
        out_fx = fx_dir / f"clip{idx}_fx.mp4"
        dur = probe_duration(clip, ffprobe)
        apply_anime_fx(
            clip, out_fx,
            width=1080, height=1920,
            step_fps=args.step_fps, out_fps=30,
            impact_times_s=[t for t in cfg["impact"] if t < dur - 0.1],
            speedline_windows_s=[(a, min(b, dur)) for a, b in cfg["speed"] if a < dur],
            letterbox_windows_s=[(0.0, dur)],
            with_sfx=False,
        )
        fx_paths.append(out_fx)
        timeline.append({"id": f"t{idx}", "start": cursor, "end": cursor + dur, "duration": dur, "impact": [t for t in cfg["impact"] if t < dur - 0.1]})
        cursor += dur

    v_list = fx_dir / "v.txt"
    v_list.write_text("".join(f"file '{c.resolve()}'\n" for c in fx_paths), encoding="utf-8")
    raw_concat = proj_dir / "flow_concat.mp4"
    subprocess.run(wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(raw_concat)], eco), env=build_eco_env(eco), check=True)

    final_mp4 = proj_dir / "final_flow_master.mp4"
    if args.keep_flow_audio:
        # Extract & concat native Flow audio tracks, normalize to -14 LUFS
        a_list = fx_dir / "a.txt"
        aud_parts = []
        for idx, clip in enumerate(clips, start=1):
            aw = fx_dir / f"clip{idx}.wav"
            subprocess.run(wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(clip), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(aw)], eco), env=build_eco_env(eco), check=True)
            aud_parts.append(aw)
        a_list.write_text("".join(f"file '{w.resolve()}'\n" for w in aud_parts), encoding="utf-8")
        score_wav = proj_dir / "flow_native_audio.wav"
        subprocess.run(wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(score_wav)], eco), env=build_eco_env(eco), check=True)
    else:
        score_wav = _synth_trailer_score(proj_dir / "flow_trailer_score.wav", timeline, cursor)

    tmp = proj_dir / "final_flow.tmp.mp4"
    subprocess.run(wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(raw_concat), "-i", str(score_wav),
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
        "-shortest", "-movflags", "+faststart", str(tmp),
    ], eco), env=build_eco_env(eco), check=True)
    os.replace(tmp, final_mp4)
    raw_concat.unlink(missing_ok=True)
    qa = run_qa(final_mp4, expected_width=1080, expected_height=1920, expected_fps=30, min_duration=10.0, max_duration=60.0)
    logger.success(f"[stitch_flow] READY: {final_mp4} ({qa['format_duration_s']}s, {qa['file_size_mb']} MB, LUFS={qa['integrated_lufs']}, QA={qa['passed']})")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()

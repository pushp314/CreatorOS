"""Story-Cut Engine: Rapid 2-4s vertical Shorts combining local MLX art + animated UI + FX + SFX.

Usage:
    .venv-core/bin/python -m creatoros.story_cut --project projects/last-signal-001/project.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from loguru import logger

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, OUTPUT_DIR, ROOT_DIR, VOICE_PROFILES, resolve_ffmpeg, resolve_ffprobe, resolve_model_license
from creatoros.cutout import is_cutout_ready, render_cutout_title_clip
from creatoros.fx_overlays import render_image_fx_clip
from creatoros.maritime_ui import render_maritime_ui_scene
from creatoros.mlx_image_gen import generate_batch_mlx
from creatoros.packager import generate_packaging
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from creatoros.sfx_engine import generate_story_soundbed
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments
from creatoros.ui_scenes import render_ui_scene


def _run_ffmpeg(cmd: list[str], log_file: Path) -> None:
    eco = load_active_eco_profile()
    # Inject thread cap right after executable path so FFmpeg obeys Eco-Cap CPU budget
    if len(cmd) >= 2 and "-threads" not in cmd:
        cmd = [cmd[0], *ffmpeg_thread_args(eco), *cmd[1:]]
    proc = subprocess.run(wrap_command(cmd, eco), env=build_eco_env(eco), capture_output=True, text=True, timeout=300, check=False)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n{proc.stderr or ''}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr[-1500:]}")


def _escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def run_story_cut(project_json_path: Path, *, device: str = "mps", progress_cb=None) -> dict:
    def _emit(msg: str, stage: str = "render") -> None:
        if progress_cb:
            try:
                progress_cb(msg, stage)
            except Exception:
                pass
    t0 = time.perf_counter()
    proj = json.loads(project_json_path.read_text(encoding="utf-8"))
    name = proj["project_name"]
    out_dir = OUTPUT_DIR / name
    audio_dir = out_dir / "audio"
    visual_dir = out_dir / "visuals"
    clips_dir = out_dir / "clips"
    log_dir = out_dir / "logs"
    for d in (out_dir, audio_dir, visual_dir, clips_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "rendering.log"
    log_file.write_text("", encoding="utf-8")

    shutil.copy2(project_json_path, out_dir / "project.json")
    full_script = "\n\n".join(sc["narration"].strip() for sc in proj["scenes"])
    (out_dir / "script.txt").write_text(full_script + "\n", encoding="utf-8")

    width = int(proj.get("width", 1080))
    height = int(proj.get("height", 1920))
    fps = int(proj.get("fps", 30))
    profile = VOICE_PROFILES[proj.get("voice_profile", "storyteller")]
    bible_path = ROOT_DIR / proj["character_bible"] if proj.get("character_bible") else None

    # Stage 1: Kokoro-82M voiceover (subprocess exits immediately -> 100% RAM freed for mflux!)
    _emit("Synthesizing narration voiceover (Kokoro-82M)...", "tts")
    tts_summary = synthesize_project_segments(proj["scenes"], profile, audio_dir, device=device)

    # Stage 2: Generate MLX stills in ONE chunked low-RAM batch (evicts T5+CLIP once encoded!)
    _emit("Generating visual scenes locally (MLX)...", "generate")
    t_img = time.perf_counter()
    global_ref = proj.get("reference_image")
    global_ref_path = str(ROOT_DIR / global_ref) if (global_ref and not Path(global_ref).is_absolute()) else global_ref
    global_strength = float(proj.get("reference_strength", 0.35))
    batch_items = []
    for sc in proj["scenes"]:
        if sc["kind"] in ("mlx_image", "talking_scene"):
            reuse_img = sc.get("reuse_image")
            if reuse_img:
                rpath = ROOT_DIR / reuse_img if not Path(reuse_img).is_absolute() else Path(reuse_img)
                if rpath.is_file():
                    logger.info(f"Reusing saved library frame for {sc['id']}: {rpath.name}")
                    shutil.copy2(rpath, visual_dir / f"{sc['id']}.png")
                    continue
            ref_p = sc.get("image_path") or global_ref_path
            if ref_p and not Path(ref_p).is_absolute():
                ref_p = str(ROOT_DIR / ref_p)
            raw_edit_refs = sc.get("edit_refs") or []
            edit_refs = [str(ROOT_DIR / r) if not Path(r).is_absolute() else r for r in raw_edit_refs]
            batch_items.append({
                "prompt": sc["prompt"],
                "out_path": visual_dir / f"{sc['id']}.png",
                "seed": int(sc.get("seed", 4096)),
                "width": int(sc.get("gen_width", 576)),
                "height": int(sc.get("gen_height", 1024)),
                "steps": int(sc.get("steps", 8 if str(proj.get("mlx_model", "schnell")).startswith("anima") else 4)),
                "image_path": ref_p,
                "image_strength": float(sc.get("image_strength", global_strength)),
                "edit_refs": edit_refs,
            })
    if batch_items:
        generate_batch_mlx(
            batch_items,
            character_bible_path=bible_path,
            quantize=int(proj.get("quantize", 4)),
            model=str(proj.get("mlx_model", "schnell")),
            vae_tile_size=int(proj.get("vae_tile_size", 256)),
        )
    img_seconds = round(time.perf_counter() - t_img, 2)

    # Stage 3: Per-segment Whisper alignment -> rounded dark pill ASS subtitles
    _emit("Aligning word-level subtitles (Whisper)...", "subtitles")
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
        font_name=proj.get("subtitle_font", "Helvetica Neue"),
        font_size=int(proj.get("subtitle_font_size", 56)),
        keywords=set(proj.get("keywords", [])),
        style=proj.get("subtitle_style", "pill"),
    )
    sub_seconds = round(time.perf_counter() - t_sub, 2)

    # Stage 4: Render each rapid-cut clip (30 FPS UI animation OR animated FX still)
    t_ren = time.perf_counter()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()
    scene_clips: list[Path] = []
    voice_parts: list[Path] = []
    sfx_events: list[dict] = []
    cursor = 0.0
    timeline = []

    for sc in proj["scenes"]:
        sid = sc["id"]
        wav_in = audio_dir / f"{sid}.wav"
        dur_s = probe_duration(wav_in, ffprobe)
        frame_count = math.ceil(round(dur_s * AUDIO_SAMPLE_RATE) * fps / AUDIO_SAMPLE_RATE)
        exact_dur = frame_count / fps

        # Pad audio to exact video frame duration at 48kHz stereo PCM
        wav_48 = clips_dir / f"{sid}.wav"
        _run_ffmpeg(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(wav_in), "-af", "apad", "-t", f"{exact_dur:.6f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_48)],
            log_file,
        )
        voice_parts.append(wav_48)

        _emit(f"Rendering clip {sid} ({sc['kind']})...", "render")
        clip_out = clips_dir / f"{sid}.mp4"
        if sc["kind"] == "ui_scene":
            render_ui_scene(sc, clip_out, exact_dur, width=width, height=height, fps=fps)
        elif sc["kind"] == "maritime_ui":
            render_maritime_ui_scene(sc, clip_out, exact_dur, wav_path=wav_48, width=width, height=height, fps=fps)
        elif sc["kind"] == "talking_scene":
            mflux_py = ROOT_DIR / ".venv-mflux" / "bin" / "python"
            t_cmd = [
                str(mflux_py), "-m", "creatoros.talking_scene",
                "--image", str(visual_dir / f"{sid}.png"),
                "--out", str(clip_out),
                "--wav", str(wav_48),
                "--duration", f"{exact_dur:.4f}",
                "--spec-json", json.dumps(sc),
            ]
            eco_p = load_active_eco_profile()
            res_t = subprocess.run(wrap_command(t_cmd, eco_p), cwd=str(ROOT_DIR), env=build_eco_env(eco_p), capture_output=True, text=True, timeout=180, check=False)
            if res_t.returncode != 0:
                logger.warning(f"talking_scene failed on {sid}, falling back to flat FX: {res_t.stderr[-400:]}")
                render_image_fx_clip(visual_dir / f"{sid}.png", clip_out, exact_dur, width=width, height=height, fps=fps, motion=sc.get("motion", "zoom_in_slow"), rain=bool(sc.get("rain", False)))
        elif sc["kind"] == "mlx_image":
            title_behind = str(sc.get("title_behind", "")).strip()
            use_cutout = bool(sc.get("cutout", False) or title_behind) and is_cutout_ready()
            use_parallax = bool(sc.get("parallax", proj.get("parallax", False))) and not use_cutout
            if use_cutout:
                try:
                    render_cutout_title_clip(
                        visual_dir / f"{sid}.png",
                        clip_out,
                        exact_dur,
                        title_behind=title_behind,
                        title_color=str(sc.get("title_color", "#38bdf8")),
                        width=width,
                        height=height,
                        fps=fps,
                        rain=bool(sc.get("rain", False)),
                        shake=bool(sc.get("shake", False)),
                        flicker=bool(sc.get("flicker", False)),
                        impact_flash=bool(sc.get("impact_flash", False)),
                    )
                except Exception as exc:
                    logger.warning(f"BiRefNet cutout clip failed on {sid}, falling back: {exc}")
                    use_cutout = False
                    use_parallax = bool(sc.get("parallax", proj.get("parallax", False)))
            if not use_cutout and use_parallax:
                mflux_py = ROOT_DIR / ".venv-mflux" / "bin" / "python"
                p_cmd = [
                    str(mflux_py), "-m", "creatoros.depth_parallax",
                    "--mode", "clip",
                    "--image", str(visual_dir / f"{sid}.png"),
                    "--out", str(clip_out),
                    "--duration", f"{exact_dur:.4f}",
                    "--width", str(width), "--height", str(height), "--fps", str(fps),
                    "--motion", sc.get("motion", "zoom_in_fast"),
                ]
                if sc.get("rain"):
                    p_cmd.append("--rain")
                if sc.get("shake"):
                    p_cmd.append("--shake")
                if sc.get("flicker"):
                    p_cmd.append("--flicker")
                if sc.get("impact_flash"):
                    p_cmd.append("--impact-flash")
                eco_p = load_active_eco_profile()
                res_p = subprocess.run(wrap_command(p_cmd, eco_p), cwd=str(ROOT_DIR), env=build_eco_env(eco_p), capture_output=True, text=True, timeout=180, check=False)
                if res_p.returncode != 0:
                    logger.warning(f"Parallax failed on {sid}, falling back to flat FX: {res_p.stderr[-400:]}")
                    use_parallax = False
            if not use_cutout and not use_parallax:
                render_image_fx_clip(
                    visual_dir / f"{sid}.png",
                    clip_out,
                    exact_dur,
                    width=width,
                    height=height,
                    fps=fps,
                    motion=sc.get("motion", "zoom_in_fast"),
                    rain=bool(sc.get("rain", False)),
                    shake=bool(sc.get("shake", False)),
                    flicker=bool(sc.get("flicker", False)),
                )
        else:
            raise ValueError(f"Unknown scene kind: {sc['kind']}")
        scene_clips.append(clip_out)

        if sc.get("sfx"):
            sfx_events.append({"kind": sc["sfx"], "time_s": round(cursor + float(sc.get("sfx_offset", 0.15)), 3)})

        timeline.append({"id": sid, "kind": sc["kind"], "start": round(cursor, 3), "duration": round(exact_dur, 3)})
        cursor += exact_dur

    total_dur = cursor

    # Stage 5: Stereo atmospheric bed + hallway reverb + timed SFX cues (multi-backend)
    bed_path = audio_dir / "story_soundbed.wav"
    sfx_info = generate_story_soundbed(
        bed_path,
        total_dur + 1.0,
        sfx_events,
        ambience=str(proj.get("ambience", "rain_night")),
        sfx_engine=str(proj.get("sfx_engine", "auto")),
    )

    # Stage 6: Concat + sidechain ducking + loudnorm (-14 LUFS) + rounded pill libass burn-in
    with tempfile.TemporaryDirectory(prefix="creatoros-sc-") as td:
        tmp = Path(td)
        vl = tmp / "v.txt"
        al = tmp / "a.txt"
        vl.write_text("".join(f"file '{p.resolve()}'\n" for p in scene_clips), encoding="utf-8")
        al.write_text("".join(f"file '{p.resolve()}'\n" for p in voice_parts), encoding="utf-8")
        assembled_v = tmp / "v.mp4"
        final_voice = audio_dir / "final_voice.wav"
        _run_ffmpeg([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(vl), "-c", "copy", str(assembled_v)], log_file)
        _run_ffmpeg([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(al), "-c", "copy", str(final_voice)], log_file)

        out_mp4 = out_dir / "final.mp4"
        tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
        ass_esc = _escape_filter_path(ass_path)
        fc = (
            f"[1:a]volume={float(proj.get('bgm_volume', 0.42)):.3f},aresample={AUDIO_SAMPLE_RATE}[bgm];"
            f"[0:a]asplit=2[vox_sc][vox_mix];"
            f"[bgm][vox_sc]sidechaincompress=threshold=0.03:ratio=4:attack=35:release=280:makeup=1.0[bgm_d];"
            f"[vox_mix][bgm_d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout];"
            f"[2:v]ass='{ass_esc}',{BT709_VIDEO_FILTER},format=yuv420p[vout]"
        )
        _run_ffmpeg(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(final_voice), "-i", str(bed_path), "-i", str(assembled_v),
                "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(tmp_mp4),
            ],
            log_file,
        )
        os.replace(tmp_mp4, out_mp4)

    thumb_t = min(max(1.0, float(proj.get("thumb_time_s", 5.0))), max(1.0, total_dur - 1.5))
    thumb_path = out_dir / "thumbnail.jpg"
    _run_ffmpeg([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{thumb_t:.2f}", "-i", str(out_mp4), "-frames:v", "1", "-q:v", "2", str(thumb_path)], log_file)
    ren_seconds = round(time.perf_counter() - t_ren, 2)

    qa = run_qa(
        out_mp4,
        expected_width=width,
        expected_height=height,
        expected_fps=fps,
        min_duration=float(proj.get("min_duration", 24.0)),
        max_duration=float(proj.get("max_duration", 48.0)),
    )
    mlx_model = str(proj.get("mlx_model", "schnell"))
    lic = resolve_model_license(mlx_model)
    # Propagate non-commercial restriction if an NC audio backend was explicitly selected
    eff_mode = "non_commercial" if (lic["mode"] == "non_commercial" or sfx_info.get("mode") == "non_commercial") else lic["mode"]
    eff_label = "NON-COMMERCIAL ONLY" if eff_mode == "non_commercial" else lic["label"]
    meta = {
        "project_name": name,
        "title": proj["title"],
        "engine": f"story-cut-v1 ({mlx_model} q4 + animated UI + FX + Kokoro)",
        "mlx_model": mlx_model,
        "sfx_backend": sfx_info.get("backend", "procedural_pro"),
        "ambience": sfx_info.get("ambience", "rain_night"),
        "license_mode": eff_mode,
        "license_label": eff_label,
        "license": lic["license"],
        "tts_seconds": tts_summary["elapsed_seconds"],
        "mlx_images_seconds": img_seconds,
        "subtitles_seconds": sub_seconds,
        "render_seconds": ren_seconds,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
        "timeline": timeline,
        "sfx_events": sfx_events,
        "output_mp4": str(out_mp4),
        "thumbnail_path": str(thumb_path),
        "qa": qa,
    }
    (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # Stage 7: Fast deterministic packaging + cover hook + seamless-loop check
    try:
        pack = generate_packaging(name, use_llm=False)
        meta["loop_score"] = pack["loop_check"]["score"]
        meta["loop_verdict"] = pack["loop_check"]["verdict"]
        (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Packaging step skipped: {exc}")
    logger.success(f"Story-Cut DONE in {meta['total_pipeline_seconds']}s | {qa['format_duration_s']}s | {qa['file_size_mb']} MB | QA={qa['passed']}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = parser.parse_args()
    print(json.dumps(run_story_cut(args.project, device=args.device), indent=2))


if __name__ == "__main__":
    main()

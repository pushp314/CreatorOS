"""Pure-FFmpeg revision-aware renderer (adapted from MoneyPrinterTurbo video_project.py, MIT).

Features:
- Content-addressed SHA-256 scene clip caching (unchanged scenes are never re-encoded).
- Smooth zoompan camera motion per scene locked to exact WAV sample/frame duration.
- Eerie micro fades between scenes + sidechaincompress BGM ducking + loudnorm (-14 LUFS).
- libass animated word-highlight subtitle burn-in + BT.709 color tagging + yuv420p +faststart.
- Automatic thumbnail extraction (thumbnail.jpg).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from loguru import logger

from creatoros.character_anim import render_animated_character_clip
from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, resolve_ffmpeg, resolve_ffprobe

RENDERER_VERSION = "creatoros-ffmpeg-v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _run_ffmpeg(cmd: list[str], log_file: Path, timeout: float = 300.0) -> str:
    # Restrict local file inputs to file/pipe protocols (MPT security pattern)
    secured: list[str] = []
    for arg in cmd:
        if arg == "-i":
            secured.extend(["-protocol_whitelist", "file,pipe"])
        secured.append(arg)
    proc = subprocess.run(secured, capture_output=True, text=True, timeout=timeout, check=False)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(secured)}\n")
        if proc.stderr:
            lf.write(proc.stderr + "\n")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr[-1500:]}")
    return proc.stdout


def probe_duration(path: Path, ffprobe: str | None = None) -> float:
    ffprobe = ffprobe or resolve_ffprobe()
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    val = float(proc.stdout.strip())
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"Invalid media duration for {path}: {val}")
    return val


def _zoompan_expr(motion: str, frames: int, out_w: int, out_h: int, fps: int) -> str:
    f = max(frames, 1)
    if motion == "zoom_in_slow":
        z = f"min(1.0+0.12*(on/{f}),1.12)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "zoom_out_slow":
        z = f"max(1.12-0.12*(on/{f}),1.0)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_down":
        z = "1.12"
        x = "iw/2-(iw/zoom/2)"
        y = f"(ih-ih/zoom)*(on/{f})"
    elif motion == "zoom_in_tense":
        z = f"min(1.0+0.18*(on/{f}),1.18)"
        x = "iw/2-(iw/zoom/2)"
        y = f"ih*0.36-(ih/zoom*0.36)"
    elif motion == "drift_up":
        z = "1.10"
        x = "iw/2-(iw/zoom/2)"
        y = f"(ih-ih/zoom)*(1.0-on/{f})"
    else:
        z = f"min(1.0+0.08*(on/{f}),1.08)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    return f"zoompan=z='{z}':x='{x}':y='{y}':d={f}:s={out_w}x{out_h}:fps={fps}"


def _escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def build_final_video(
    scenes: list[dict],
    audio_dir: Path,
    visual_dir: Path,
    bgm_path: Path,
    ass_path: Path,
    out_mp4: Path,
    thumbnail_path: Path,
    cache_dir: Path,
    log_file: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    bgm_volume: float = 0.28,
    thumbnail_time_s: float = 22.0,
) -> dict:
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # 1. Per-scene normalized audio + motion video clip (SHA-256 cached!)
    scene_clips: list[Path] = []
    voice_parts: list[Path] = []
    timeline = []
    cursor = 0.0

    for sc in scenes:
        sid = sc["id"]
        wav_in = audio_dir / f"{sid}.wav"
        img_in = visual_dir / f"{sid}.png"
        clip_in = Path(sc["clip_path"]) if sc.get("clip_path") else (visual_dir / f"{sid}.mp4")
        motion = sc.get("motion", "zoom_in_slow")
        mode = sc.get("mode", "still")

        duration_s = probe_duration(wav_in, ffprobe)
        sample_count = round(duration_s * AUDIO_SAMPLE_RATE)
        frame_count = math.ceil(sample_count * fps / AUDIO_SAMPLE_RATE)
        exact_dur = frame_count / fps

        src_hash = (
            _sha256_file(clip_in)
            if mode == "video_clip"
            else (_sha256_file(img_in) if (mode != "animated_character" and img_in.is_file()) else "")
        )
        fp = _fingerprint(
            [
                RENDERER_VERSION,
                sid,
                mode,
                sc.get("theme", ""),
                bool(sc.get("eerie_mode", False)),
                bool(sc.get("freeze_blink", False)),
                _sha256_file(wav_in),
                src_hash,
                motion,
                width,
                height,
                fps,
                exact_dur,
            ]
        )
        cached_clip = cache_dir / f"{sid}_{fp[:12]}.mp4"
        cached_wav = cache_dir / f"{sid}_{fp[:12]}.wav"

        if not cached_wav.is_file():
            _run_ffmpeg(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-i", str(wav_in),
                    "-af", "apad",
                    "-t", f"{exact_dur:.6f}",
                    "-ar", str(AUDIO_SAMPLE_RATE),
                    "-ac", "2",
                    "-c:a", "pcm_s16le",
                    str(cached_wav),
                ],
                log_file,
            )

        if not cached_clip.is_file():
            if mode == "video_clip":
                if not clip_in.is_file():
                    raise FileNotFoundError(f"Missing Level 2/3 video clip for {sid}: {clip_in}")
                fade_out_start = max(0.0, exact_dur - 0.30)
                vf = (
                    f"scale=w='max({width},2*ceil({height}*dar/2))':"
                    f"h='max({height},2*ceil({width}/dar/2))',"
                    f"crop={width}:{height},setsar=1,fps={fps},"
                    f"fade=t=in:st=0:d=0.30,fade=t=out:st={fade_out_start:.3f}:d=0.30,"
                    f"{BT709_VIDEO_FILTER},format=yuv420p"
                )
                logger.info(f"Conforming video_clip scene {sid} ({exact_dur:.2f}s) from {clip_in.name}...")
                tmp_clip = cached_clip.with_suffix(".tmp.mp4")
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-stream_loop", "-1",
                        "-i", str(clip_in),
                        "-an",
                        "-vf", vf,
                        "-t", f"{exact_dur:.6f}",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-bf", "0",
                        "-pix_fmt", "yuv420p", "-r", str(fps), "-movflags", "+faststart",
                        str(tmp_clip),
                    ],
                    log_file,
                )
                os.replace(tmp_clip, cached_clip)
            elif mode == "animated_character":
                render_animated_character_clip(
                    wav_in,
                    cached_clip,
                    width=width,
                    height=height,
                    fps=fps,
                    theme=sc.get("theme", "dark_storyteller"),
                    eerie_mode=bool(sc.get("eerie_mode", False)),
                    freeze_blink=bool(sc.get("freeze_blink", False)),
                    log_file=log_file,
                )
            else:
                zp = _zoompan_expr(motion, frame_count, width, height, fps)
                fade_out_start = max(0.0, exact_dur - 0.35)
                vf = (
                    f"{zp},"
                    f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_start:.3f}:d=0.35,"
                    f"{BT709_VIDEO_FILTER},format=yuv420p"
                )
                logger.info(f"Rendering scene {sid} ({exact_dur:.2f}s, {frame_count} frames, {motion})...")
                tmp_clip = cached_clip.with_suffix(".tmp.mp4")
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-i", str(img_in),
                        "-vf", vf,
                        "-t", f"{exact_dur:.6f}",
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-crf", "20",
                        "-bf", "0",
                        "-pix_fmt", "yuv420p",
                        "-r", str(fps),
                        "-movflags", "+faststart",
                        str(tmp_clip),
                    ],
                    log_file,
                )
                os.replace(tmp_clip, cached_clip)
        else:
            logger.info(f"Reusing cached scene {sid} ({cached_clip.name})")

        scene_clips.append(cached_clip)
        voice_parts.append(cached_wav)
        timeline.append(
            {
                "id": sid,
                "start": round(cursor, 3),
                "end": round(cursor + exact_dur, 3),
                "duration": round(exact_dur, 3),
                "motion": motion,
                "cached_clip": cached_clip.name,
            }
        )
        cursor += exact_dur

    total_duration = cursor

    # 2. Concat scene videos & master voice WAV cleanly
    with tempfile.TemporaryDirectory(prefix="creatoros-concat-") as tmp_dir:
        tmp = Path(tmp_dir)
        v_list = tmp / "videos.txt"
        a_list = tmp / "audios.txt"
        v_list.write_text("".join(f"file '{p.resolve()}'\n" for p in scene_clips), encoding="utf-8")
        a_list.write_text("".join(f"file '{p.resolve()}'\n" for p in voice_parts), encoding="utf-8")

        assembled_video = tmp / "assembled.mp4"
        final_voice = audio_dir / "final_voice.wav"
        _run_ffmpeg(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "concat", "-safe", "0", "-i", str(v_list),
                "-c", "copy",
                str(assembled_video),
            ],
            log_file,
        )
        _run_ffmpeg(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "concat", "-safe", "0", "-i", str(a_list),
                "-c", "copy",
                str(final_voice),
            ],
            log_file,
        )

        # 3. Mix voice + horror BGM with sidechaincompress ducking + EBU R128 loudnorm (-14 LUFS)
        #    and burn animated ASS subtitles via libass!
        ass_escaped = _escape_filter_path(ass_path)
        fc = (
            f"[1:a]volume={bgm_volume:.3f},aresample={AUDIO_SAMPLE_RATE}[bgm];"
            f"[0:a]asplit=2[vox_sc][vox_mix];"
            f"[bgm][vox_sc]sidechaincompress=threshold=0.03:ratio=5:attack=40:release=320:makeup=1.0[bgm_ducked];"
            f"[vox_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[aout];"
            f"[2:v]ass='{ass_escaped}',{BT709_VIDEO_FILTER},format=yuv420p[vout]"
        )
        tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
        logger.info("Final render: sidechain ducking + loudnorm (-14 LUFS) + libass burn-in...")
        _run_ffmpeg(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(final_voice),
                "-i", str(bgm_path),
                "-i", str(assembled_video),
                "-filter_complex", fc,
                "-map", "[vout]",
                "-map", "[aout]",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", str(AUDIO_SAMPLE_RATE),
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(tmp_mp4),
            ],
            log_file,
        )
        os.replace(tmp_mp4, out_mp4)

    # 4. Extract crisp vertical thumbnail.jpg
    thumb_t = min(max(1.0, thumbnail_time_s), max(1.0, total_duration - 2.0))
    _run_ffmpeg(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{thumb_t:.2f}",
            "-i", str(out_mp4),
            "-frames:v", "1",
            "-q:v", "2",
            str(thumbnail_path),
        ],
        log_file,
    )

    return {
        "renderer_version": RENDERER_VERSION,
        "ffmpeg_binary": ffmpeg,
        "total_duration": round(total_duration, 3),
        "width": width,
        "height": height,
        "fps": fps,
        "timeline": timeline,
        "output_mp4": str(out_mp4),
        "thumbnail_path": str(thumbnail_path),
        "final_voice_wav": str(audio_dir / "final_voice.wav"),
    }

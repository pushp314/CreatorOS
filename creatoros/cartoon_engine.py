"""Cartoon-Fable Shorts Engine ('Max_ATM_Sync' style, 100% original & local at ₹0).

Combines:
- 2-3 realistic moody night backgrounds generated locally via MLX FLUX.1 Schnell q4 (cached!)
- Crisp 30 FPS vector neon vending kiosk + typo-free dynamic screens
- Original 2D thick-inked stick-figure character with audio-driven lip sync, blinking, poses & stages
- Falling banknotes, sleep orbs, blinking shadow eyes, rain, neon rim light & camera zoom/shake
- Kokoro-82M voiceover + Faster-Whisper word-synced outlined captions + synthesized SFX + 11/11 QA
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

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw, ImageEnhance

from creatoros.cartoon_character import (
    draw_cash_pile,
    draw_falling_cash,
    draw_mina,
    draw_shadow_eyes,
    draw_sleep_orbs,
)
from creatoros.config import (
    AUDIO_SAMPLE_RATE,
    BT709_VIDEO_FILTER,
    OUTPUT_DIR,
    VOICE_PROFILES,
    resolve_ffmpeg,
    resolve_ffprobe,
    resolve_model_license,
)
from creatoros.kiosk_hud import draw_sleep_kiosk
from creatoros.mlx_image_gen import generate_batch_mlx
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments


def _run_ffmpeg(cmd: list[str], log_file: Path) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n{proc.stderr or ''}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr[-1500:]}")


def _escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _audio_envelope(wav_path: Path, fps: int, n_frames: int) -> list[float]:
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    hop = max(1, int(sr / fps))
    vals: list[float] = []
    for i in range(n_frames):
        seg = data[i * hop : (i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        vals.append(rms)
    peak = max(vals) if vals else 1.0
    if peak < 1e-4:
        return [0.0] * n_frames
    # Smooth lip-sync envelope
    out: list[float] = []
    prev = 0.0
    for v in vals:
        norm = min(1.0, (v / peak) * 1.35)
        sm = prev * 0.35 + norm * 0.65
        out.append(0.0 if sm < 0.08 else sm)
        prev = sm
    return out


def _synthesize_fable_soundbed(out_wav: Path, duration_s: float, sfx_events: list[dict]) -> Path:
    sr = AUDIO_SAMPLE_RATE
    n = int(sr * duration_s)
    rng = np.random.default_rng(2026)
    t = np.arange(n, dtype=np.float32) / sr

    # Subtle rainy night air + low atmospheric hum
    white_l = rng.standard_normal(n).astype(np.float32)
    white_r = rng.standard_normal(n).astype(np.float32)
    # Soft lowpass smoothing for rain shimmer
    kernel = np.ones(14, dtype=np.float32) / 14.0
    rain_l = np.convolve(white_l, kernel, mode="same") * 0.16
    rain_r = np.convolve(white_r, kernel, mode="same") * 0.16
    drone = (0.09 * np.sin(2 * np.pi * 48 * t) + 0.05 * np.sin(2 * np.pi * 72.3 * t))
    mix_l = rain_l + drone
    mix_r = rain_r + drone

    def _add(start_s: float, sig: np.ndarray, gain: float = 0.45) -> None:
        idx = int(start_s * sr)
        if idx >= n or idx < 0:
            return
        end = min(n, idx + len(sig))
        seg = sig[: end - idx] * gain
        mix_l[idx:end] += seg
        mix_r[idx:end] += seg

    for ev in sfx_events:
        kind = ev["kind"]
        ts = float(ev["time_s"])
        if kind == "ui_beep":
            lt = np.arange(int(sr * 0.14), dtype=np.float32) / sr
            sig = np.sin(2 * np.pi * 880 * lt) * np.exp(-lt * 18)
            _add(ts, sig, 0.30)
        elif kind == "cha_ching":
            lt = np.arange(int(sr * 0.55), dtype=np.float32) / sr
            sig = (np.sin(2 * np.pi * 1318 * lt) + 0.7 * np.sin(2 * np.pi * 1975 * lt)) * np.exp(-lt * 7.5)
            _add(ts, sig, 0.42)
        elif kind == "cash_whoosh":
            lt = np.arange(int(sr * 0.42), dtype=np.float32) / sr
            nz = rng.standard_normal(len(lt)).astype(np.float32)
            env = np.sin(np.pi * lt / 0.42) ** 1.4
            _add(ts, nz * env * 0.35, 0.48)
        elif kind == "whoosh_bass":
            lt = np.arange(int(sr * 0.48), dtype=np.float32) / sr
            f = 150.0 * np.exp(-lt * 3.8) + 42.0
            sig = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-lt * 4.5)
            _add(ts, sig, 0.58)
        elif kind == "pop_sparkle":
            lt = np.arange(int(sr * 0.32), dtype=np.float32) / sr
            sig = np.sin(2 * np.pi * (660 + 820 * lt * 3) * lt) * np.exp(-lt * 9.5)
            _add(ts, sig, 0.36)
        elif kind == "rapid_beeps":
            for k in range(5):
                lt = np.arange(int(sr * 0.08), dtype=np.float32) / sr
                sig = np.sin(2 * np.pi * (720 + k * 90) * lt) * np.exp(-lt * 22)
                _add(ts + k * 0.24, sig, 0.28)
        elif kind == "heartbeat":
            for k in range(4):
                for off, hz in ((0.0, 62.0), (0.20, 50.0)):
                    lt = np.arange(int(sr * 0.16), dtype=np.float32) / sr
                    sig = np.sin(2 * np.pi * hz * lt) * np.exp(-lt * 19)
                    _add(ts + k * 0.65 + off, sig, 0.62)
        elif kind == "sting":
            lt = np.arange(int(sr * 0.90), dtype=np.float32) / sr
            sig = (np.sin(2 * np.pi * 110 * lt) + 0.5 * np.sin(2 * np.pi * 155.6 * lt) + 0.3 * np.sin(2 * np.pi * 311 * lt)) * np.exp(-lt * 3.2)
            _add(ts, sig, 0.58)
        elif kind == "error_buzzer":
            lt = np.arange(int(sr * 0.52), dtype=np.float32) / sr
            sig = np.sign(np.sin(2 * np.pi * 165 * lt)) * 0.35 * np.exp(-lt * 3.8)
            _add(ts, sig, 0.44)
        elif kind == "countdown_beeps":
            for k in range(3):
                lt = np.arange(int(sr * 0.18), dtype=np.float32) / sr
                hz = 520 + k * 160
                sig = np.sin(2 * np.pi * hz * lt) * np.exp(-lt * 10)
                _add(ts + k * 0.92, sig, 0.46)
            lt = np.arange(int(sr * 0.65), dtype=np.float32) / sr
            boom = np.sin(2 * np.pi * (88 * np.exp(-lt * 3.5) + 32) * lt) * np.exp(-lt * 3.8)
            _add(ts + 2.75, boom, 0.85)

    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-4)
    if peak > 0.92:
        gain = 0.92 / peak
        mix_l *= gain
        mix_r *= gain
    stereo = np.stack([mix_l, mix_r], axis=1)
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")
    return out_wav


def _grade_bg(img: Image.Image, w: int, h: int, tint: str = "neutral") -> Image.Image:
    im = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    if tint == "dark_moody":
        im = ImageEnhance.Brightness(im).enhance(0.68)
        arr = np.asarray(im, dtype=np.float32)
        arr[:, :, 0] *= 0.85
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.15, 0, 255)
        im = Image.fromarray(arr.astype(np.uint8))
    elif tint == "crimson":
        im = ImageEnhance.Brightness(im).enhance(0.55)
        arr = np.asarray(im, dtype=np.float32)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.55 + 22, 0, 255)
        arr[:, :, 1] *= 0.52
        arr[:, :, 2] *= 0.58
        im = Image.fromarray(arr.astype(np.uint8))
    elif tint == "blackout_red":
        im = ImageEnhance.Brightness(im).enhance(0.38)
        arr = np.asarray(im, dtype=np.float32)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.75 + 28, 0, 255)
        arr[:, :, 1] *= 0.30
        arr[:, :, 2] *= 0.34
        im = Image.fromarray(arr.astype(np.uint8))
    return im.convert("RGBA")


def _draw_rain(draw: ImageDraw.ImageDraw, t: float, w: int, h: int, rng_arr: np.ndarray, alpha: int = 80) -> None:
    for row in rng_arr:
        x = (row[0] + t * 85) % (w + 40) - 20
        y = (row[1] + t * row[2]) % (h + 120) - 60
        ln = row[3]
        draw.line((x, y, x - ln * 0.14, y + ln), fill=(185, 225, 255, alpha), width=2)


def _render_cartoon_shot(
    sc: dict,
    bg_img: Image.Image,
    out_mp4: Path,
    dur: float,
    lip_env: list[float],
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> None:
    n_frames = max(1, int(round(dur * fps)))
    accent = tuple(int(c) for c in sc.get("accent", [34, 211, 238]))
    bg_graded = _grade_bg(bg_img, width, height, sc.get("tint", "neutral"))
    rng = np.random.default_rng(abs(hash(sc["id"])) % 9999)
    rain_arr = np.column_stack([
        rng.uniform(0, width, 46),
        rng.uniform(0, height, 46),
        rng.uniform(1150, 1750, 46),
        rng.uniform(28, 66, 46),
    ])

    ffmpeg = resolve_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    logger.info(f"Rendering cartoon shot {sc['id']} ({dur:.2f}s, {n_frames}f, pose={sc.get('pose')}, stage={sc.get('stage', 0)})")

    zoom_from = float(sc.get("zoom_from", 1.0))
    zoom_to = float(sc.get("zoom_to", 1.05))
    char_x = int(sc.get("char_x", 320))
    char_y = int(sc.get("char_y", 1560))
    char_scale = float(sc.get("char_scale", 0.96))
    kiosk_scale = float(sc.get("kiosk_scale", 0.96))
    kiosk_x = int(sc.get("kiosk_x", 825))
    kiosk_y = int(sc.get("kiosk_y", 1120))
    has_kiosk = bool(sc.get("has_kiosk", False))
    kiosk_mode = sc.get("kiosk_mode", "idle")
    rain_on = bool(sc.get("rain", False))
    cash_pile = int(sc.get("cash_pile", 0))
    falling_cash = bool(sc.get("falling_cash", False))
    sleep_orbs = bool(sc.get("sleep_orbs", False))
    shadow_eyes = bool(sc.get("shadow_eyes", False))
    red_strobe = bool(sc.get("red_strobe", False))
    shake_amp = float(sc.get("shake_amp", 0.0))

    try:
        for i in range(n_frames):
            t = i / fps
            u = i / max(1, n_frames - 1)
            frame = bg_graded.copy()

            if shadow_eyes:
                draw_shadow_eyes(frame, t, intensity=1.0)

            if has_kiosk:
                cd_num = max(1, 3 - int(t / max(0.65, dur / 3.05))) if kiosk_mode == "countdown" else 3
                draw_sleep_kiosk(
                    frame,
                    mode=kiosk_mode,
                    t=t,
                    dur=dur,
                    accent=accent,
                    header_text=sc.get("kiosk_header", "1 NIGHT = $2,000"),
                    cash_eject=bool(sc.get("cash_eject", False)),
                    scale=kiosk_scale,
                    anchor_x=kiosk_x,
                    anchor_y=kiosk_y,
                    countdown_num=cd_num,
                    sub_text=sc.get("kiosk_sub", ""),
                )

            if cash_pile > 0:
                draw_cash_pile(frame, int(sc.get("pile_x", char_x + 120)), char_y + 18, count=cash_pile)

            mouth_open = lip_env[i] if i < len(lip_env) else 0.0
            hx, hy = draw_mina(
                frame,
                cx=char_x,
                foot_y=char_y,
                scale=char_scale,
                t=t,
                mouth_open=mouth_open,
                mood=sc.get("mood", "tired_curious"),
                pose=sc.get("pose", "holding_mug"),
                stage=int(sc.get("stage", 0)),
                rim_color=accent,
                facing=int(sc.get("facing", 1)),
            )

            if sleep_orbs and has_kiosk:
                draw_sleep_orbs(frame, (hx + 40, hy - 20), (kiosk_x - 40, kiosk_y - 120), t)

            if falling_cash:
                draw_falling_cash(frame, t, width, height, seed=77, count=26)

            if rain_on:
                rd = ImageDraw.Draw(frame)
                _draw_rain(rd, t, width, height, rain_arr, alpha=52)

            if red_strobe and math.sin(t * 14.0) > 0.25:
                ov = Image.new("RGBA", (width, height), (235, 22, 32, 48))
                frame.alpha_composite(ov)

            # Camera zoom + pan + shake
            z = zoom_from + (zoom_to - zoom_from) * u
            sx = int(math.sin(t * 43.0) * shake_amp) if shake_amp > 0 else 0
            sy = int(math.cos(t * 37.0) * shake_amp) if shake_amp > 0 else 0
            if z > 1.002 or sx != 0 or sy != 0:
                cw = int(width / z)
                ch = int(height / z)
                fx = float(sc.get("focus_x", 0.5))
                fy = float(sc.get("focus_y", 0.5))
                cx0 = max(0, min(width - cw, int((width - cw) * fx) + sx))
                cy0 = max(0, min(height - ch, int((height - ch) * fy) + sy))
                frame = frame.crop((cx0, cy0, cx0 + cw, cy0 + ch)).resize((width, height), Image.Resampling.BILINEAR)

            proc.stdin.write(frame.convert("RGB").tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed on {sc['id']}: {stderr[-1000:]}")


def _write_cartoon_ass(
    words: list[dict],
    srt_path: Path,
    ass_path: Path,
    alignment_json: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    keywords: set[str] | None = None,
) -> None:
    """Use subtitles.py for SRT + alignment, then overwrite ASS with bold Max_ATM_Sync-style outlined captions."""
    write_srt_and_ass(
        words, srt_path, ass_path, alignment_json,
        width=width, height=height, font_name="Helvetica Neue", font_size=66,
        keywords=keywords, style="classic",
    )
    txt = ass_path.read_text(encoding="utf-8")
    # Swap style to crisp thick-outlined white + punchy yellow active word highlight (no dark box)
    old_prefix = "Style: Default,"
    new_line = (
        "Style: Default,Helvetica Neue,66,"
        "&H00FFFFFF,&H0026D8FF,&H00090910,&H88000000,"
        "1,0,0,0,100,100,0.5,0,1,6.5,3.0,2,80,80,230,1"
    )
    lines = [new_line if ln.startswith(old_prefix) else ln for ln in txt.splitlines()]

    # De-overlap consecutive ASS Dialogue lines so libass never stacks two captions vertically
    def _to_cs(ts: str) -> int:
        hh, mm, rest = ts.split(":")
        ss, cs = rest.split(".")
        return ((int(hh) * 60 + int(mm)) * 60 + int(ss)) * 100 + int(cs)

    def _from_cs(val: int) -> str:
        val = max(0, val)
        hh, rem = divmod(val, 360000)
        mm, rem = divmod(rem, 6000)
        ss, cs = divmod(rem, 100)
        return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"

    ev_indices = [i for i, ln in enumerate(lines) if ln.startswith("Dialogue:")]
    for pos, idx in enumerate(ev_indices[:-1]):
        next_idx = ev_indices[pos + 1]
        parts = lines[idx].split(",", 9)
        nparts = lines[next_idx].split(",", 9)
        end_cs = _to_cs(parts[2])
        nstart_cs = _to_cs(nparts[1])
        if end_cs > nstart_cs:
            parts[2] = _from_cs(max(_to_cs(parts[1]) + 1, nstart_cs))
            lines[idx] = ",".join(parts)

    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cartoon_project(project_json_path: Path, *, device: str = "mps") -> dict:
    t0 = time.perf_counter()
    proj = json.loads(project_json_path.read_text(encoding="utf-8"))
    name = proj["project_name"]
    out_dir = OUTPUT_DIR / name
    audio_dir = out_dir / "audio"
    bg_dir = out_dir / "backgrounds"
    clips_dir = out_dir / "clips"
    log_dir = out_dir / "logs"
    for d in (out_dir, audio_dir, bg_dir, clips_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "rendering.log"
    log_file.write_text("", encoding="utf-8")
    shutil.copy2(project_json_path, out_dir / "project.json")
    (out_dir / "script.txt").write_text("\n\n".join(s["narration"] for s in proj["scenes"]) + "\n", encoding="utf-8")

    width = int(proj.get("width", 1080))
    height = int(proj.get("height", 1920))
    fps = int(proj.get("fps", 30))
    profile = VOICE_PROFILES[proj.get("voice_profile", "fable_female")]

    # Stage 1: Kokoro-82M voiceover (subprocess exits -> frees RAM!)
    tts_summary = synthesize_project_segments(proj["scenes"], profile, audio_dir, device=device)

    # Stage 2: Generate 2-3 photorealistic moody MLX backgrounds in ONE chunked low-RAM batch (cached!)
    t_img = time.perf_counter()
    loaded_bgs: dict[str, Image.Image] = {}
    batch_items: list[dict] = []
    for bg_id, spec in proj["backgrounds"].items():
        bg_path = bg_dir / f"{bg_id}.png"
        reuse = spec.get("reuse_path")
        if reuse and Path(reuse).is_file():
            logger.info(f"Reusing library background '{bg_id}': {reuse}")
            shutil.copy2(reuse, bg_path)
            loaded_bgs[bg_id] = Image.open(bg_path)
            continue
        batch_items.append({
            "bg_id": bg_id,
            "prompt": spec["prompt"],
            "out_path": bg_path,
            "seed": int(spec.get("seed", 5001)),
            "width": int(spec.get("gen_width", 512)),
            "height": int(spec.get("gen_height", 896)),
            "steps": int(spec.get("steps", 8 if str(proj.get("mlx_model", "schnell")).startswith("anima") else 4)),
        })
    if batch_items:
        generate_batch_mlx(
            batch_items,
            quantize=int(proj.get("quantize", 4)),
            model=str(proj.get("mlx_model", "schnell")),
            vae_tile_size=int(proj.get("vae_tile_size", 256)),
        )
        for it in batch_items:
            loaded_bgs[it["bg_id"]] = Image.open(it["out_path"])
    img_seconds = round(time.perf_counter() - t_img, 2)

    # Stage 3: Per-segment Whisper alignment -> bold outlined captions
    t_sub = time.perf_counter()
    words = align_segments_words(tts_summary["segments"], model_size="tiny.en", device="cpu", compute_type="int8")
    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    _write_cartoon_ass(words, srt_path, ass_path, out_dir / "alignment.json", width=width, height=height, keywords=set(proj.get("keywords", [])))
    sub_seconds = round(time.perf_counter() - t_sub, 2)

    # Stage 4: Render every 30 FPS animated character shot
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

        wav_48 = clips_dir / f"{sid}.wav"
        _run_ffmpeg(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(wav_in), "-af", "apad", "-t", f"{exact_dur:.6f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_48)],
            log_file,
        )
        voice_parts.append(wav_48)

        lip_env = _audio_envelope(wav_48, fps, frame_count)
        clip_out = clips_dir / f"{sid}.mp4"
        _render_cartoon_shot(sc, loaded_bgs[sc["bg"]], clip_out, exact_dur, lip_env, width=width, height=height, fps=fps)
        scene_clips.append(clip_out)

        for sx in sc.get("sfx", []):
            sfx_events.append({"kind": sx["kind"], "time_s": round(cursor + float(sx.get("offset", 0.08)), 3)})

        timeline.append({"id": sid, "bg": sc["bg"], "pose": sc.get("pose"), "stage": sc.get("stage", 0), "start": round(cursor, 3), "duration": round(exact_dur, 3)})
        cursor += exact_dur

    total_dur = cursor

    # Stage 5: Synthesize stereo rain + hum + foley SFX bed
    bed_path = audio_dir / "fable_soundbed.wav"
    _synthesize_fable_soundbed(bed_path, total_dur + 1.0, sfx_events)

    # Stage 6: Mux + duck + loudnorm (-14 LUFS) + bold outlined libass burn-in
    with tempfile.TemporaryDirectory(prefix="creatoros-fable-") as td:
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
            f"[1:a]volume={float(proj.get('bgm_volume', 0.44)):.3f},aresample={AUDIO_SAMPLE_RATE}[bgm];"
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
                "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(tmp_mp4),
            ],
            log_file,
        )
        os.replace(tmp_mp4, out_mp4)

    thumb_t = min(max(1.0, float(proj.get("thumb_time_s", 11.2))), max(1.0, total_dur - 1.5))
    thumb_path = out_dir / "thumbnail.jpg"
    _run_ffmpeg([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{thumb_t:.2f}", "-i", str(out_mp4), "-frames:v", "1", "-q:v", "2", str(thumb_path)], log_file)
    ren_seconds = round(time.perf_counter() - t_ren, 2)

    qa = run_qa(
        out_mp4, expected_width=width, expected_height=height, expected_fps=fps,
        min_duration=float(proj.get("min_duration", 24.0)),
        max_duration=float(proj.get("max_duration", 48.0)),
    )
    mlx_model = str(proj.get("mlx_model", "schnell"))
    lic = resolve_model_license(mlx_model)
    meta = {
        "project_name": name,
        "title": proj["title"],
        "engine": f"cartoon-fable-v1 ({mlx_model} q4 bgs + 30fps vector Mina + kiosk + Kokoro af_heart)",
        "mlx_model": mlx_model,
        "license_mode": lic["mode"],
        "license_label": lic["label"],
        "license": lic["license"],
        "tts_seconds": tts_summary["elapsed_seconds"],
        "mlx_backgrounds_seconds": img_seconds,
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
    logger.success(f"Cartoon Fable DONE in {meta['total_pipeline_seconds']}s | {qa['format_duration_s']}s | {qa['file_size_mb']} MB | QA={qa['passed']}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = parser.parse_args()
    print(json.dumps(run_cartoon_project(args.project, device=args.device), indent=2))


if __name__ == "__main__":
    main()

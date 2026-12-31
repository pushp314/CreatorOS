"""CreatorOS Anime Studio Finishing Engine (`anime_fx.py`).

Pure NumPy + Pillow + FFmpeg (Eco-Cap compliant, runs inside `.venv-core` with zero cv2 deps).
Transforms raw AI I2V action clips (from Kaggle LTX-Video / FramePack / Wan) into crisp,
authentic Japanese anime shorts:
  - Animate-on-twos (12 FPS stepped pose holds inside a smooth 30 FPS H.264 stream)
  - Dynamic rotating radial ink speed lines during sprints, jumps, and strikes
  - 1-2 frame high-contrast monochrome / inverted impact flashes + micro camera shake
  - Smooth closing cinematic letterbox bars during climax action beats
  - Subtle cyan/warm anime halation rim bloom + delicate film grain
  - Crisp optional comic SFX stamps (e.g., DASH!, SLAM!, CRACK!)
  - Synthesized procedural anime action SFX bed (wind rush, whoosh, sub-boom impact, -14 LUFS)

Usage:
    .venv-core/bin/python -m creatoros.anime_fx \
        --input raw_action.mp4 --output finished_anime.mp4 \
        --step-fps 12 --impact 1.15 --speedlines 0.4:1.9
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg, resolve_ffprobe
from creatoros.renderer import probe_duration
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command


def _in_windows(t: float, windows: list[tuple[float, float]]) -> float:
    """Return 0..1 envelope (fast ease-in/out) if t is inside any window."""
    for a, b in windows:
        if a <= t <= b:
            edge = min(0.18, max(0.04, (b - a) * 0.22))
            if t - a < edge:
                return (t - a) / edge
            if b - t < edge:
                return (b - t) / edge
            return 1.0
    return 0.0


def _decode_frames(in_mp4: Path, target_w: int, target_h: int, read_fps: float, eco: dict) -> list[np.ndarray]:
    """Decode input clip to RGB numpy frames cover-scaled to (target_w, target_h)."""
    ffmpeg = resolve_ffmpeg()
    vf = (
        f"fps={read_fps:.4f},"
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{target_h},format=rgb24"
    )
    cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(in_mp4), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], eco)
    proc = subprocess.run(cmd, env=build_eco_env(eco), capture_output=True, check=False, timeout=180)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"FFmpeg decode failed for {in_mp4}: {proc.stderr.decode('utf-8', 'ignore')[-600:]}")
    stride = target_w * target_h * 3
    n = len(proc.stdout) // stride
    raw = np.frombuffer(proc.stdout[: n * stride], dtype=np.uint8).reshape(n, target_h, target_w, 3)
    return [raw[i].copy() for i in range(n)]


def _make_speedlines_rgba(width: int, height: int, seed: int, count: int = 58, focal: tuple[float, float] = (0.5, 0.48)) -> np.ndarray:
    """Generate razor-sharp, sparse, tapered studio-anime radial speed lines (never obscures character face!)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = width * focal[0], height * focal[1]
    diag = math.hypot(width, height) * 0.78
    inner_base = min(width, height) * 0.42
    for _ in range(count):
        ang = float(rng.uniform(0.0, math.tau))
        spread = float(rng.uniform(0.0018, 0.0068))  # Thin needle-sharp anime streaks
        r0 = inner_base * float(rng.uniform(0.84, 1.48))
        r1 = diag * float(rng.uniform(0.96, 1.12))
        bright = bool(rng.random() < 0.70)
        alpha = int(rng.integers(95, 195) if bright else rng.integers(110, 185))
        col = (255, 246, 218, alpha) if bright else (14, 12, 18, alpha)
        p0 = (cx + math.cos(ang) * r0, cy + math.sin(ang) * r0)
        p1 = (cx + math.cos(ang - spread) * r1, cy + math.sin(ang - spread) * r1)
        p2 = (cx + math.cos(ang + spread) * r1, cy + math.sin(ang + spread) * r1)
        d.polygon([p0, p1, p2], fill=col)
    return np.asarray(img, dtype=np.uint8)


def _apply_bloom(rgb: np.ndarray, strength: float = 0.20) -> np.ndarray:
    """Subtle anime halation/rim bloom around glowing eyes, neon signs, sparks."""
    if strength <= 0.01:
        return rgb
    h, w = rgb.shape[:2]
    small = Image.fromarray(rgb).resize((w // 4, h // 4), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mask = np.clip((lum - 165.0) / 90.0, 0.0, 1.0)[..., None]
    glow_img = Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6))
    glow = np.asarray(glow_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    out = rgb.astype(np.float32) + glow * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def _impact_flash(rgb: np.ndarray, invert: bool = True) -> np.ndarray:
    """Classic 1-2 frame high-contrast anime impact flash (ink silhouette punch!)."""
    lum = 0.299 * rgb[..., 0].astype(np.float32) + 0.587 * rgb[..., 1].astype(np.float32) + 0.114 * rgb[..., 2].astype(np.float32)
    bw = np.where(lum > 118.0, 245, 14).astype(np.uint8)
    if invert:
        bw = 255 - bw
    out = np.stack([bw, bw, bw], axis=-1)
    # Faint cyan tint accent on dark impact flash for cohesion
    if invert:
        out[..., 2] = np.clip(out[..., 2].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    return out


def _draw_stamp(rgb: np.ndarray, text: str, pos: tuple[float, float], scale: float = 1.0) -> np.ndarray:
    """Overlay crisp angled comic/anime SFX burst stamp."""
    h, w = rgb.shape[:2]
    font_path = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"
    fsize = max(24, int(104 * scale))
    font = ImageFont.truetype(str(font_path), fsize) if font_path.is_file() else ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", fsize)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad = 24
    stamp = Image.new("RGBA", (tw + pad * 2 + 20, th + pad * 2 + 20), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp)
    sd.text((pad + 6, pad + 6), text, font=font, fill=(10, 14, 24, 230))
    sd.text((pad, pad), text, font=font, fill=(110, 245, 255, 255), stroke_width=5, stroke_fill=(12, 16, 28, 255))
    stamp = stamp.rotate(-10, resample=Image.Resampling.BICUBIC, expand=True)
    x = int(w * pos[0] - stamp.width / 2)
    y = int(h * pos[1] - stamp.height / 2)
    layer.alpha_composite(stamp, dest=(max(0, min(w - stamp.width, x)), max(0, min(h - stamp.height, y))))
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    base.alpha_composite(layer)
    return np.asarray(base.convert("RGB"), dtype=np.uint8).copy()


def _synth_anime_action_sfx(
    out_wav: Path,
    duration_s: float,
    *,
    impact_times_s: list[float],
    speedline_windows_s: list[tuple[float, float]],
    sr: int = AUDIO_SAMPLE_RATE,
) -> Path:
    """Procedural rain + wind rush + anime dash whooshes + punchy sub-bass impact booms."""
    n = max(1, int(round(duration_s * sr)))
    rng = np.random.default_rng(77)
    # Rain / dark urban night ambience (soft band-shaped noise)
    white = rng.standard_normal(n).astype(np.float32)
    rain = np.convolve(white, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    rain = (rain - np.convolve(rain, np.ones(220, dtype=np.float32) / 220.0, mode="same")) * 0.08
    stereo = np.stack([rain, np.roll(rain, 140) * 0.94], axis=1)

    # Low dark pulse drone (tense anime action bed)
    t = np.arange(n, dtype=np.float32) / sr
    drone = (0.06 * np.sin(2 * np.pi * 55.0 * t) + 0.03 * np.sin(2 * np.pi * 110.2 * t)) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.6 * t))
    stereo += drone[:, None]

    # Dash / leap wind whooshes synced to speedline windows
    for a, b in speedline_windows_s:
        i0 = max(0, int(a * sr))
        i1 = min(n, int(b * sr))
        if i1 <= i0:
            continue
        seg_n = i1 - i0
        st = np.linspace(0.0, 1.0, seg_n, dtype=np.float32)
        env = np.maximum(0.0, np.sin(st * np.pi)) ** 1.3
        noise = rng.standard_normal(seg_n).astype(np.float32)
        # Rising/falling sweep smoothed noise
        whoosh = np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same") * env * 0.55
        pan = np.linspace(0.25, 0.85, seg_n, dtype=np.float32)
        stereo[i0:i1, 0] += whoosh * (1.0 - pan * 0.4)
        stereo[i0:i1, 1] += whoosh * (0.6 + pan * 0.4)

    # Punchy anime impact hit / sub-drop boom
    for hit_t in impact_times_s:
        i0 = max(0, int(hit_t * sr))
        blen = min(n - i0, int(0.85 * sr))
        if blen <= 16:
            continue
        bt = np.arange(blen, dtype=np.float32) / sr
        f_sweep = 140.0 * np.exp(-bt * 6.5) + 34.0
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
        sub = 0.72 * np.exp(-bt * 5.2) * np.sin(phase)
        crack = 0.58 * np.exp(-bt * 42.0) * rng.standard_normal(blen).astype(np.float32)
        hit = np.tanh((sub + crack) * 1.45) * 0.85
        stereo[i0 : i0 + blen, 0] += hit
        stereo[i0 : i0 + blen, 1] += hit

    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = stereo / peak * 0.86
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo.astype(np.float32), sr, subtype="PCM_16")
    return out_wav


def apply_anime_fx(
    in_mp4: Path,
    out_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    step_fps: int = 12,
    out_fps: int = 30,
    playback_speed: float = 1.0,
    impact_times_s: list[float] | None = None,
    speedline_windows_s: list[tuple[float, float]] | None = None,
    letterbox_windows_s: list[tuple[float, float]] | None = None,
    stamps: list[tuple[float, float, str]] | None = None,
    bloom_strength: float = 0.20,
    grain_sigma: float = 2.5,
    with_sfx: bool = True,
) -> dict:
    """Apply full Japanese anime finishing pass to a raw I2V MP4 clip."""
    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()
    raw_dur = probe_duration(in_mp4, ffprobe)
    if raw_dur <= 0.05:
        raise ValueError(f"Invalid input duration ({raw_dur}s) for {in_mp4}")

    impact_times = impact_times_s or []
    speed_wins = speedline_windows_s or []
    lb_wins = letterbox_windows_s or []
    stamp_list = stamps or []

    # Decode at stepped anime cadence (animate on twos = 12 FPS holds inside 30 FPS container!)
    effective_read_fps = max(4.0, step_fps * max(0.25, playback_speed))
    src_frames = _decode_frames(in_mp4, width, height, effective_read_fps, eco)
    target_dur = raw_dur / max(0.25, playback_speed)
    n_out = max(1, int(round(target_dur * out_fps)))
    exact_dur = n_out / out_fps

    # Pre-build 4 distinct rotating speedline frames (fast flip gives hand-drawn energy!)
    speed_bank = [_make_speedlines_rgba(width, height, seed=900 + i * 37) for i in range(4)]
    rng = np.random.default_rng(42)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_vid = out_mp4.with_suffix(".fx_raw.mp4")
    cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(out_fps), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        str(tmp_vid),
    ], eco)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None
    try:
        for i in range(n_out):
            t = i / out_fps
            # Animate-on-twos: hold exact drawn cel frame across out_fps/step_fps frames
            cel_idx = min(len(src_frames) - 1, int(t * step_fps))
            frame = src_frames[cel_idx].copy()

            # Bloom + crisp contrast S-curve (anime pop)
            frame = _apply_bloom(frame, strength=bloom_strength)
            if grain_sigma > 0.1:
                g = rng.normal(0.0, grain_sigma, (height // 2, width // 2, 1)).astype(np.float32)
                g_up = np.repeat(np.repeat(g, 2, axis=0), 2, axis=1)
                frame = np.clip(frame.astype(np.float32) + g_up, 0, 255).astype(np.uint8)

            # Speed lines (flip pattern every 2 cels for electric motion)
            sl_env = _in_windows(t, speed_wins)
            if sl_env > 0.02:
                sl = speed_bank[(cel_idx // 1) % len(speed_bank)]
                alpha = (sl[..., 3:4].astype(np.float32) / 255.0) * (0.78 * sl_env)
                frame = np.clip(frame.astype(np.float32) * (1.0 - alpha) + sl[..., :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)

            # 2-frame monochrome/inverted anime impact flash + sharp shake
            shake_x = shake_y = 0
            for hit_t in impact_times:
                dt = t - hit_t
                if 0.0 <= dt < (2.0 / out_fps):
                    frame = _impact_flash(frame, invert=(dt < (1.0 / out_fps)))
                if -0.02 <= dt < 0.28:
                    amp = int(28 * math.exp(-max(0.0, dt) * 11.0))
                    shake_x += int(math.sin(i * 2.9) * amp)
                    shake_y += int(math.cos(i * 3.7) * amp)

            if shake_x or shake_y:
                frame = np.roll(np.roll(frame, shake_y, axis=0), shake_x, axis=1)

            # Optional anime SFX burst stamp
            for a, b, txt in stamp_list:
                if a <= t <= b:
                    u = (t - a) / max(0.05, b - a)
                    sc = 1.18 - 0.18 * min(1.0, u * 3.0)
                    frame = _draw_stamp(frame, txt, (0.52, 0.72), scale=sc)

            # Smooth closing letterbox bars for dramatic anime beats
            lb_env = _in_windows(t, lb_wins)
            if lb_env > 0.01:
                bar_h = int(145 * lb_env)
                if bar_h > 0:
                    if not frame.flags.writeable:
                        frame = frame.copy()
                    frame[:bar_h, :, :] = 8
                    frame[-bar_h:, :, :] = 8

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg anime_fx encode failed: {err[-800:]}")

    if with_sfx:
        wav_path = out_mp4.with_suffix(".sfx.wav")
        _synth_anime_action_sfx(wav_path, exact_dur, impact_times_s=impact_times, speedline_windows_s=speed_wins)
        tmp_mux = out_mp4.with_suffix(".mux.mp4")
        res = subprocess.run(
            wrap_command([
                ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(tmp_vid), "-i", str(wav_path),
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(tmp_mux),
            ], eco),
            env=build_eco_env(eco), capture_output=True, text=True, timeout=120, check=False,
        )
        wav_path.unlink(missing_ok=True)
        tmp_vid.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg anime_fx mux failed: {res.stderr[-800:]}")
        os.replace(tmp_mux, out_mp4)
    else:
        os.replace(tmp_vid, out_mp4)

    logger.success(f"[anime_fx] {out_mp4.name} | {exact_dur:.2f}s | {width}x{height} | step={step_fps}fps -> {out_fps}fps")
    return {
        "input": str(in_mp4),
        "output": str(out_mp4),
        "duration_s": round(exact_dur, 3),
        "step_fps": step_fps,
        "out_fps": out_fps,
        "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
    }


def _parse_windows(items: list[str]) -> list[tuple[float, float]]:
    out = []
    for s in items:
        a, b = s.split(":", 1)
        out.append((float(a), float(b)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--step-fps", type=int, default=12)
    p.add_argument("--out-fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--impact", type=float, action="append", default=[])
    p.add_argument("--speedlines", type=str, action="append", default=[])
    p.add_argument("--letterbox", type=str, action="append", default=[])
    p.add_argument("--no-sfx", action="store_true")
    args = p.parse_args()
    info = apply_anime_fx(
        Path(args.input), Path(args.output),
        width=args.width, height=args.height, step_fps=args.step_fps, out_fps=args.out_fps,
        playback_speed=args.speed, impact_times_s=args.impact,
        speedline_windows_s=_parse_windows(args.speedlines),
        letterbox_windows_s=_parse_windows(args.letterbox),
        with_sfx=not args.no_sfx,
    )
    print(info)


if __name__ == "__main__":
    main()

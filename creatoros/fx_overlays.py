"""Cinematic overlays (rain, camera shake, glitch flash) & synthesized SFX/underscore (100% original)."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw

from creatoros.config import BT709_VIDEO_FILTER, resolve_ffmpeg


def render_image_fx_clip(
    img_path: Path,
    out_mp4: Path,
    duration_s: float,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    motion: str = "zoom_in_fast",
    rain: bool = False,
    shake: bool = False,
    flicker: bool = False,
) -> float:
    """Animate a still illustration at 30 FPS with smooth zoom/pan, falling rain, micro-shake, & screen flicker."""
    ffmpeg = resolve_ffmpeg()
    total_frames = max(1, math.ceil(duration_s * fps))
    exact_dur = total_frames / fps

    # Cover-scale source slightly oversized (1.16x) so zoom/shake never expose black borders
    src = Image.open(str(img_path)).convert("RGB")
    target_ratio = width / height
    src_ratio = src.width / src.height
    pad_w, pad_h = int(width * 1.18), int(height * 1.18)
    if src_ratio > target_ratio:
        new_h = pad_h
        new_w = int(round(pad_h * src_ratio))
    else:
        new_w = pad_w
        new_h = int(round(pad_w / src_ratio))
    src = src.resize((new_w, new_h), Image.Resampling.LANCZOS)
    ox = (new_w - pad_w) // 2
    oy = (new_h - pad_h) // 2
    base_oversized = src.crop((ox, oy, ox + pad_w, oy + pad_h))

    # Precompute deterministic falling rain streaks
    rng = np.random.default_rng(515)
    n_drops = 120 if rain else 0
    rx = rng.uniform(0, width + 180, n_drops)
    ry = rng.uniform(0, height, n_drops)
    rlen = rng.uniform(34, 92, n_drops)
    rspeed = rng.uniform(1350, 2150, n_drops)
    ralpha = rng.uniform(32, 95, n_drops)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    logger.info(f"Rendering FX image clip {out_mp4.name} ({exact_dur:.2f}s, motion={motion}, rain={rain}, shake={shake})")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f in range(total_frames):
            t = f / fps
            p = f / max(total_frames - 1, 1)

            if motion == "zoom_in_fast":
                scale = 1.0 + 0.14 * (p ** 0.85)
                dx, dy = 0.0, 0.0
            elif motion == "snap_zoom":
                scale = 1.0 + 0.16 * (1.0 - (1.0 - min(1.0, p * 2.2)) ** 3)
                dx, dy = 0.0, 0.0
            elif motion == "zoom_out_slow":
                scale = 1.14 - 0.12 * p
                dx, dy = 0.0, 0.0
            elif motion == "pan_down":
                scale = 1.10
                dx, dy = 0.0, -35.0 + 70.0 * p
            else:
                scale = 1.0 + 0.09 * p
                dx, dy = -14.0 + 28.0 * p, 0.0

            if shake:
                # Subtle handheld dread shake + jolt
                dx += math.sin(t * 23.0) * 6.5 + math.cos(t * 37.0) * 3.5
                dy += math.cos(t * 29.0) * 5.0 + math.sin(t * 17.0) * 3.0

            crop_w = pad_w / scale
            crop_h = pad_h / scale
            cx = pad_w * 0.5 + dx
            cy = pad_h * 0.5 + dy
            x0 = max(0.0, min(pad_w - crop_w, cx - crop_w * 0.5))
            y0 = max(0.0, min(pad_h - crop_h, cy - crop_h * 0.5))
            frame = base_oversized.crop((int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h))).resize(
                (width, height), Image.Resampling.BILINEAR
            )

            if rain:
                ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                for i in range(n_drops):
                    yy = (ry[i] + rspeed[i] * t) % (height + 120) - 60
                    xx = (rx[i] - rspeed[i] * 0.16 * t) % (width + 180) - 90
                    ln = rlen[i]
                    od.line([(xx, yy), (xx - ln * 0.16, yy + ln)], fill=(185, 224, 240, int(ralpha[i])), width=2)
                frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")

            rgb = np.asarray(frame, dtype=np.uint8)
            mult = 1.0
            if flicker and (f % 19 in (0, 1) or f % 37 == 0):
                mult *= 0.84
            if t < 0.12:
                mult *= t / 0.12
            elif exact_dur - t < 0.12:
                mult *= max(0.0, (exact_dur - t) / 0.12)
            if mult < 0.999:
                rgb = np.clip(rgb.astype(np.float32) * mult, 0, 255).astype(np.uint8)

            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg FX clip render failed ({rc}): {err[-1000:]}")

    tmp_mp4.replace(out_mp4)
    return exact_dur


def synthesize_story_soundbed(
    out_path: Path,
    duration_s: float,
    events: list[dict],
    sample_rate: int = 48_000,
    seed: int = 304,
) -> Path:
    """Create stereo rain + dark suspense drone + timed phone/glitch/sting SFX (100% original!)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate

    # 1. Filtered stereo rain bed (soft pink-ish hiss via FFT band shape)
    def make_rain():
        raw = rng.standard_normal(n).astype(np.float32)
        sp = np.fft.rfft(raw)
        fr = np.linspace(0.0, 1.0, len(sp), dtype=np.float32)
        # Gentle rain contour (warm lows + soft high patter)
        shape = np.exp(-((fr - 0.10) / 0.14) ** 2) + 0.32 * np.exp(-((fr - 0.36) / 0.25) ** 2)
        out = np.fft.irfft(sp * shape, n=n).astype(np.float32)
        return out / (np.max(np.abs(out)) + 1e-6) * 0.20

    rain_l, rain_r = make_rain(), make_rain()

    # 2. Dark cinematic sub drone
    sub = (
        0.26 * np.sin(2.0 * np.pi * 36.7 * t)
        + 0.18 * np.sin(2.0 * np.pi * 37.3 * t)
        + 0.10 * np.sin(2.0 * np.pi * 55.0 * t) * (0.7 + 0.3 * np.sin(2.0 * np.pi * 0.12 * t))
    )
    left = rain_l + sub
    right = rain_r + sub

    # 3. Timed discrete SFX events
    for ev in events:
        kind = ev["kind"]
        at = float(ev["time_s"])
        idx = max(0, min(n - 1, int(at * sample_rate)))

        if kind == "ping":
            blen = min(n - idx, int(0.45 * sample_rate))
            bt = np.arange(blen, dtype=np.float32) / sample_rate
            sig = 0.48 * np.exp(-bt * 9.5) * (np.sin(2 * np.pi * 988 * bt) + 0.55 * np.sin(2 * np.pi * 1480 * bt))
            left[idx : idx + blen] += sig
            right[idx : idx + blen] += sig
        elif kind == "ring":
            for rep in range(2):
                r_idx = idx + int(rep * 1.15 * sample_rate)
                blen = min(n - r_idx, int(0.65 * sample_rate))
                if blen > 0:
                    bt = np.arange(blen, dtype=np.float32) / sample_rate
                    env = np.minimum(1.0, bt / 0.02) * np.minimum(1.0, (0.65 - bt) / 0.04)
                    sig = 0.24 * env * (np.sin(2 * np.pi * 440 * bt) + 0.85 * np.sin(2 * np.pi * 480 * bt))
                    left[r_idx : r_idx + blen] += sig
                    right[r_idx : r_idx + blen] += sig
        elif kind == "sting":
            blen = min(n - idx, int(2.2 * sample_rate))
            bt = np.arange(blen, dtype=np.float32) / sample_rate
            freq = 110.0 * np.exp(-bt * 2.5) + 30.0
            phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
            boom = 0.62 * np.exp(-bt * 1.9) * np.sin(phase)
            shriek = 0.14 * np.exp(-bt * 2.8) * (np.sin(2 * np.pi * 622 * bt) + 0.7 * np.sin(2 * np.pi * 932 * bt))
            left[idx : idx + blen] += boom + shriek
            right[idx : idx + blen] += boom + shriek
        elif kind == "disconnect":
            blen = min(n - idx, int(0.70 * sample_rate))
            bt = np.arange(blen, dtype=np.float32) / sample_rate
            sig = 0.30 * np.exp(-bt * 5.0) * np.sin(2 * np.pi * (420 - 260 * bt) * bt)
            left[idx : idx + blen] += sig
            right[idx : idx + blen] += sig

    # Master fade in/out
    env = np.ones(n, dtype=np.float32)
    fi, fo = min(int(0.5 * sample_rate), n // 4), min(int(1.2 * sample_rate), n // 4)
    env[:fi] = np.linspace(0.0, 1.0, fi, dtype=np.float32)
    env[-fo:] = np.linspace(1.0, 0.0, fo, dtype=np.float32)

    stereo = np.stack([left * env, right * env], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-4:
        stereo = stereo / peak * 0.68
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo.astype(np.float32), sample_rate, subtype="PCM_16")
    return out_path

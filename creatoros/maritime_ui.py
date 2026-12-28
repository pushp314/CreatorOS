"""Brand-new retro-brass maritime analog UI scenes (zero recycled phone-chat UI!).

Scene kinds:
- `brass_radio`: Vintage amber oscilloscope radio dial with LIVE audio-synced waveform!
- `nautical_radar`: Rotating emerald maritime sonar sweep + pulsing ship blips + lat/lon
- `logbook_page`: Aged parchment captain's logbook where ink lines type/reveal over time
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.config import BT709_VIDEO_FILTER, resolve_ffmpeg


def _font(size: int, style: str = "mono") -> ImageFont.FreeTypeFont:
    candidates = {
        "mono": [
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
        ],
        "serif": [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
            "/System/Library/Fonts/Palatino.ttc",
        ],
        "sans": [
            "/System/Library/Fonts/Supplemental/Futura.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ],
    }.get(style, ["/System/Library/Fonts/HelveticaNeue.ttc"])
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _audio_envelope(wav_path: Path | None, n_frames: int, fps: int) -> np.ndarray:
    if not wav_path or not wav_path.is_file():
        t = np.linspace(0, n_frames / max(1, fps), n_frames)
        return (0.35 + 0.35 * np.abs(np.sin(t * 7.5))).astype(np.float32)
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    env = np.zeros(n_frames, dtype=np.float32)
    spf = max(1, int(sr / fps))
    for i in range(n_frames):
        seg = data[i * spf : (i + 1) * spf]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg ** 2)))
    mx = float(np.percentile(env, 95)) + 1e-6
    return np.clip(env / mx, 0.0, 1.0)


def _draw_vignette(w: int, h: int, base_rgb: tuple[int, int, int]) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w * 0.5) / (w * 0.55)
    dy = (yy - h * 0.48) / (h * 0.55)
    r2 = np.clip(dx * dx + dy * dy, 0.0, 1.4)
    shade = np.clip(1.0 - 0.58 * r2, 0.25, 1.0)
    arr = np.stack([
        base_rgb[0] * shade,
        base_rgb[1] * shade,
        base_rgb[2] * shade,
    ], axis=2).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def render_maritime_ui_scene(
    scene: dict,
    out_mp4: Path,
    duration_s: float,
    *,
    wav_path: Path | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> float:
    ffmpeg = resolve_ffmpeg()
    n_frames = max(1, math.ceil(duration_s * fps))
    exact_dur = n_frames / fps
    kind = scene.get("ui_kind", "brass_radio")
    env = _audio_envelope(wav_path, n_frames, fps)

    f_title = _font(44, "sans")
    f_big = _font(88, "mono")
    f_med = _font(36, "mono")
    f_sm = _font(28, "mono")
    f_serif_lg = _font(54, "serif")
    f_serif = _font(38, "serif")

    if kind == "nautical_radar":
        bg = _draw_vignette(width, height, (12, 32, 30))
    elif kind == "logbook_page":
        bg = _draw_vignette(width, height, (46, 36, 24))
    else:
        bg = _draw_vignette(width, height, (28, 22, 16))

    # Subtle scanlines / parchment texture pre-baked once
    rng = np.random.default_rng(707)
    noise = rng.integers(-6, 7, (height, width, 1), dtype=np.int16)
    bg_arr = np.clip(np.asarray(bg, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    bg_img = Image.fromarray(bg_arr, mode="RGB")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            u = i / max(1, n_frames - 1)
            t = i / fps
            amp = float(env[i])
            frame = bg_img.copy().convert("RGBA")
            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)

            if kind == "brass_radio":
                # Outer brass chassis bezel
                bx0, by0, bx1, by1 = 76, 220, width - 76, 1520
                d.rounded_rectangle((bx0, by0, bx1, by1), radius=46, fill=(22, 18, 13, 235), outline=(196, 150, 74, 220), width=8)
                d.rounded_rectangle((bx0 + 18, by0 + 18, bx1 - 18, by1 - 18), radius=34, outline=(120, 88, 38, 120), width=2)
                # Top brass nameplate
                hdr = str(scene.get("header", "LIGHTHOUSE ZERO · CH 16")).upper()
                bb = d.textbbox((0, 0), hdr, font=f_sm)
                d.text(((width - (bb[2] - bb[0])) // 2, 290), hdr, font=f_sm, fill=(232, 190, 110, 240))
                # Frequency window
                freq = str(scene.get("frequency", "156.8 MHz"))
                d.rounded_rectangle((150, 365, width - 150, 505), radius=18, fill=(10, 8, 5, 255), outline=(214, 158, 66, 180), width=4)
                fb = d.textbbox((0, 0), freq, font=f_big)
                glow_a = int(170 + 80 * amp)
                d.text(((width - (fb[2] - fb[0])) // 2, 388), freq, font=f_big, fill=(255, 191, 73, glow_a))
                # Warm amber CRT oscilloscope synced LIVE to narration audio!
                ox0, oy0, ox1, oy1 = 136, 580, width - 136, 980
                d.rounded_rectangle((ox0, oy0, ox1, oy1), radius=24, fill=(14, 11, 6, 255), outline=(170, 128, 58, 190), width=5)
                # Grid lines
                for gx in range(ox0 + 60, ox1, 80):
                    d.line([(gx, oy0 + 10), (gx, oy1 - 10)], fill=(120, 88, 30, 55), width=1)
                for gy in range(oy0 + 50, oy1, 60):
                    d.line([(ox0 + 10, gy), (ox1 - 10, gy)], fill=(120, 88, 30, 55), width=1)
                cy = (oy0 + oy1) * 0.5
                pts = []
                for k in range(64):
                    px = ox0 + 20 + (ox1 - ox0 - 40) * (k / 63)
                    ph = k * 0.34 - t * 14.0
                    h_wave = (14 + 135 * amp) * math.sin(ph) * (0.45 + 0.55 * math.sin(math.pi * k / 63))
                    h_wave += (6 + 24 * amp) * math.sin(ph * 2.7 + t * 23.0)
                    pts.append((px, cy + h_wave))
                d.line(pts, fill=(255, 184, 58, 255), width=6)
                d.line([(p[0], p[1]) for p in pts], fill=(255, 240, 185, 220), width=2)
                # Speaker grille slits
                for gy in range(1065, 1345, 26):
                    d.rounded_rectangle((170, gy, width - 170, gy + 11), radius=5, fill=(44, 34, 22, 220), outline=(92, 70, 42, 100), width=1)
                # Live red transmit LED + status label
                led_on = (math.sin(t * 9.0) > -0.2) or amp > 0.25
                led_col = (248, 86, 68, 255) if led_on else (82, 28, 24, 220)
                d.ellipse((190, 1400, 228, 1438), fill=led_col, outline=(220, 175, 102, 180), width=3)
                lbl = str(scene.get("status", "INCOMING · TOMORROW'S DATE"))
                d.text((254, 1402), lbl, font=f_sm, fill=(244, 214, 152, 235))

            elif kind == "nautical_radar":
                cx, cy, rad = width // 2, 790, 390
                hdr = str(scene.get("header", "NORTH SEA · SECTOR 09")).upper()
                hb = d.textbbox((0, 0), hdr, font=f_title)
                d.text(((width - (hb[2] - hb[0])) // 2, 250), hdr, font=f_title, fill=(110, 245, 198, 240))
                # Concentric range rings & crosshairs
                d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(8, 26, 23, 245), outline=(72, 212, 168, 220), width=6)
                for f in (0.28, 0.54, 0.78):
                    rr = int(rad * f)
                    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(52, 168, 132, 105), width=2)
                d.line([(cx - rad, cy), (cx + rad, cy)], fill=(52, 168, 132, 95), width=2)
                d.line([(cx, cy - rad), (cx, cy + rad)], fill=(52, 168, 132, 95), width=2)
                # Rotating emerald sonar sweep wedge
                ang = (t * 1.65) % (2.0 * math.pi)
                for step in range(18):
                    a0 = ang - step * 0.045
                    a1 = a0 + 0.05
                    alpha = int(115 * (1.0 - step / 18) ** 1.4)
                    d.pieslice((cx - rad + 4, cy - rad + 4, cx + rad - 4, cy + rad - 4), start=math.degrees(a0), end=math.degrees(a1), fill=(52, 245, 178, alpha))
                ex = cx + math.cos(ang) * rad
                ey = cy + math.sin(ang) * rad
                d.line([(cx, cy), (ex, ey)], fill=(155, 255, 220, 255), width=4)
                # Approaching vessel blip drifting steadily toward the center lighthouse!
                bx = cx + int((0.68 - 0.36 * u) * rad)
                by = cy - int((0.52 - 0.24 * u) * rad)
                pulse = 10 + 18 * (0.5 + 0.5 * math.sin(t * 7.5))
                d.ellipse((bx - pulse, by - pulse, bx + pulse, by + pulse), outline=(251, 146, 60, 200), width=3)
                d.ellipse((bx - 10, by - 10, bx + 10, by + 10), fill=(255, 176, 66, 255))
                d.text((bx + 20, by - 18), str(scene.get("vessel", "NO TRANSPONDER")), font=f_sm, fill=(255, 198, 118, 240))
                # Coordinates & range readout below scope
                dist = max(0.2, 2.4 - 1.9 * u)
                c_txt = str(scene.get("coords", "58°41'N · 003°12'W"))
                d.rounded_rectangle((130, 1260, width - 130, 1440), radius=20, fill=(10, 24, 21, 220), outline=(66, 190, 152, 160), width=3)
                cb = d.textbbox((0, 0), c_txt, font=f_med)
                d.text(((width - (cb[2] - cb[0])) // 2, 1292), c_txt, font=f_med, fill=(138, 255, 216, 240))
                d_txt = f"RANGE: {dist:.1f} NM   ·   SPEED: 0.0 KT"
                db = d.textbbox((0, 0), d_txt, font=f_sm)
                d.text(((width - (db[2] - db[0])) // 2, 1362), d_txt, font=f_sm, fill=(255, 190, 100, 235))

            else:  # logbook_page
                px0, py0, px1, py1 = 84, 220, width - 84, 1510
                d.rounded_rectangle((px0, py0, px1, py1), radius=18, fill=(235, 219, 188, 250), outline=(120, 84, 46, 230), width=8)
                # Horizontal ruled notebook lines
                for ly in range(440, 1420, 92):
                    d.line([(px0 + 48, ly), (px1 - 48, ly)], fill=(176, 146, 104, 130), width=2)
                d.line([(px0 + 110, py0 + 24), (px0 + 110, py1 - 24)], fill=(182, 74, 62, 110), width=3)
                hdr = str(scene.get("header", "CAPTAIN'S LOG · ENTRY 419"))
                d.text((px0 + 140, 295), hdr, font=f_serif_lg, fill=(52, 34, 20, 245))
                sub = str(scene.get("date", "DATE: TOMORROW"))
                d.text((px0 + 140, 368), sub, font=f_med, fill=(164, 42, 34, 240))
                # Ink lines reveal progressively across the clip
                lines = scene.get("lines") or [
                    "Vessel sighted: THE MARROW.",
                    "Lantern lit. No crew aboard.",
                    "Compass needle spinning west.",
                    "Do not relight the beacon.",
                ]
                total_chars = max(1, sum(len(x) for x in lines))
                shown = int(total_chars * min(1.0, u * 1.18))
                used = 0
                y = 480
                for ln in lines:
                    take = max(0, min(len(ln), shown - used))
                    if take > 0:
                        d.text((px0 + 140, y), ln[:take], font=f_serif, fill=(38, 28, 22, 245))
                    used += len(ln)
                    y += 184
                # Stamp slam at end
                if u > 0.62:
                    stamp = str(scene.get("stamp", "WRITTEN BY: TOMAS"))
                    d.rounded_rectangle((px0 + 150, 1270, px1 - 120, 1380), radius=10, outline=(176, 36, 32, 230), width=6)
                    sb = d.textbbox((0, 0), stamp, font=f_med)
                    d.text(((px0 + 150 + px1 - 120 - (sb[2] - sb[0])) // 2, 1304), stamp, font=f_med, fill=(176, 36, 32, 235))

            frame = Image.alpha_composite(frame, ov).convert("RGB")
            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"Maritime UI render failed: {err[-1000:]}")
    tmp_mp4.replace(out_mp4)
    return exact_dur

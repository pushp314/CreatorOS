"""30 FPS animated smartphone UI scene renderer (1080x1920, pixel-perfect zero-typo text).

Produces crisp, modern dark-mode UI shots matching high-retention tech-horror Shorts:
- counter_drop: live ticking worldwide online counter (drops rapidly to 1 or 0!)
- incoming_call: pulsing ring avatar + "Calling.." + glowing hangup button
- live_chat: sliding chat bubbles, real letter-by-letter typing, bouncing "..." dots
- alert_zero: chilling red "0 / Connection lost" final card with subtle glitch flicker
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.config import BT709_VIDEO_FILTER, resolve_ffmpeg

FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"


def _font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size, index=index)
    except Exception:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            return ImageFont.load_default()


def _make_phone_backdrop(w: int, h: int, accent: tuple[int, int, int] = (24, 180, 155)) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Pre-render atmospheric bokeh background + sleek modern smartphone bezel."""
    rng = np.random.default_rng(707)
    yy, xx = np.ogrid[:h, :w]
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :, 0] = 5 + 8 * y_norm
    arr[:, :, 1] = 11 + 10 * (1.0 - y_norm)
    arr[:, :, 2] = 18 + 12 * (1.0 - y_norm)

    # Subtle bokeh glow points outside phone
    for _ in range(18):
        bx = float(rng.uniform(0, w))
        by = float(rng.uniform(0, h))
        br = float(rng.uniform(35, 110))
        d = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
        m = np.clip(1.0 - d / br, 0.0, 1.0) ** 2.0 * float(rng.uniform(0.08, 0.18))
        col = accent if rng.random() > 0.3 else (210, 105, 55)
        for c in range(3):
            arr[:, :, c] += col[c] * m

    bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Phone body
    px0, py0, px1, py1 = 96, 118, w - 96, h - 138
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # Outer glow shadow
    d.rounded_rectangle([px0 - 18, py0 - 18, px1 + 18, py1 + 18], radius=98, fill=(0, 0, 0, 185))
    # Metallic bezel
    d.rounded_rectangle([px0 - 8, py0 - 8, px1 + 8, py1 + 8], radius=88, fill=(28, 36, 46, 255), outline=(66, 86, 102, 220), width=4)
    # OLED screen interior
    d.rounded_rectangle([px0, py0, px1, py1], radius=78, fill=(9, 17, 26, 255))
    # Dynamic Island notch
    iw, ih = 210, 52
    ix0 = (w - iw) // 2
    iy0 = py0 + 26
    d.rounded_rectangle([ix0, iy0, ix0 + iw, iy0 + ih], radius=26, fill=(2, 4, 8, 255))
    # Status bar clock & icons
    f_stat = _font(FONT_SANS, 30, index=1)
    d.text((px0 + 58, py0 + 34), "3:04", font=f_stat, fill=(215, 228, 236, 235))
    # Signal bars + battery
    bx = px1 - 110
    by = py0 + 38
    d.rounded_rectangle([bx, by, bx + 54, by + 26], radius=6, outline=(210, 225, 232, 210), width=3)
    d.rounded_rectangle([bx + 5, by + 5, bx + 22, by + 21], radius=3, fill=(235, 70, 72, 240))  # low red battery!
    d.rectangle([bx + 55, by + 8, bx + 59, by + 18], fill=(210, 225, 232, 210))
    # Home bar
    d.rounded_rectangle([w // 2 - 150, py1 - 36, w // 2 + 150, py1 - 24], radius=6, fill=(140, 165, 180, 130))
    bg = Image.alpha_composite(bg, layer)
    return bg, (px0, py0, px1, py1)


def _draw_centered(d: ImageDraw.ImageDraw, w: int, y: int, text: str, font: ImageFont.FreeTypeFont, fill: tuple[int, int, int, int]) -> None:
    bb = d.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    d.text(((w - tw) // 2, y), text, font=font, fill=fill)


def _draw_radar(layer: Image.Image, cx: int, cy: int, r: int, t: float, col: tuple[int, int, int], alert: bool = False) -> None:
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*col, 75), width=3)
    d.ellipse([cx - int(r * 0.62), cy - int(r * 0.62), cx + int(r * 0.62), cy + int(r * 0.62)], outline=(*col, 48), width=2)
    # Dotted globe rings
    for row in range(-5, 6):
        ry = cy + int(row * (r / 5.5))
        half = int(math.sqrt(max(0.0, r * r - (ry - cy) ** 2)))
        for x in range(cx - half + 14, cx + half - 14, 24):
            d.ellipse([x - 2, ry - 2, x + 2, ry + 2], fill=(*col, 68))
    # Expanding pulse ring
    phase = (t * 0.85) % 1.0
    pr = int(r * (0.12 + 0.88 * phase))
    pa = int(170 * (1.0 - phase))
    d.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], outline=(*col, pa), width=5)
    # Center ping dot (red in alert mode)
    d_col = (255, 68, 62) if alert else (110, 255, 222)
    d.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], outline=(*d_col, 145), width=4)
    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(*d_col, 255))


def render_ui_scene(
    scene_spec: dict,
    out_mp4: Path,
    duration_s: float,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> float:
    """Render a crisp 30 FPS animated UI clip directly into H.264 MP4 via FFmpeg."""
    ffmpeg = resolve_ffmpeg()
    ui_kind = scene_spec["ui_kind"]
    total_frames = max(1, math.ceil(duration_s * fps))
    exact_dur = total_frames / fps

    is_alert = ui_kind == "alert_zero"
    accent = (210, 52, 54) if is_alert else (46, 212, 185)
    base_bg, (px0, py0, px1, py1) = _make_phone_backdrop(width, height, accent=accent)

    f_label = _font(FONT_SANS, 34, index=1)
    f_title = _font(FONT_SANS, 54, index=1)
    f_big_num = _font(FONT_SANS, 108, index=1)
    f_huge_zero = _font(FONT_SANS, 255, index=1)
    f_msg = _font(FONT_SANS, 44, index=0)
    f_msg_b = _font(FONT_SANS, 44, index=1)
    f_small = _font(FONT_SANS, 30, index=0)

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
    logger.info(f"Rendering UI scene {ui_kind} ({exact_dur:.2f}s, {total_frames} frames) -> {out_mp4.name}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    rng = np.random.default_rng(1313)

    try:
        for f in range(total_frames):
            t = f / fps
            prog = t / max(exact_dur, 0.01)
            canvas = base_bg.copy()
            layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)

            if ui_kind == "counter_drop":
                start_val = int(scene_spec.get("start_count", 8_142_900_000))
                end_val = int(scene_spec.get("end_count", 1))
                # Sharp exponential plunge hitting end_count at 78% of the shot!
                eased = min(1.0, prog / 0.78) ** 0.35
                # Smoothly collapse digit-by-digit down to 1
                cur = int(round(start_val * ((1.0 - eased) ** 3.6))) + end_val
                if prog >= 0.78:
                    cur = end_val
                _draw_centered(d, width, 310, scene_spec.get("header", "GLOBAL GRID"), f_label, (140, 178, 190, 220))
                _draw_radar(layer, width // 2, 690, 235, t, accent, alert=(cur <= 1))
                _draw_centered(d, width, 1020, scene_spec.get("sub_label", "DEVICES ONLINE"), f_label, (185, 206, 215, 225))
                num_col = (255, 76, 68, 255) if cur <= 1 else (240, 248, 252, 255)
                _draw_centered(d, width, 1095, f"{cur:,}", f_big_num, num_col)
                if cur <= 1:
                    _draw_centered(d, width, 1255, "Only you.", f_msg, (238, 92, 86, int(235 * min(1.0, (prog - 0.78) * 6))))

            elif ui_kind == "incoming_call":
                caller = scene_spec.get("caller", "Mom")
                initial = caller[:1].upper()
                sub = scene_spec.get("subtitle", "Calling") + "." * (1 + int(t * 2.5) % 3)
                cx, cy = width // 2, 660
                # Pulsing rings
                for k in range(3):
                    ph = ((t * 0.9) + k / 3.0) % 1.0
                    rr = int(130 + ph * 165)
                    aa = int(150 * (1.0 - ph))
                    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(218, 120, 62, aa), width=5)
                d.ellipse([cx - 122, cy - 122, cx + 122, cy + 122], fill=(204, 104, 52, 255))
                _draw_centered(d, width, cy - 66, initial, f_big_num, (255, 250, 244, 255))
                _draw_centered(d, width, 860, caller, _font(FONT_SANS, 78, index=1), (242, 246, 250, 255))
                _draw_centered(d, width, 965, sub, f_msg, (108, 224, 200, 235))
                # Red end-call button
                by = 1360
                d.ellipse([cx - 72, by - 72, cx + 72, by + 72], fill=(224, 54, 56, 255))
                d.arc([cx - 34, by - 12, cx + 34, by + 34], start=200, end=340, fill=(255, 255, 255, 255), width=8)

            elif ui_kind == "live_chat":
                sender = scene_spec.get("sender", "Unknown")
                banner = scene_spec.get("banner", "1 device joined your tower")
                incoming = scene_spec.get("incoming", "Look up.")
                typing_text = scene_spec.get("reply", "Who is this?")
                show_dots_after = float(scene_spec.get("dots_at", 0.72))

                # Header bar
                d.ellipse([px0 + 48, py0 + 132, px0 + 144, py0 + 228], fill=(38, 52, 68, 255))
                d.text((px0 + 82, py0 + 150), "?", font=f_title, fill=(205, 220, 232, 240))
                d.text((px0 + 174, py0 + 138), sender, font=f_msg_b, fill=(240, 246, 250, 255))
                d.ellipse([px0 + 174, py0 + 198, px0 + 192, py0 + 216], fill=(58, 232, 192, 255))
                d.text((px0 + 206, py0 + 190), "Online • 12m away", font=f_small, fill=(108, 228, 198, 235))
                d.line([(px0 + 30, py0 + 260), (px1 - 30, py0 + 260)], fill=(42, 60, 76, 190), width=2)

                # System banner pill
                _draw_centered(d, width, py0 + 300, "3:04 AM", f_small, (130, 152, 168, 210))
                d.rounded_rectangle([px0 + 95, py0 + 358, px1 - 95, py0 + 448], radius=44, fill=(18, 54, 58, 245))
                d.ellipse([px0 + 132, py0 + 394, px0 + 152, py0 + 414], fill=(64, 240, 202, 255))
                d.text((px0 + 174, py0 + 379), banner, font=_font(FONT_SANS, 34, index=1), fill=(116, 246, 216, 255))

                # Incoming message bubble (slides in at 0.25s)
                if t >= 0.22:
                    slide = max(0.0, 1.0 - (t - 0.22) / 0.25) ** 2
                    by = int(py0 + 505 + slide * 40)
                    bw = min(px1 - px0 - 160, max(260, len(incoming) * 28 + 80))
                    d.rounded_rectangle([px0 + 54, by, px0 + 54 + bw, by + 104], radius=34, fill=(44, 62, 82, 255))
                    d.text((px0 + 92, by + 26), incoming, font=f_msg_b, fill=(242, 248, 252, 255))

                # Reply typing inside bottom input box -> sends bubble at 0.62!
                inp_y0, inp_y1 = py1 - 165, py1 - 68
                d.rounded_rectangle([px0 + 46, inp_y0, px1 - 158, inp_y1], radius=48, fill=(22, 34, 46, 255), outline=(56, 78, 96, 200), width=2)
                d.ellipse([px1 - 134, inp_y0 + 4, px1 - 46, inp_y1 - 4], fill=(62, 214, 184, 255))
                ax, ay = px1 - 90, (inp_y0 + inp_y1) // 2
                d.line([(ax, ay + 16), (ax, ay - 16)], fill=(8, 20, 24, 255), width=6)
                d.line([(ax - 12, ay - 4), (ax, ay - 18), (ax + 12, ay - 4)], fill=(8, 20, 24, 255), width=6)

                if prog < 0.60:
                    type_prog = max(0.0, min(1.0, (prog - 0.14) / 0.42))
                    n_chars = int(round(type_prog * len(typing_text)))
                    shown = typing_text[:n_chars]
                    cursor = "|" if (int(t * 3.5) % 2 == 0) else ""
                    if shown:
                        d.text((px0 + 84, inp_y0 + 24), shown + cursor, font=f_msg, fill=(238, 244, 248, 245))
                    else:
                        d.text((px0 + 84, inp_y0 + 24), "Message", font=f_msg, fill=(115, 136, 152, 200))
                else:
                    d.text((px0 + 84, inp_y0 + 24), "Message", font=f_msg, fill=(115, 136, 152, 200))
                    # Sent bubble on right!
                    slide = max(0.0, 1.0 - (prog - 0.60) / 0.08) ** 2
                    ry = int(py0 + 665 + slide * 35)
                    rw = min(px1 - px0 - 150, max(260, len(typing_text) * 28 + 84))
                    d.rounded_rectangle([px1 - 54 - rw, ry, px1 - 54, ry + 104], radius=34, fill=(84, 226, 198, 255))
                    d.text((px1 - 54 - rw + 40, ry + 26), typing_text, font=f_msg_b, fill=(10, 26, 28, 255))

                # Bouncing typing indicator "..."!
                if prog >= show_dots_after:
                    dy = py0 + 820
                    d.rounded_rectangle([px0 + 54, dy, px0 + 236, dy + 92], radius=34, fill=(44, 62, 82, 255))
                    for k in range(3):
                        bounce = int(math.sin(t * 8.0 - k * 0.9) * 8)
                        dx = px0 + 102 + k * 42
                        d.ellipse([dx - 11, dy + 35 + bounce, dx + 11, dy + 57 + bounce], fill=(228, 236, 244, 255))

            elif ui_kind == "alert_zero":
                _draw_centered(d, width, 310, scene_spec.get("header", "GLOBAL GRID"), f_label, (175, 145, 145, 220))
                _draw_radar(layer, width // 2, 680, 225, t, (220, 54, 58), alert=True)
                _draw_centered(d, width, 995, scene_spec.get("sub_label", "DEVICES ONLINE"), f_label, (215, 190, 190, 235))
                # Subtle horror glitch jitter on zero
                gx = int(rng.integers(-8, 9)) if (f % 11 in (0, 1)) else 0
                if gx:
                    _draw_centered(d, width + gx * 2, 1045, "0", f_huge_zero, (60, 220, 255, 110))
                _draw_centered(d, width, 1045, "0", f_huge_zero, (245, 68, 58, 255))
                _draw_centered(d, width, 1345, scene_spec.get("status", "Connection lost"), _font(FONT_MONO, 48, index=0), (242, 84, 78, 245))

            canvas = Image.alpha_composite(canvas, layer)
            # Soft vignette around phone edges + crisp quick fade in/out
            fade = 1.0
            if t < 0.14:
                fade = t / 0.14
            elif exact_dur - t < 0.14:
                fade = max(0.0, (exact_dur - t) / 0.14)
            rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
            if fade < 0.999:
                rgb = (rgb.astype(np.float32) * fade).astype(np.uint8)
            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg UI scene render failed ({rc}): {err[-1000:]}")

    tmp_mp4.replace(out_mp4)
    return exact_dur

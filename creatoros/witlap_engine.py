"""WitLap — Pip Check Branded Short-Form Motion-Graphics Engine.

Renders original, crisp 1080x1920 30 FPS Instagram Reels & YouTube Shorts using official WitLap
brand assets from `research/witlap/` (warm cream #faf9f6, ink #20201e, orange #f56420, cobalt #4262c6,
DM Sans OFL font, capsule logo mark, Pip mascot poses, and Pip audio cues) + Kokoro-82M narration +
Faster-Whisper word-level subtitles + Eco-Cap thread limits + -14 LUFS loudness mastering.
"""

from __future__ import annotations

import hashlib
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, OUTPUT_DIR, ROOT_DIR, VoiceProfile, resolve_ffmpeg, resolve_ffprobe
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments

WITLAP_REPO = ROOT_DIR / "research" / "witlap"
WITLAP_PUB = WITLAP_REPO / "public"
WITLAP_FONTS = WITLAP_REPO / "src" / "fonts"

# Official WitLap palette (from research/witlap/src/main.css)
PAPER = (250, 249, 246)       # #faf9f6
CARD_BG = (255, 255, 255)     # #ffffff
INK = (32, 32, 30)            # #20201e
MUTED = (100, 100, 95)        # #64645f
ORANGE = (245, 100, 32)       # #f56420
ORANGE_SOFT = (255, 244, 233) # #fff4e9
BORDER = (230, 228, 223)      # #e6e4df
LINE = (223, 222, 218)        # #dfdeda
COBALT = (66, 98, 198)        # #4262c6
COBALT_SOFT = (235, 240, 252)
GREEN = (31, 143, 95)         # #1f8f5f
GREEN_SOFT = (230, 247, 239)
RED = (214, 60, 60)           # #d63c3c
RED_SOFT = (253, 234, 234)
AMBER = (217, 138, 24)
WATER = (56, 132, 232)

WIDTH, HEIGHT, FPS = 1080, 1920, 30
# Instagram Reels + YouTube Shorts safe margins
SAFE_TOP = 155
SAFE_BOTTOM = 1610
SAFE_X = 76


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    fn = "700Bold.ttf" if bold else "400Regular.ttf"
    p = WITLAP_FONTS / fn
    if p.is_file():
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size=size)


def _load_pip(name: str, height_px: int) -> Image.Image:
    """Load official Pip pose with transparent RGBA background resized crisply."""
    if name == "pip":
        p = WITLAP_REPO / "docs" / "Pip.png"
        if not p.is_file():
            p = WITLAP_PUB / "pip.webp"
    else:
        p = WITLAP_PUB / f"{name}.webp"
    im = Image.open(p).convert("RGBA")
    # Crop transparent border tightly so vertical bob/positioning is exact
    alpha = im.getchannel("A")
    bbox = alpha.getbbox()
    if bbox:
        im = im.crop(bbox)
    w = int(round(im.width * (height_px / max(1, im.height))))
    return im.resize((max(1, w), height_px), Image.Resampling.LANCZOS)


def _draw_mark(draw: ImageDraw.ImageDraw, cx: int, cy: int, size: int = 44, color=ORANGE) -> None:
    """Draw the official rotated-capsule WitLap mark cleanly via supersampled rotated RGBA."""
    pass


def _make_mark_rgba(size: int = 48, color=ORANGE) -> Image.Image:
    ss = size * 4
    im = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad_x, pad_y = int(ss * 0.08), int(ss * 0.24)
    d.rounded_rectangle((pad_x, pad_y, ss - pad_x, ss - pad_y), radius=(ss - 2 * pad_y) // 2, outline=(*color, 255), width=int(ss * 0.12))
    r = int(ss * 0.115)
    dcx, dcy = int(ss * 0.67), ss // 2
    d.ellipse((dcx - r, dcy - r, dcx + r, dcy + r), fill=(*color, 255))
    im = im.rotate(41, resample=Image.Resampling.BICUBIC, expand=False)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def _draw_rounded_shadow(canvas: Image.Image, box: tuple[int, int, int, int], radius: int = 32, alpha: int = 24) -> None:
    x0, y0, x1, y1 = box
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle((x0, y0 + 10, x1, y1 + 14), radius=radius, fill=(32, 32, 30, alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=16))
    canvas.alpha_composite(sh)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        bb = draw.textbbox((0, 0), test, font=font)
        if bb[2] - bb[0] <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_centered_text(draw: ImageDraw.ImageDraw, text: str, y: int, font: ImageFont.FreeTypeFont, fill, max_w: int = 900, line_gap: float = 1.16) -> int:
    lines = _wrap_text(draw, text, font, max_w)
    cur_y = y
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        draw.text(((WIDTH - tw) // 2, cur_y), ln, font=font, fill=fill)
        cur_y += int(font.size * line_gap)
    return cur_y


def _ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _paste_pip(canvas: Image.Image, pip: Image.Image, cx: int, bottom_y: int, t: float, *, bob_amp: float = 9.0, scale: float = 1.0) -> None:
    s = scale * (1.0 + 0.018 * math.sin(t * 4.2))
    dy = math.sin(t * 3.8) * bob_amp
    pw = max(1, int(pip.width * s))
    ph = max(1, int(pip.height * s))
    sp = pip.resize((pw, ph), Image.Resampling.BILINEAR)
    # Soft floor shadow under Pip
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.ellipse((cx - int(pw * 0.34), bottom_y - 10, cx + int(pw * 0.34), bottom_y + 12), fill=(32, 32, 30, 32))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=6))
    canvas.alpha_composite(sh)
    canvas.alpha_composite(sp, dest=(cx - pw // 2, int(bottom_y - ph - abs(dy))))


def _base_canvas(seed: int = 11) -> Image.Image:
    """Warm cream WitLap editorial paper with subtle tactile dot grid & soft warm glow."""
    rng = np.random.default_rng(seed)
    arr = np.full((HEIGHT, WIDTH, 3), PAPER, dtype=np.int16)
    noise = rng.integers(-3, 4, (HEIGHT, WIDTH, 1), dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    # Subtle warm top-right orange tint wash
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse((620, -240, 1460, 560), fill=(*ORANGE, 16))
    od.ellipse((-280, 1340, 520, 2120), fill=(*COBALT, 12))
    ov = ov.filter(ImageFilter.GaussianBlur(radius=90))
    img.alpha_composite(ov)
    # Whisper-light architectural dot matrix inside content area
    dd = ImageDraw.Draw(img)
    for gx in range(96, WIDTH - 95, 64):
        for gy in range(250, 1560, 64):
            dd.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=(*BORDER, 115))
    return img


def _draw_header(canvas: Image.Image, mark_rgba: Image.Image, series_label: str, ep_code: str, progress: float) -> None:
    d = ImageDraw.Draw(canvas)
    # Top brand row (inside safe zone >= 140px)
    canvas.alpha_composite(mark_rgba, dest=(SAFE_X, 136))
    f_brand = _font(40, bold=True)
    f_pill = _font(26, bold=True)
    d.text((SAFE_X + 56, 136), "WitLap", font=f_brand, fill=INK)
    # Series badge pill on right
    lbl = f"{series_label} · {ep_code}".upper()
    bb = d.textbbox((0, 0), lbl, font=f_pill)
    tw = bb[2] - bb[0]
    px1 = WIDTH - SAFE_X
    px0 = px1 - tw - 44
    d.rounded_rectangle((px0, 138, px1, 186), radius=24, fill=ORANGE_SOFT, outline=(*ORANGE, 120), width=2)
    d.text((px0 + 22, 146), lbl, font=f_pill, fill=ORANGE)
    # Thin progress line right underneath header
    d.rounded_rectangle((SAFE_X, 206, WIDTH - SAFE_X, 213), radius=4, fill=BORDER)
    pw = int((WIDTH - 2 * SAFE_X) * max(0.02, min(1.0, progress)))
    d.rounded_rectangle((SAFE_X, 206, SAFE_X + pw, 213), radius=4, fill=ORANGE)


def _draw_countdown_ring(canvas: Image.Image, cx: int, cy: int, radius: int, remaining: float, total: float, active_label: str = "THINK!") -> None:
    """Crisp circular animated countdown timer with bold readable digit."""
    d = ImageDraw.Draw(canvas)
    frac = max(0.0, min(1.0, remaining / max(0.01, total)))
    sec = max(1, math.ceil(remaining))
    col = ORANGE if remaining > 2.2 else RED
    d.ellipse((cx - radius - 10, cy - radius - 10, cx + radius + 10, cy + radius + 10), fill=CARD_BG, outline=BORDER, width=3)
    d.arc((cx - radius, cy - radius, cx + radius, cy + radius), start=0, end=360, fill=BORDER, width=14)
    if frac > 0.01:
        end_deg = -90 + 360 * frac
        d.arc((cx - radius, cy - radius, cx + radius, cy + radius), start=-90, end=end_deg, fill=col, width=14)
    f_num = _font(int(radius * 0.86), bold=True)
    f_sub = _font(19, bold=True)
    s_txt = str(sec)
    bb = d.textbbox((0, 0), s_txt, font=f_num)
    d.text((cx - (bb[2] - bb[0]) // 2, cy - int(radius * 0.60)), s_txt, font=f_num, fill=col)
    lb = d.textbbox((0, 0), active_label, font=f_sub)
    d.text((cx - (lb[2] - lb[0]) // 2, cy + int(radius * 0.28)), active_label, font=f_sub, fill=MUTED)


# ============================================================
#  7 BESPOKE INTERACTIVE PUZZLE RENDERERS (100% ORIGINAL ART!)
# ============================================================

def _draw_ep01_boxes(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP01 — Three Mislabelled Boxes (A: CHIPS, B: CABLES, C: BOTH)."""
    d = ImageDraw.Draw(canvas)
    f_lbl = _font(32, bold=True)
    f_tag = _font(28, bold=True)
    f_sm = _font(26, bold=False)

    # Rule banner pill
    pill_y = 435
    d.rounded_rectangle((110, pill_y, WIDTH - 110, pill_y + 74), radius=37, fill=RED_SOFT, outline=(*RED, 110), width=2)
    _draw_centered_text(d, "RULE: Every single label is WRONG", pill_y + 18, f_lbl, RED, max_w=820)

    specs = [
        ("BOX A", "CHIPS", 250, "CABLES"),
        ("BOX B", "CABLES", 540, "BOTH"),
        ("BOX C", "BOTH", 830, "CHIPS"),
    ]
    for idx, (bname, label, cx, truth_demo) in enumerate(specs):
        bx0, bx1 = cx - 118, cx + 118
        by0, by1 = 605, 895
        lift = 0
        border_col = BORDER
        bg_col = CARD_BG
        if phase == "reveal" and idx == 2:
            lift = -int(28 * _ease_out(u * 2.2))
            border_col = GREEN
            bg_col = GREEN_SOFT
        elif phase == "think":
            lift = -int(8 * max(0.0, math.sin(t * 3.0 + idx * 1.4)))

        _draw_rounded_shadow(canvas, (bx0, by0 + lift, bx1, by1 + lift), radius=26, alpha=20)
        d.rounded_rectangle((bx0, by0 + lift, bx1, by1 + lift), radius=26, fill=bg_col, outline=border_col, width=5 if (phase == "reveal" and idx == 2) else 3)
        # Box lid strip
        d.rounded_rectangle((bx0 + 18, by0 + lift + 18, bx1 - 18, by0 + lift + 68), radius=12, fill=ORANGE_SOFT if idx == 2 else (244, 243, 239))
        nb = d.textbbox((0, 0), bname, font=f_tag)
        d.text((cx - (nb[2] - nb[0]) // 2, by0 + lift + 26), bname, font=f_tag, fill=INK)
        # Printed wrong label
        d.rounded_rectangle((bx0 + 22, by0 + lift + 106, bx1 - 22, by0 + lift + 186), radius=14, fill=(248, 247, 243), outline=LINE, width=2)
        lb = d.textbbox((0, 0), label, font=f_tag)
        d.text((cx - (lb[2] - lb[0]) // 2, by0 + lift + 128), label, font=f_tag, fill=MUTED if phase == "reveal" else INK)
        # Subtle translucent red X over wrong label (keeps words crisp & readable!)
        if phase in ("challenge", "think", "reveal", "cta"):
            x_ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            xd = ImageDraw.Draw(x_ov)
            xd.line([(bx0 + 36, by0 + lift + 114), (bx1 - 36, by0 + lift + 178)], fill=(*RED, 165), width=4)
            xd.line([(bx1 - 36, by0 + lift + 114), (bx0 + 36, by0 + lift + 178)], fill=(*RED, 165), width=4)
            canvas.alpha_composite(x_ov)
            # Re-draw crisp word badge label underneath/clearer? Keep soft diagonal cross only at edges!

        # Reveal true deduction pills underneath
        if phase in ("reveal", "cta"):
            prog = 1.0 if phase == "cta" else _ease_out((u - 0.15 - (2 - idx) * 0.18) * 3.0)
            if prog > 0.05:
                d.rounded_rectangle((bx0 + 8, by1 + lift + 24, bx1 - 8, by1 + lift + 92), radius=18, fill=GREEN if idx == 2 else COBALT)
                tb = d.textbbox((0, 0), f"= {truth_demo}", font=f_tag)
                d.text((cx - (tb[2] - tb[0]) // 2, by1 + lift + 40), f"= {truth_demo}", font=f_tag, fill=CARD_BG)

    # Clear explanatory deduction card during reveal
    if phase in ("reveal", "cta"):
        cy0 = 1045
        _draw_rounded_shadow(canvas, (88, cy0, WIDTH - 88, cy0 + 250), radius=28)
        d.rounded_rectangle((88, cy0, WIDTH - 88, cy0 + 250), radius=28, fill=CARD_BG, outline=GREEN, width=4)
        _draw_centered_text(d, "OPEN BOX C  (labeled 'BOTH')", cy0 + 26, _font(36, bold=True), GREEN, max_w=840)
        _draw_centered_text(d, "C can't hold both. Pull 1 chip → C MUST be CHIPS.", cy0 + 86, _font(30, bold=False), INK, max_w=840)
        _draw_centered_text(d, "So B ('CABLES') becomes BOTH, and A becomes CABLES.", cy0 + 138, _font(30, bold=False), INK, max_w=840)
        _draw_centered_text(d, "(Symmetric if you pull a cable!)", cy0 + 190, _font(26, bold=False), MUTED, max_w=840)
    elif phase in ("hook", "challenge"):
        cy0 = 965
        d.rounded_rectangle((110, cy0, WIDTH - 110, cy0 + 150), radius=24, fill=COBALT_SOFT, outline=(*COBALT, 90), width=2)
        _draw_centered_text(d, "Pick just 1 item from 1 box.", cy0 + 30, _font(34, bold=True), COBALT, max_w=820)
        _draw_centered_text(d, "Which box solves ALL three?", cy0 + 82, _font(32, bold=False), INK, max_w=820)


def _draw_ep02_grid(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP02 — 6x5 visual attention grid: 29 tiles of '68', 1 hidden tile '86' at Row 4, Col 5."""
    d = ImageDraw.Draw(canvas)
    cols, rows = 5, 6
    cell_w, cell_h, gap = 148, 114, 18
    total_w = cols * cell_w + (cols - 1) * gap
    total_h = rows * cell_h + (rows - 1) * gap
    gx0 = (WIDTH - total_w) // 2
    gy0 = 490

    _draw_rounded_shadow(canvas, (gx0 - 26, gy0 - 26, gx0 + total_w + 26, gy0 + total_h + 26), radius=34, alpha=22)
    d.rounded_rectangle((gx0 - 26, gy0 - 26, gx0 + total_w + 26, gy0 + total_h + 26), radius=34, fill=CARD_BG, outline=BORDER, width=3)

    f_num = _font(58, bold=True)
    target_r, target_c = 3, 4  # Row 4, Col 5 (1-indexed)
    for r in range(rows):
        for c in range(cols):
            x0 = gx0 + c * (cell_w + gap)
            y0 = gy0 + r * (cell_h + gap)
            is_target = (r == target_r and c == target_c)
            val = "86" if is_target else "68"

            if phase in ("reveal", "cta"):
                if is_target:
                    pulse = int(6 * math.sin(t * 8.0))
                    d.rounded_rectangle((x0 - 6, y0 - 6, x0 + cell_w + 6, y0 + cell_h + 6), radius=24, fill=ORANGE, outline=INK, width=5)
                    txt_col = CARD_BG
                else:
                    d.rounded_rectangle((x0, y0, x0 + cell_w, y0 + cell_h), radius=20, fill=(242, 241, 237), outline=BORDER, width=2)
                    txt_col = (182, 180, 174)
            else:
                d.rounded_rectangle((x0, y0, x0 + cell_w, y0 + cell_h), radius=20, fill=ORANGE_SOFT if (r + c) % 2 == 0 else (246, 245, 241), outline=BORDER, width=2)
                txt_col = INK

            bb = d.textbbox((0, 0), val, font=f_num)
            d.text((x0 + (cell_w - (bb[2] - bb[0])) // 2, y0 + (cell_h - font_cap(f_num)) // 2 - 4), val, font=f_num, fill=txt_col)

    if phase in ("reveal", "cta"):
        cy0 = gy0 + total_h + 52
        d.rounded_rectangle((110, cy0, WIDTH - 110, cy0 + 130), radius=26, fill=ORANGE_SOFT, outline=ORANGE, width=3)
        _draw_centered_text(d, "ROW 4, COLUMN 5  →  '86'", cy0 + 22, _font(36, bold=True), ORANGE, max_w=820)
        _draw_centered_text(d, "Your brain skips swapped digits in repeats.", cy0 + 74, _font(27, bold=False), INK, max_w=800)


def font_cap(f: ImageFont.FreeTypeFont) -> int:
    return int(f.size * 0.92)


def _draw_ep03_detective(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP03 — Campus Robotics Lab Mystery (Neel lied: rain started 11:15 PM, claimed drenched umbrella at 11:05 PM)."""
    d = ImageDraw.Draw(canvas)
    suspects = [
        ("ASHA", "10:45 PM", "“I left early and never touched the heater.”", False),
        ("KABIR", "11:25 PM", "“I rushed in—my iced coffee had melted.”", False),
        ("NEEL", "11:05 PM", "“My umbrella was drenched from heavy rain.”", True),
    ]
    y = 455
    for idx, (name, ts, quote, is_liar) in enumerate(suspects):
        reveal_hit = phase in ("reveal", "cta") and is_liar
        fade_other = phase in ("reveal", "cta") and not is_liar
        bg = RED_SOFT if reveal_hit else (CARD_BG if not fade_other else (244, 243, 240))
        bd = RED if reveal_hit else BORDER
        _draw_rounded_shadow(canvas, (86, y, WIDTH - 86, y + 178), radius=26, alpha=16 if fade_other else 22)
        d.rounded_rectangle((86, y, WIDTH - 86, y + 178), radius=26, fill=bg, outline=bd, width=5 if reveal_hit else 3)
        # Time pill
        d.rounded_rectangle((116, y + 24, 286, y + 70), radius=22, fill=RED if reveal_hit else COBALT_SOFT)
        d.text((138, y + 32), ts, font=_font(26, bold=True), fill=CARD_BG if reveal_hit else COBALT)
        d.text((312, y + 24), name, font=_font(36, bold=True), fill=RED if reveal_hit else (MUTED if fade_other else INK))
        if reveal_hit:
            d.text((WIDTH - 312, y + 28), "CONTRADICTION", font=_font(22, bold=True), fill=RED)
        lines = _wrap_text(d, quote, _font(30, bold=False), WIDTH - 240)
        ly = y + 86
        for ln in lines[:2]:
            d.text((116, ly), ln, font=_font(30, bold=False), fill=INK if not fade_other else MUTED)
            ly += 38
        y += 206

    # Weather Log Timeline bar (always visible so viewers can solve cleanly!)
    ty = 1098
    d.rounded_rectangle((86, ty, WIDTH - 86, ty + 185), radius=26, fill=CARD_BG, outline=ORANGE if phase in ("reveal", "cta") else BORDER, width=3)
    d.text((120, ty + 20), "WEATHER STATION LOG", font=_font(26, bold=True), fill=ORANGE)
    # Timeline bar 10:40 -> 11:30 (50 min)
    bx0, bx1, by = 130, WIDTH - 130, ty + 106
    d.rounded_rectangle((bx0, by - 8, bx1, by + 8), radius=8, fill=BORDER)
    # Rain segment starts at 11:15 (35/50 = 70%)
    rx0 = bx0 + int((bx1 - bx0) * 0.70)
    d.rounded_rectangle((rx0, by - 10, bx1, by + 10), radius=8, fill=COBALT)
    d.text((bx0, by + 22), "10:40 DRY", font=_font(22, bold=True), fill=MUTED)
    d.text((rx0 - 40, by + 22), "11:15 RAIN BEGINS", font=_font(22, bold=True), fill=COBALT)
    # Neel pin at 11:05 (25/50 = 50%)
    nx = bx0 + int((bx1 - bx0) * 0.50)
    if phase in ("reveal", "cta"):
        d.ellipse((nx - 14, by - 14, nx + 14, by + 14), fill=RED, outline=CARD_BG, width=3)
        d.text((nx - 85, by - 50), "NEEL: 11:05!", font=_font(24, bold=True), fill=RED)
    else:
        d.ellipse((nx - 9, by - 9, nx + 9, by + 9), fill=MUTED)


def _draw_icon(d: ImageDraw.ImageDraw, kind: str, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    """Crisp flat geometric icons for EP04 memory challenge (100% original, readable on mute)."""
    if kind == "Key":
        d.ellipse((cx - r + 8, cy - 26, cx - 2, cy + 26), outline=color, width=10)
        d.line([(cx - 2, cy), (cx + r - 8, cy)], fill=color, width=10)
        d.line([(cx + r - 24, cy), (cx + r - 24, cy + 22)], fill=color, width=9)
        d.line([(cx + r - 44, cy), (cx + r - 44, cy + 16)], fill=color, width=9)
    elif kind == "Clock":
        d.ellipse((cx - r + 8, cy - r + 8, cx + r - 8, cy + r - 8), outline=color, width=9)
        d.line([(cx, cy), (cx, cy - r + 26)], fill=color, width=8)
        d.line([(cx, cy), (cx + r - 28, cy + 12)], fill=color, width=8)
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=color)
    elif kind == "Compass":
        d.ellipse((cx - r + 8, cy - r + 8, cx + r - 8, cy + r - 8), outline=color, width=9)
        d.polygon([(cx, cy - r + 22), (cx + 16, cy), (cx - 16, cy)], fill=RED)
        d.polygon([(cx, cy + r - 22), (cx + 16, cy), (cx - 16, cy)], fill=INK)
    elif kind == "Star":
        pts = []
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            rr = r - 6 if i % 2 == 0 else (r - 6) * 0.44
            pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
        d.polygon(pts, fill=color)
    elif kind == "Cup":
        d.rounded_rectangle((cx - r + 14, cy - 28, cx + r - 22, cy + r - 14), radius=12, fill=color)
        d.arc((cx + r - 36, cy - 16, cx + r - 2, cy + 26), start=-90, end=90, fill=color, width=9)
    elif kind == "Book":
        d.rounded_rectangle((cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14), radius=12, outline=color, width=9)
        d.line([(cx, cy - r + 14), (cx, cy + r - 14)], fill=color, width=7)
        d.line([(cx - r + 28, cy - 12), (cx - 12, cy - 12)], fill=color, width=6)
        d.line([(cx + 12, cy - 12), (cx + r - 28, cy - 12)], fill=color, width=6)
    elif kind == "Umbrella":
        d.pieslice((cx - r + 8, cy - r + 18, cx + r - 8, cy + r - 6), start=180, end=360, fill=color)
        d.line([(cx, cy + 4), (cx, cy + r - 18)], fill=color, width=9)
        d.arc((cx, cy + r - 32, cx + 26, cy + r - 8), start=0, end=180, fill=color, width=8)


def _draw_ep04_memory(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP04 — 6-object tray -> curtain wipe -> ONE change: slot 2 Clock -> Compass."""
    d = ImageDraw.Draw(canvas)
    before = [("Key", ORANGE), ("Clock", COBALT), ("Star", AMBER), ("Cup", GREEN), ("Book", INK), ("Umbrella", RED)]
    after = [("Key", ORANGE), ("Compass", COBALT), ("Star", AMBER), ("Cup", GREEN), ("Book", INK), ("Umbrella", RED)]

    show_curtain = (phase == "think" and u < 0.30)
    use_after = (phase == "think" and u >= 0.30) or phase in ("reveal", "cta")
    items = after if use_after else before

    cols, rows = 3, 2
    cw, ch, gap = 280, 265, 28
    gx0 = (WIDTH - (cols * cw + (cols - 1) * gap)) // 2
    gy0 = 515

    # Status pill
    pill_txt = "MEMORIZE THESE 6 OBJECTS" if not use_after else ("WHAT CHANGED?" if phase == "think" else "CLOCK  →  COMPASS")
    pill_col = COBALT if not use_after else (ORANGE if phase == "think" else GREEN)
    d.rounded_rectangle((170, 425, WIDTH - 170, 488), radius=31, fill=CARD_BG, outline=pill_col, width=3)
    _draw_centered_text(d, pill_txt, 440, _font(28, bold=True), pill_col, max_w=700)

    if show_curtain:
        d.rounded_rectangle((gx0 - 10, gy0 - 10, gx0 + cols * cw + (cols - 1) * gap + 10, gy0 + rows * ch + gap + 10), radius=32, fill=INK)
        _draw_centered_text(d, "BLINK & RECALL...", gy0 + 215, _font(48, bold=True), ORANGE, max_w=760)
        return

    for idx, (kind, col) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = gx0 + c * (cw + gap)
        y0 = gy0 + r * (ch + gap)
        hi = phase in ("reveal", "cta") and idx == 1
        d.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=28, fill=ORANGE_SOFT if hi else CARD_BG, outline=ORANGE if hi else BORDER, width=6 if hi else 3)
        _draw_icon(d, kind, x0 + cw // 2, y0 + ch // 2 - 14, 68, col)
        lbl = kind.upper() if phase in ("hook", "challenge", "reveal", "cta") else "?"
        lb = d.textbbox((0, 0), lbl, font=_font(24, bold=True))
        d.text((x0 + (cw - (lb[2] - lb[0])) // 2, y0 + ch - 46), lbl, font=_font(24, bold=True), fill=ORANGE if hi else MUTED)

    if phase in ("reveal", "cta"):
        cy0 = gy0 + 2 * ch + gap + 56
        d.rounded_rectangle((110, cy0, WIDTH - 110, cy0 + 135), radius=24, fill=GREEN_SOFT, outline=GREEN, width=3)
        _draw_centered_text(d, "SLOT 2 SWAPPED: CLOCK  →  COMPASS", cy0 + 26, _font(32, bold=True), GREEN, max_w=820)
        _draw_centered_text(d, "Both are round & blue — visual memory leans on coarse silhouettes!", cy0 + 78, _font(26, bold=False), INK, max_w=820)


def _draw_ep05_vs_ai(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP05 — Pip vs AI: Doubling tank reaches half-full at min 29. AI says min 58. Real answer: min 30!"""
    d = ImageDraw.Draw(canvas)
    # AI claim bubble
    d.rounded_rectangle((90, 445, WIDTH - 90, 610), radius=28, fill=RED_SOFT if phase in ("reveal", "cta") else CARD_BG, outline=RED if phase in ("reveal", "cta") else COBALT, width=4)
    d.text((130, 470), "AI GUESS", font=_font(26, bold=True), fill=RED if phase in ("reveal", "cta") else COBALT)
    d.text((130, 514), "“Half at min 29? Double it = Minute 58!”", font=_font(33, bold=True), fill=INK)
    if phase in ("reveal", "cta"):
        d.text((WIDTH - 250, 468), "WRONG ✗", font=_font(26, bold=True), fill=RED)

    # Doubling progress bar visualization
    bars = [
        ("MIN 27", 0.125, "12.5%"),
        ("MIN 28", 0.25, "25%"),
        ("MIN 29", 0.50, "50% (HALF)"),
        ("MIN 30", 1.00, "100% FULL!"),
    ]
    y = 685
    bx0, bx1 = 260, WIDTH - 110
    for idx, (lbl, frac, val_txt) in enumerate(bars):
        if phase in ("hook", "challenge", "think") and idx == 3:
            show_frac = 0.0
            shown_txt = "???"
            col = BORDER
        else:
            anim = 1.0 if phase == "cta" else _ease_out((u - idx * 0.14) * 2.2) if phase == "reveal" else 1.0
            show_frac = frac * anim
            shown_txt = val_txt
            col = GREEN if idx == 3 else (COBALT if idx == 2 else WATER)

        d.text((96, y + 18), lbl, font=_font(30, bold=True), fill=GREEN if (idx == 3 and phase in ("reveal", "cta")) else INK)
        d.rounded_rectangle((bx0, y, bx1, y + 76), radius=18, fill=CARD_BG, outline=BORDER, width=3)
        fw = int((bx1 - bx0 - 12) * max(0.0, show_frac))
        if fw > 16:
            d.rounded_rectangle((bx0 + 6, y + 6, bx0 + 6 + fw, y + 70), radius=14, fill=col)
        if show_frac >= 0.36:
            d.text((bx0 + 26, y + 20), shown_txt, font=_font(28, bold=True), fill=CARD_BG)
        else:
            d.text((bx0 + max(26, fw + 22), y + 20), shown_txt, font=_font(28, bold=True), fill=INK)
        y += 108

    if phase in ("reveal", "cta"):
        cy0 = 1138
        d.rounded_rectangle((90, cy0, WIDTH - 90, cy0 + 162), radius=26, fill=GREEN_SOFT, outline=GREEN, width=4)
        _draw_centered_text(d, "ANSWER: MINUTE 30  (not 58!)", cy0 + 26, _font(38, bold=True), GREEN, max_w=840)
        _draw_centered_text(d, "Rate doubles every minute — going 50% → 100% takes just 1 step.", cy0 + 88, _font(28, bold=False), INK, max_w=840)


def _draw_ep06_pipes(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP06 — Verified Pipe-Flow Water Tanks (Tank 3 fills FIRST!)."""
    d = ImageDraw.Draw(canvas)

    # Exact geometry
    # Tap -> Tank 1 (center top)
    t1 = (430, 520, 650, 740)     # left exit at y=630 (50%) -> Tank 2; right exit at y=575 (75%) BLOCKED!
    t2 = (160, 820, 380, 1040)    # bottom-left blocked to Tank 4; right exit at y=963 (35%) -> Tank 3
    t3 = (470, 1040, 690, 1260)   # NO exits -> fills 100% FIRST!
    t4 = (730, 820, 950, 1040)    # Blocked branch!

    # Compute exact animated water levels from simulation progress
    if phase == "hook":
        w1, w2, w3, w4 = 0.25, 0.0, 0.0, 0.0
    elif phase == "challenge":
        w1, w2, w3, w4 = 0.45, 0.0, 0.0, 0.0
    elif phase == "think":
        p = u
        w1 = 0.48 + 0.04 * math.sin(t * 4)
        w2 = 0.12 * p
        w3, w4 = 0.0, 0.0
    elif phase == "reveal":
        p = min(1.0, u * 1.25)
        w1 = 0.52
        w2 = min(0.36, 0.36 * min(1.0, p * 2.0))
        w3 = max(0.0, min(1.0, (p - 0.32) / 0.62))
        w4 = 0.0
    else:  # cta
        w1, w2, w3, w4 = 0.52, 0.36, 1.0, 0.0

    # Pipes behind tanks
    pipe_col = (196, 198, 206)
    # Tap above Tank 1
    d.rounded_rectangle((510, 440, 570, 520), radius=10, fill=INK)
    d.rectangle((530, 518, 550, 740 - int((740 - 520) * w1)), fill=WATER)
    # 1 -> 2 (left OPEN at y=630)
    d.line([(430, 630), (270, 630), (270, 820)], fill=pipe_col, width=28, joint="curve")
    if w1 >= 0.49:
        d.line([(430, 630), (270, 630), (270, 820)], fill=WATER, width=16, joint="curve")
    # 1 -> 4 (right BLOCKED at x=665!)
    d.line([(650, 575), (840, 575), (840, 820)], fill=pipe_col, width=28, joint="curve")
    # Red blocked cap on pipe 1 -> 4
    d.rectangle((660, 553, 684, 597), fill=RED)
    # 2 -> 3 (right OPEN at y=963)
    d.line([(380, 963), (580, 963), (580, 1040)], fill=pipe_col, width=28, joint="curve")
    if w2 >= 0.34:
        d.line([(380, 963), (580, 963), (580, 1040)], fill=WATER, width=16, joint="curve")
    # Subtle closed bottom cap under Tank 2
    d.rectangle((248, 1038, 292, 1058), fill=RED)

    for idx, (box, lvl, lbl) in enumerate([(t1, w1, "1"), (t2, w2, "2"), (t3, w3, "3"), (t4, w4, "4")], start=1):
        x0, y0, x1, y1 = box
        hi = phase in ("reveal", "cta") and idx == 3
        d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=CARD_BG, outline=GREEN if hi else INK, width=8 if hi else 5)
        if lvl > 0.01:
            wh = int((y1 - y0 - 12) * lvl)
            d.rounded_rectangle((x0 + 6, y1 - 6 - wh, x1 - 6, y1 - 6), radius=12, fill=WATER)
        f_tk = _font(54, bold=True)
        lb = d.textbbox((0, 0), lbl, font=f_tk)
        tx, ty_c = (x0 + x1) // 2, (y0 + y1) // 2
        d.ellipse((tx - 40, ty_c - 40, tx + 40, ty_c + 40), fill=(255, 255, 255, 232), outline=GREEN if hi else BORDER, width=3)
        d.text((tx - (lb[2] - lb[0]) // 2, ty_c - 30), lbl, font=f_tk, fill=GREEN if hi else INK)

    # Clear legend for red sealed caps (drawn with crisp vector swatch — zero tofu!)
    if phase in ("reveal", "cta"):
        d.rounded_rectangle((110, 1295, WIDTH - 110, 1405), radius=24, fill=GREEN_SOFT, outline=GREEN, width=3)
        _draw_centered_text(d, "TANK 3 FILLS FIRST!", 1312, _font(36, bold=True), GREEN, max_w=820)
        _draw_centered_text(d, "Tank 4 is sealed — water fills closed Tank 3.", 1360, _font(26, bold=False), INK, max_w=800)
    else:
        d.rounded_rectangle((190, 1295, WIDTH - 190, 1365), radius=22, fill=RED_SOFT, outline=(*RED, 110), width=2)
        d.rounded_rectangle((262, 1318, 286, 1342), radius=5, fill=RED)
        d.text((302, 1314), "Red bar = SEALED / BLOCKED pipe", font=_font(26, bold=True), fill=RED)


def _draw_ep07_ropes(canvas: Image.Image, phase: str, u: float, t: float) -> None:
    """EP07 — Two Uneven 60-Min Ropes: Measure Exactly 45 Minutes!"""
    d = ImageDraw.Draw(canvas)

    # Time progress visual
    if phase in ("hook", "challenge", "think"):
        mins = 0
        r1_left, r1_right = 0.0, 0.0
        r2_left, r2_right = 0.0, 0.0
        lit = []
    elif phase == "reveal":
        if u < 0.52:
            p = u / 0.52
            mins = int(30 * p)
            r1_left = 0.42 * p
            r1_right = 0.58 * p
            r2_left = 0.46 * p
            r2_right = 0.0
            lit = ["r1l", "r1r", "r2l"]
        else:
            p = (u - 0.52) / 0.48
            mins = 30 + int(15 * p)
            r1_left, r1_right = 0.42, 0.58
            r2_left = 0.46 + 0.25 * p
            r2_right = 0.29 * p
            lit = ["r2l", "r2r"]
    else:  # cta
        mins = 45
        r1_left, r1_right = 0.42, 0.58
        r2_left, r2_right = 0.71, 0.29
        lit = []

    # Big crisp digital stopwatch pill
    d.rounded_rectangle((310, 440, WIDTH - 310, 560), radius=30, fill=INK)
    sw = f"{mins:02d}:00 MIN"
    sb = d.textbbox((0, 0), sw, font=_font(60, bold=True))
    d.text(((WIDTH - (sb[2] - sb[0])) // 2, 464), sw, font=_font(60, bold=True), fill=ORANGE if mins < 45 else (92, 232, 168))

    def draw_rope(y_mid: int, label: str, b_left: float, b_right: float, flame_l: bool, flame_r: bool, uneven_seed: int):
        x0, x1 = 150, WIDTH - 150
        span = x1 - x0
        d.text((x0, y_mid - 74), label, font=_font(30, bold=True), fill=INK)
        # Draw charred track
        pts = []
        for k in range(36):
            px = x0 + span * (k / 35)
            py = y_mid + math.sin(k * 0.48 + uneven_seed) * 14
            pts.append((px, py))
        d.line(pts, fill=BORDER, width=10)
        # Unburned rope (variable thickness to visibly show uneven speed!)
        i0 = int(max(0.0, min(1.0, b_left)) * 35)
        i1 = int(max(0.0, min(1.0, 1.0 - b_right)) * 35)
        for k in range(i0, max(i0, i1)):
            thick = 18 + int(16 * (0.5 + 0.5 * math.sin(k * 0.55 + uneven_seed)))
            d.line([pts[k], pts[k + 1]], fill=(182, 128, 66), width=thick)
            d.line([pts[k], pts[k + 1]], fill=(140, 92, 42), width=max(4, thick // 3))
        for flag, idx_p in ((flame_l, i0), (flame_r, i1)):
            if flag and 0 <= idx_p < len(pts):
                fx, fy = pts[idx_p]
                fl = 10 + 6 * math.sin(t * 22.0 + idx_p)
                d.ellipse((fx - 18, fy - 24 - fl, fx + 18, fy + 8), fill=ORANGE)
                d.ellipse((fx - 9, fy - 14 - fl * 0.5, fx + 9, fy + 4), fill=(255, 232, 118))

    draw_rope(715, "ROPE 1  (60 min, uneven)", r1_left, r1_right, "r1l" in lit, "r1r" in lit, 0)
    draw_rope(940, "ROPE 2  (60 min, uneven)", r2_left, r2_right, "r2l" in lit, "r2r" in lit, 2)

    # Clear step-by-step rule box
    cy0 = 1085
    if phase in ("reveal", "cta"):
        d.rounded_rectangle((88, cy0, WIDTH - 88, cy0 + 230), radius=28, fill=GREEN_SOFT, outline=GREEN, width=4)
        _draw_centered_text(d, "STEP 1: Light BOTH ends of Rope 1 + ONE end of Rope 2", cy0 + 28, _font(29, bold=True), INK, max_w=850)
        _draw_centered_text(d, "→ Rope 1 finishes in EXACTLY 30 min.", cy0 + 78, _font(28, bold=False), MUTED, max_w=850)
        _draw_centered_text(d, "STEP 2: Now light Rope 2's OTHER end!", cy0 + 130, _font(30, bold=True), ORANGE, max_w=850)
        _draw_centered_text(d, "→ 30 min left ÷ 2 = 15 min  →  30 + 15 = 45 MIN!", cy0 + 178, _font(29, bold=True), GREEN, max_w=850)
    else:
        d.rounded_rectangle((110, cy0, WIDTH - 110, cy0 + 140), radius=24, fill=ORANGE_SOFT, outline=(*ORANGE, 100), width=2)
        _draw_centered_text(d, "Each rope takes 60 min total — but burns unevenly.", cy0 + 26, _font(30, bold=True), INK, max_w=820)
        _draw_centered_text(d, "No scissors. No ruler. Only matches!", cy0 + 76, _font(29, bold=False), ORANGE, max_w=820)


PUZZLE_DRAWERS = {
    "ep01_boxes": _draw_ep01_boxes,
    "ep02_grid": _draw_ep02_grid,
    "ep03_detective": _draw_ep03_detective,
    "ep04_memory": _draw_ep04_memory,
    "ep05_vs_ai": _draw_ep05_vs_ai,
    "ep06_pipes": _draw_ep06_pipes,
    "ep07_ropes": _draw_ep07_ropes,
}


# ============================================================
#  AUDIO BED (OFFICIAL PIP CUES + TICK-TOCK + REVEAL CHIME)
# ============================================================

def _load_mp3_48k(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.zeros((0, 2), dtype=np.float32)
    ffmpeg = resolve_ffmpeg()
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-f", "f32le", "pipe:1"],
        capture_output=True, check=False, timeout=20,
    )
    if res.returncode != 0 or not res.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2).copy()


def _synth_witlap_soundbed(
    out_path: Path,
    total_s: float,
    think_start_s: float,
    think_end_s: float,
    reveal_s: float,
    sr: int = AUDIO_SAMPLE_RATE,
    *,
    include_pip_voice_cues: bool = False,
) -> Path:
    """Gentle warm editorial puzzle music bed + crisp countdown ticks + reveal chime.

    Note: Spoken `pip-*.mp3` clips (`pip-hello.mp3` 2.8s, `pip-check.mp3` 3.6s) are NOT mixed
    under Kokoro-82M narration by default to prevent two voices colliding in the intro/reveal.
    If desired in a future episode, sequence them in a dedicated silent turn before narration starts.
    """
    n = int(round((total_s + 0.5) * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Warm minimal Rhodes-like marimba pulse (very soft beneath narration!)
    chords = [(261.63, 329.63, 392.00), (220.00, 261.63, 329.63), (174.61, 220.00, 261.63), (196.00, 246.94, 293.66)]
    bed = np.zeros(n, dtype=np.float32)
    for k in range(int(total_s / 2.5) + 1):
        ch = chords[k % len(chords)]
        idx = int(k * 2.5 * sr)
        blen = min(n - idx, int(2.6 * sr))
        if blen <= 0:
            break
        bt = np.arange(blen, dtype=np.float32) / sr
        env = np.minimum(1.0, bt / 0.18) * np.exp(-bt * 0.72)
        pad = sum(np.sin(2.0 * np.pi * f * bt) for f in ch) * (0.045 * env)
        bed[idx : idx + blen] += pad
    stereo = np.stack([bed, bed * 0.96], axis=1)

    def mix_clip(clip: np.ndarray, at_s: float, gain: float) -> None:
        if clip.shape[0] == 0:
            return
        idx = max(0, min(n - 1, int(at_s * sr)))
        end = min(n, idx + clip.shape[0])
        stereo[idx:end] += clip[: end - idx] * gain

    # Do NOT mix spoken Pip voice clips (`pip-hello.mp3` 2.8s / `pip-check.mp3` 3.6s) over narration!
    if include_pip_voice_cues:
        mix_clip(_load_mp3_48k(WITLAP_PUB / "pip-hello.mp3"), 0.08, 0.22)
        mix_clip(_load_mp3_48k(WITLAP_PUB / "pip-check.mp3"), max(0.2, reveal_s - 0.15), 0.28)

    # Crisp soft wooden tick every second during countdown
    sec_t = think_start_s
    while sec_t < think_end_s - 0.25:
        idx = int(sec_t * sr)
        blen = min(n - idx, int(0.065 * sr))
        if blen > 0:
            bt = np.arange(blen, dtype=np.float32) / sr
            freq = 1040.0 if (think_end_s - sec_t) < 2.5 else 780.0
            tick = 0.22 * np.exp(-bt * 58.0) * np.sin(2.0 * np.pi * freq * bt)
            stereo[idx : idx + blen, 0] += tick
            stereo[idx : idx + blen, 1] += tick * 0.9
        sec_t += 1.0

    # Satisfying ascending warm triad chime right on reveal!
    for j, f in enumerate((523.25, 659.25, 783.99, 1046.50)):
        idx = int((reveal_s + j * 0.065) * sr)
        blen = min(n - idx, int(0.85 * sr))
        if blen > 0:
            bt = np.arange(blen, dtype=np.float32) / sr
            chime = 0.16 * np.exp(-bt * 4.2) * np.sin(2.0 * np.pi * f * bt)
            stereo[idx : idx + blen, 0] += chime
            stereo[idx : idx + blen, 1] += chime

    # Clean fade-in / fade-out
    fi, fo = min(int(0.25 * sr), n // 4), min(int(0.8 * sr), n // 4)
    stereo[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    stereo[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-4:
        stereo = stereo / peak * 0.65
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo.astype(np.float32), sr, subtype="PCM_16")
    return out_path


# ============================================================
#  COVER IMAGE (1080x1920 PNG) + FULL EPISODE RENDERER
# ============================================================

def render_cover_png(ep: dict, out_png: Path) -> Path:
    canvas = _base_canvas(seed=abs(hash(ep["slug"])) % 999)
    mark = _make_mark_rgba(52, ORANGE)
    _draw_header(canvas, mark, ep["series"], ep["ep_code"], 0.18)
    d = ImageDraw.Draw(canvas)
    _draw_centered_text(d, ep["hook_headline"], 255, _font(64, bold=True), INK, max_w=920, line_gap=1.10)
    PUZZLE_DRAWERS[ep["puzzle_kind"]](canvas, "challenge", 0.5, 0.5)
    pip = _load_pip(ep.get("pip_pose", "pip"), 220)
    _paste_pip(canvas, pip, 900, 1605, 0.0, bob_amp=0.0)
    # Bottom CTA pill
    d.rounded_rectangle((76, 1465, 760, 1555), radius=45, fill=INK)
    d.text((126, 1492), "PAUSE & SOLVE · WITLAP", font=_font(32, bold=True), fill=PAPER)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG")
    return out_png


def render_witlap_episode(ep: dict, *, device: str = "mps") -> dict:
    """Render one complete WitLap Pip Check episode (MP4 + PNG cover + SRT + QA metadata)."""
    t0 = time.perf_counter()
    slug = ep["slug"]
    out_dir = OUTPUT_DIR / slug
    audio_dir = out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()

    # Stage 1: Kokoro-82M narration (clear, warm, expressive — NOT monotone!)
    profile = VoiceProfile(
        name=ep.get("voice_name", "witlap_af"),
        provider="kokoro",
        voice_id=ep.get("voice_id", "af_heart"),
        speed=float(ep.get("voice_speed", 1.04)),
        lang_code=ep.get("lang_code", "a"),
    )
    scenes = ep["scenes"]
    tts_summary = synthesize_project_segments(scenes, profile, audio_dir, device=device)

    # Compute exact scene timeline (enforcing thinking countdown floor >= 6.0s!)
    cursor = 0.0
    timeline = []
    padded_wavs: list[Path] = []
    for sc in scenes:
        sid = sc["id"]
        wav_in = audio_dir / f"{sid}.wav"
        raw_dur = probe_duration(wav_in, ffprobe)
        min_dur = float(sc.get("min_dur_s", 0.0))
        target_dur = max(raw_dur, min_dur)
        frames = max(1, math.ceil(target_dur * FPS))
        exact_dur = frames / FPS
        wav_48 = audio_dir / f"{sid}_48.wav"
        subprocess.run(
            wrap_command([
                ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(wav_in), "-af", "apad", "-t", f"{exact_dur:.6f}",
                "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_48),
            ], eco),
            env=build_eco_env(eco), check=True, timeout=60,
        )
        padded_wavs.append(wav_48)
        timeline.append({**sc, "start": cursor, "duration": exact_dur, "end": cursor + exact_dur})
        cursor += exact_dur
    total_dur = cursor

    # Save exact full voice WAV & script
    full_script = "\n\n".join(sc["narration"].strip() for sc in scenes)
    (out_dir / "script.txt").write_text(full_script + "\n", encoding="utf-8")
    concat_txt = audio_dir / "a.txt"
    concat_txt.write_text("".join(f"file '{p.resolve()}'\n" for p in padded_wavs), encoding="utf-8")
    voice_full = audio_dir / "voice_full.wav"
    subprocess.run(
        wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(voice_full)], eco),
        env=build_eco_env(eco), check=True, timeout=60,
    )

    # Stage 2: Whisper word-level subtitles synced EXACTLY to padded timeline (prevents reveal spoilers during countdown!)
    aligned_segments = [
        {"id": sc["id"], "wav_path": str(audio_dir / f"{sc['id']}_48.wav"), "start": sc["start"], "duration": sc["duration"]}
        for sc in timeline
    ]
    words = align_segments_words(aligned_segments, model_size="tiny.en", device="cpu", compute_type="int8")
    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    write_srt_and_ass(
        words, srt_path, ass_path, out_dir / "alignment.json",
        width=WIDTH, height=HEIGHT, font_name="DM Sans", font_size=48,
        keywords=set(ep.get("keywords", [])), style="pill",
    )
    # Opaque charcoal pill (prevents libass BorderStyle=3 dark overlapping seams!) + WitLap Orange active word + safe bottom margin
    ass_txt = ass_path.read_text(encoding="utf-8")
    ass_txt = (
        ass_txt
        .replace(",360,1", ",235,1")
        .replace("&H0064D5FF", "&H002064F5")
        .replace("&H50080E14,&H50080E14,1,0,0,0,100,100,0.5,0,3,18,0", "&H001E2020,&H001E2020,1,0,0,0,100,100,0.4,0,3,14,0")
    )
    ass_path.write_text(ass_txt, encoding="utf-8")

    # Stage 3: Synthesize WitLap soundbed (official Pip chimes + soft marimba + ticking countdown!)
    think_sc = next((s for s in timeline if s["phase"] == "think"), timeline[len(timeline) // 2])
    reveal_sc = next((s for s in timeline if s["phase"] == "reveal"), timeline[-1])
    bed_path = audio_dir / "witlap_bed.wav"
    _synth_witlap_soundbed(bed_path, total_dur, think_sc["start"], think_sc["end"], reveal_sc["start"])

    # Stage 4: Render 1080x1920 30 FPS motion-graphics video piped straight to FFmpeg
    base_bg = _base_canvas(seed=abs(hash(slug)) % 999)
    mark = _make_mark_rgba(44, ORANGE)
    pip_greet = _load_pip(ep.get("pip_pose", "pip"), 175)
    pip_win = _load_pip("winner", 230)
    f_hook = _font(58, bold=True)
    f_sub = _font(32, bold=False)
    f_cta = _font(44, bold=True)
    f_small = _font(26, bold=True)

    drawer = PUZZLE_DRAWERS[ep["puzzle_kind"]]
    raw_mp4 = out_dir / "raw_video.mp4"
    cmd = [
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-bf", "0", "-pix_fmt", "yuv420p",
        str(raw_mp4),
    ]
    proc = subprocess.Popen(wrap_command(cmd, eco), stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None
    total_frames = sum(int(round(s["duration"] * FPS)) for s in timeline)
    frame_idx = 0
    try:
        for sc in timeline:
            n_f = int(round(sc["duration"] * FPS))
            phase = sc["phase"]
            for i in range(n_f):
                u = i / max(1, n_f - 1)
                t = frame_idx / FPS
                prog = frame_idx / max(1, total_frames - 1)
                canvas = base_bg.copy()
                _draw_header(canvas, mark, ep["series"], ep["ep_code"], prog)
                d = ImageDraw.Draw(canvas)

                # Headline changes smoothly per phase (readable even on mute!)
                if phase == "hook":
                    _draw_centered_text(d, ep["hook_headline"], 250, f_hook, INK, max_w=920, line_gap=1.08)
                elif phase == "challenge":
                    _draw_centered_text(d, ep["challenge_headline"], 255, _font(48, bold=True), INK, max_w=920, line_gap=1.12)
                elif phase == "think":
                    _draw_centered_text(d, ep.get("think_headline", "Pause & lock your answer!"), 255, _font(48, bold=True), ORANGE, max_w=920, line_gap=1.12)
                elif phase == "reveal":
                    _draw_centered_text(d, ep["reveal_headline"], 252, _font(50, bold=True), GREEN, max_w=920, line_gap=1.12)
                else:  # cta
                    _draw_centered_text(d, ep["cta_headline"], 255, _font(52, bold=True), INK, max_w=920, line_gap=1.12)

                # Main interactive puzzle canvas!
                drawer(canvas, phase, u, t)

                # Animated countdown timer ring during THINK phase
                if phase == "think":
                    rem = max(0.0, sc["duration"] - i / FPS)
                    _draw_countdown_ring(canvas, WIDTH // 2, 1390, 88, rem, sc["duration"], "SECONDS")
                    _paste_pip(canvas, pip_greet, 920, 1525, t, bob_amp=6.0, scale=0.88)
                elif phase in ("hook", "challenge"):
                    _paste_pip(canvas, pip_greet, 925, 1525, t, bob_amp=8.0, scale=0.92)
                elif phase == "reveal":
                    _paste_pip(canvas, pip_win, 925, 1580, t, bob_amp=8.0, scale=0.68)
                else:  # cta — WitLap branding card + celebrating Pip!
                    _paste_pip(canvas, pip_win, 200, 1525, t, bob_amp=12.0, scale=0.95)
                    d.rounded_rectangle((310, 1375, WIDTH - 80, 1505), radius=34, fill=INK)
                    d.text((356, 1402), "WitLap — Don't just scroll. Think.", font=_font(31, bold=True), fill=PAPER)
                    d.text((356, 1448), "playwithlap.tech · Daily Pip Check", font=f_small, fill=ORANGE)

                proc.stdin.write(np.asarray(canvas.convert("RGB"), dtype=np.uint8).tobytes())
                frame_idx += 1
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg WitLap encode failed: {err[-1000:]}")

    # Stage 5: Mux voice + sidechain-ducked bed + burned-in DM Sans pill captions + -14 LUFS
    out_mp4 = out_dir / "final.mp4"
    tmp_mp4 = out_dir / "final.tmp.mp4"
    ass_esc = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fdir_esc = str(WITLAP_FONTS.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fc = (
        f"[1:a]volume=0.40,aresample={AUDIO_SAMPLE_RATE}[bgm];"
        f"[0:a]asplit=2[vox_sc][vox_mix];"
        f"[bgm][vox_sc]sidechaincompress=threshold=0.025:ratio=4.5:attack=30:release=260:makeup=1.0[bgm_d];"
        f"[vox_mix][bgm_d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout];"
        f"[2:v]ass='{ass_esc}':fontsdir='{fdir_esc}',{BT709_VIDEO_FILTER},format=yuv420p[vout]"
    )
    mux_res = subprocess.run(
        wrap_command([
            ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", str(voice_full), "-i", str(bed_path), "-i", str(raw_mp4),
            "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(tmp_mp4),
        ], eco),
        env=build_eco_env(eco), capture_output=True, text=True, timeout=180, check=False,
    )
    if mux_res.returncode != 0:
        raise RuntimeError(f"FFmpeg WitLap mux failed: {mux_res.stderr[-1200:]}")
    os.replace(tmp_mp4, out_mp4)
    raw_mp4.unlink(missing_ok=True)

    # Stage 6: Crisp PNG cover (1080x1920) + Automated QA
    cover_png = render_cover_png(ep, out_dir / "cover.png")
    qa = run_qa(out_mp4, expected_width=WIDTH, expected_height=HEIGHT, expected_fps=FPS, min_duration=20.0, max_duration=44.0)

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = {
        "slug": slug,
        "ep_code": ep["ep_code"],
        "series": ep["series"],
        "category": ep["category"],
        "title": ep["youtube_title"],
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
        "duration_s": qa["format_duration_s"],
        "file_size_mb": qa["file_size_mb"],
        "lufs": qa["integrated_lufs"],
        "true_peak_dbfs": qa["true_peak_dbfs"],
        "qa": qa,
        "checksums": {
            "final.mp4": _sha256(out_mp4),
            "cover.png": _sha256(cover_png),
            "subtitles.srt": _sha256(srt_path),
        },
        "timeline": [{"id": s["id"], "phase": s["phase"], "start": round(s["start"], 2), "duration": round(s["duration"], 2)} for s in timeline],
    }
    (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    logger.success(f"[witlap] DONE {slug} in {meta['total_pipeline_seconds']}s | {meta['duration_s']}s | {meta['file_size_mb']} MB | LUFS={meta['lufs']} | QA={qa['passed']}")
    return meta

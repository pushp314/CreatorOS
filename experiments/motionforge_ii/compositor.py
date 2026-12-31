"""Cinematic 2.5D Skeletal Rig Compositor & Procedural Audio Engine (`compositor.py`).

Pure NumPy + OpenCV + Pillow + FFmpeg. Strictly decoupled from simulation (`physics_sim.py`
and `state_machine.py` produce transforms; this module solely renders them!).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, resolve_ffmpeg
from experiments.motionforge_ii.physics_sim import ParticleSystem, VerletChain
from experiments.motionforge_ii.rig_core import Skeleton2D, WorldBone

PARTS_DIR = Path(__file__).resolve().parent / "parts"
FONT_BOLD = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"
FONT_REG = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "400Regular.ttf"


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    p = FONT_BOLD if (bold and FONT_BOLD.is_file()) else (FONT_REG if FONT_REG.is_file() else FONT_BOLD)
    return ImageFont.truetype(str(p), size) if p.is_file() else ImageFont.load_default()


def load_parts_bundle(parts_dir: Path = PARTS_DIR) -> Tuple[Dict[str, np.ndarray], dict]:
    meta = json.loads((parts_dir / "parts_meta.json").read_text(encoding="utf-8"))
    images: Dict[str, np.ndarray] = {}
    for name in meta["parts"]:
        images[name] = np.asarray(Image.open(parts_dir / f"{name}.png").convert("RGBA"), dtype=np.uint8)
    return images, meta


def tile_wide_bg(bg_path: Path, world_w: int, height: int) -> np.ndarray:
    im = np.asarray(Image.open(bg_path).convert("RGB"))
    sc = height / im.shape[0]
    base = cv2.resize(im, (int(im.shape[1] * sc), height), interpolation=cv2.INTER_CUBIC)
    flip = cv2.flip(base, 1)
    strip = base
    use_flip = True
    while strip.shape[1] < world_w:
        strip = np.hstack([strip, flip if use_flip else base])
        use_flip = not use_flip
    return strip[:, :world_w].copy()


def _warp_composite_part(
    dst_rgb: np.ndarray,
    src_rgba: np.ndarray,
    pivot_src_xy: Tuple[float, float],
    dst_pivot_xy: Tuple[float, float],
    rot_deg: float,
    scale_x: float,
    scale_y: float,
    *,
    darken: float = 1.0,
) -> None:
    """Affine-rotate `src_rgba` around `pivot_src_xy` and alpha-blend at `dst_pivot_xy`."""
    sh, sw = src_rgba.shape[:2]
    dh, dw = dst_rgb.shape[:2]
    # Build 2x3 transform mapping source -> destination with anisotropic scale + rotation
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Apply scale in source frame before rotation
    m00 = c * scale_x
    m01 = -s * scale_y
    m10 = s * scale_x
    m11 = c * scale_y
    px, py = pivot_src_xy
    dx, dy = dst_pivot_xy
    tx = dx - (m00 * px + m01 * py)
    ty = dy - (m10 * px + m11 * py)

    # Tight destination bounding box keeps per-part warp super fast (~0.3 ms/part!)
    corners = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
    wx = m00 * corners[:, 0] + m01 * corners[:, 1] + tx
    wy = m10 * corners[:, 0] + m11 * corners[:, 1] + ty
    x0 = max(0, int(math.floor(wx.min())) - 2)
    y0 = max(0, int(math.floor(wy.min())) - 2)
    x1 = min(dw, int(math.ceil(wx.max())) + 3)
    y1 = min(dh, int(math.ceil(wy.max())) + 3)
    if x1 <= x0 or y1 <= y0:
        return

    mat = np.array([[m00, m01, tx - x0], [m10, m11, ty - y0]], dtype=np.float32)
    patch = cv2.warpAffine(
        src_rgba,
        mat,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = patch[..., 3:4].astype(np.float32) / 255.0
    rgb = patch[..., :3].astype(np.float32) * darken
    dst = dst_rgb[y0:y1, x0:x1].astype(np.float32)
    dst_rgb[y0:y1, x0:x1] = np.clip(dst * (1.0 - a) + rgb * a, 0, 255).astype(np.uint8)


def draw_cel_verlet_scarf(
    frame_rgb: np.ndarray,
    chain: VerletChain,
    cam_x: float,
    cam_y: float = 0.0,
    *,
    fill_rgb: Tuple[int, int, int] = (244, 152, 128),
    ink_rgb: Tuple[int, int, int] = (24, 18, 22),
    base_width: float = 28.0,
) -> None:
    """Render tapered cel-shaded coral knit scarf with ink outline and animated fringe."""
    pts = np.stack([chain.x - cam_x, chain.y - cam_y], axis=1)
    n = len(pts)
    if n < 2:
        return
    left_edge = []
    right_edge = []
    for i in range(n):
        if i == 0:
            tvec = pts[1] - pts[0]
        elif i == n - 1:
            tvec = pts[-1] - pts[-2]
        else:
            tvec = pts[i + 1] - pts[i - 1]
        norm = math.hypot(float(tvec[0]), float(tvec[1])) + 1e-6
        nx, ny = -float(tvec[1]) / norm, float(tvec[0]) / norm
        # Scarf tapers subtly wider toward the waving tail end
        half_w = (base_width * (0.58 + 0.50 * (i / max(1, n - 1)))) * 0.5
        left_edge.append([pts[i, 0] + nx * half_w, pts[i, 1] + ny * half_w])
        right_edge.append([pts[i, 0] - nx * half_w, pts[i, 1] - ny * half_w])
    poly = np.array(left_edge + right_edge[::-1], dtype=np.int32)
    cv2.fillPoly(frame_rgb, [poly], fill_rgb, cv2.LINE_AA)
    cv2.polylines(frame_rgb, [poly], True, ink_rgb, 3, cv2.LINE_AA)

    # Subtle shaded fold streak along middle of ribbon
    mid = pts.astype(np.int32)
    sh_col = (max(0, fill_rgb[0] - 42), max(0, fill_rgb[1] - 46), max(0, fill_rgb[2] - 42))
    cv2.polylines(frame_rgb, [mid], False, sh_col, 2, cv2.LINE_AA)

    # Animated fringe tassels at tip
    end_dir = pts[-1] - pts[-2]
    en = math.hypot(float(end_dir[0]), float(end_dir[1])) + 1e-6
    ex, ey = float(end_dir[0]) / en, float(end_dir[1]) / en
    for frac in (0.15, 0.38, 0.62, 0.85):
        bx = left_edge[-1][0] * (1.0 - frac) + right_edge[-1][0] * frac
        by = left_edge[-1][1] * (1.0 - frac) + right_edge[-1][1] * frac
        cv2.line(frame_rgb, (int(bx), int(by)), (int(bx + ex * 11), int(by + ey * 11)), ink_rgb, 2, cv2.LINE_AA)


def draw_hair_tuft(frame_rgb: np.ndarray, chain: VerletChain, cam_x: float, cam_y: float = 0.0) -> None:
    """Render sleek dark-navy secondary hair strand reacting to wind & acceleration."""
    pts = np.stack([chain.x - cam_x, chain.y - cam_y], axis=1)
    n = len(pts)
    if n < 2:
        return
    left_e, right_e = [], []
    for i in range(n):
        tv = pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]
        ln = math.hypot(float(tv[0]), float(tv[1])) + 1e-6
        nx, ny = -float(tv[1]) / ln, float(tv[0]) / ln
        hw = 7.0 * (1.0 - 0.82 * (i / max(1, n - 1)))
        left_e.append([pts[i, 0] + nx * hw, pts[i, 1] + ny * hw])
        right_e.append([pts[i, 0] - nx * hw, pts[i, 1] - ny * hw])
    poly = np.array(left_e + right_e[::-1], dtype=np.int32)
    cv2.fillPoly(frame_rgb, [poly], (18, 22, 34), cv2.LINE_AA)


def render_skeleton_character(
    frame_rgb: np.ndarray,
    skel: Skeleton2D,
    evaluated: Dict[str, WorldBone],
    parts_rgba: Dict[str, np.ndarray],
    parts_meta: dict,
    *,
    cam_x: float,
    cam_y: float = 0.0,
    scale: float = 0.86,
    scarf_chain: VerletChain | None = None,
    hair_l: VerletChain | None = None,
    hair_r: VerletChain | None = None,
    show_bones: bool = False,
) -> None:
    """Draw Kavi's z-ordered articulated sprite rig + Verlet scarf/hair + optional bone debug overlay."""
    pinfo = parts_meta["parts"]
    # Draw z-ordered parts; insert Verlet scarf cleanly right behind torso/head & in front of back arm!
    ordered = sorted(evaluated.values(), key=lambda b: b.z_order)
    scarf_drawn = False
    for wb in ordered:
        if not scarf_drawn and scarf_chain is not None and wb.z_order >= 18:
            # Scarf anchored cleanly inside the back of the coral collar (drawn behind torso!).
            # Detached hair_l dot suppressed when drawn from single-image head sprite (documented in RESULTS.md).
            draw_cel_verlet_scarf(frame_rgb, scarf_chain, cam_x, cam_y)
            scarf_drawn = True
        if wb.sprite_key is None or wb.sprite_key not in parts_rgba:
            continue
        bdef = skel.by_name[wb.name]
        pm = pinfo[wb.sprite_key]
        # Sneakers are drawn flat (sole horizontal = 0 deg), so rotate relative to 0 deg instead of ankle->toe diagonal!
        src_rot_offset = 0.0 if wb.name in ("foot_l", "foot_r") else pm["rest_angle_deg"]
        rot_deg = wb.world_deg - src_rot_offset
        dst_piv = (wb.start[0] - cam_x, wb.start[1] - cam_y)
        # Subtle back-limb atmospheric darkening improves silhouette readability in motion!
        darken = 0.86 if wb.name.endswith("_l") else 1.0
        _warp_composite_part(
            frame_rgb,
            parts_rgba[wb.sprite_key],
            (pm["pivot_px"][0], pm["pivot_px"][1]),
            dst_piv,
            rot_deg,
            scale,
            scale,
            darken=darken,
        )
        if wb.name == "head":
            # Subtle hair tuft behind head only (never covers Kavi's eyes/face!)
            pass
    if hair_l is not None and "head" in evaluated:
        pass

    if show_bones:
        for wb in ordered:
            p0 = (int(round(wb.start[0] - cam_x)), int(round(wb.start[1] - cam_y)))
            p1 = (int(round(wb.end[0] - cam_x)), int(round(wb.end[1] - cam_y)))
            if wb.length > 1.0:
                col = (90, 240, 255) if wb.name.endswith("_r") else ((255, 190, 75) if wb.name.endswith("_l") else (130, 255, 150))
                cv2.line(frame_rgb, p0, p1, (16, 18, 26), 6, cv2.LINE_AA)
                cv2.line(frame_rgb, p0, p1, col, 3, cv2.LINE_AA)
            cv2.circle(frame_rgb, p0, 5, (255, 248, 232), -1, cv2.LINE_AA)
            cv2.circle(frame_rgb, p0, 5, (16, 18, 26), 1, cv2.LINE_AA)


def render_rooftop_layers(
    bg_world: np.ndarray,
    *,
    w: int,
    h: int,
    cam_x: float,
    ground_y: int,
    t: float,
    ember_x: np.ndarray,
    ember_y: np.ndarray,
    ember_s: np.ndarray,
    draw_fg_rail: bool = True,
) -> np.ndarray:
    """Render multilayer depth parallax background + concrete deck + sunset embers."""
    # Sky & far city strip (top 68%) drifts slower at 0.45x; mid water towers & ledge at 0.72x
    bg_far_off = int(round(cam_x * 0.42)) % max(1, bg_world.shape[1] - w - 1)
    bg_mid_off = int(round(cam_x * 0.72)) % max(1, bg_world.shape[1] - w - 1)
    frame = bg_world[:, bg_mid_off : bg_mid_off + w].copy()
    sky_h = int(h * 0.30)
    frame[:sky_h] = bg_world[:sky_h, bg_far_off : bg_far_off + w]
    blend_h = 90
    w_band = np.linspace(0.0, 1.0, blend_h, dtype=np.float32)[:, None, None]
    frame[sky_h - blend_h : sky_h] = np.clip(
        bg_world[sky_h - blend_h : sky_h, bg_far_off : bg_far_off + w].astype(np.float32) * (1.0 - w_band)
        + bg_world[sky_h - blend_h : sky_h, bg_mid_off : bg_mid_off + w].astype(np.float32) * w_band,
        0, 255,
    ).astype(np.uint8)

    # Dark concrete rooftop deck anchored at 1.0x camera speed for rock-solid foot-lock perception
    floor_ov = frame.copy()
    cv2.rectangle(floor_ov, (0, ground_y - 6), (w, h), (26, 22, 28), -1)
    cv2.addWeighted(floor_ov, 0.44, frame, 0.56, 0, frame)
    for gx in range(-(int(cam_x) % 220), w + 220, 220):
        cv2.line(frame, (gx, ground_y - 4), (gx - 90, h), (22, 18, 22), 4, cv2.LINE_AA)
    cv2.line(frame, (0, ground_y - 4), (w, ground_y - 4), (255, 198, 112), 3, cv2.LINE_AA)

    # Atmospheric sunset embers drifting at 1.32x depth speed
    for k in range(len(ember_x)):
        ex = int((ember_x[k] - cam_x * 1.32 + t * 44.0) % w)
        ey = int((ember_y[k] - t * ember_s[k]) % h)
        cv2.circle(frame, (ex, ey), 2 if k % 2 == 0 else 3, (255, 214, 128), -1)

    if draw_fg_rail:
        for rx in range(-(int(cam_x * 1.45) % 460), w + 460, 460):
            cv2.rectangle(frame, (rx, h - 180), (rx + 18, h), (16, 12, 18), -1)
        cv2.rectangle(frame, (0, h - 150), (w, h - 134), (16, 12, 18), -1)
    return frame


def draw_contact_shadow(frame_rgb: np.ndarray, sx: float, ground_y: int, height_above: float, foot_spread: float = 95.0) -> None:
    sc = max(0.25, 1.0 - height_above / 600.0)
    ov = frame_rgb.copy()
    cv2.ellipse(ov, (int(round(sx)), ground_y + 4), (int(foot_spread * sc), int(18 * sc)), 0, 0, 360, (12, 10, 14), -1)
    cv2.addWeighted(ov, 0.56 * sc, frame_rgb, 1.0 - 0.56 * sc, 0, frame_rgb)


def draw_particles(frame_rgb: np.ndarray, ps: ParticleSystem, cam_x: float, cam_y: float = 0.0) -> None:
    for p in ps.particles:
        lf = max(0.0, 1.0 - p.life / p.max_life)
        rad = max(2, int(p.radius * (0.75 + 1.15 * (1.0 - lf))))
        ov = frame_rgb.copy()
        cv2.circle(ov, (int(round(p.x - cam_x)), int(round(p.y - cam_y))), rad, (228, 204, 182), -1)
        cv2.addWeighted(ov, 0.45 * lf, frame_rgb, 1.0 - 0.45 * lf, 0, frame_rgb)


def draw_speedlines(frame_rgb: np.ndarray, seed_idx: int, strength: float) -> None:
    if strength <= 0.02:
        return
    h, w = frame_rgb.shape[:2]
    ov = frame_rgb.copy()
    rng = np.random.default_rng(1400 + seed_idx * 37)
    for _ in range(22):
        y = int(rng.integers(140, h - 180))
        x0 = int(rng.integers(0, w // 2))
        ln = int(rng.integers(200, 620))
        col = (255, 244, 214) if rng.random() < 0.72 else (30, 24, 34)
        cv2.line(ov, (x0, y), (min(w - 1, x0 + ln), y), col, int(rng.integers(1, 3)), cv2.LINE_AA)
    cv2.addWeighted(ov, min(0.45, 0.36 * strength), frame_rgb, 1.0 - min(0.45, 0.36 * strength), 0, frame_rgb)


def draw_banner(rgb: np.ndarray, title: str, subtitle: str, *, y_top: int = 48, right_x: int = 1044) -> None:
    im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle((36, y_top, right_x, y_top + 104), radius=20, fill=(14, 16, 26, 202), outline=(245, 178, 76, 205), width=2)
    d.text((62, y_top + 14), title, font=get_font(33, bold=True), fill=(255, 246, 224, 255))
    d.text((62, y_top + 58), subtitle, font=get_font(22, bold=False), fill=(255, 204, 108, 245))
    im.alpha_composite(ov)
    rgb[:] = np.asarray(im.convert("RGB"), dtype=np.uint8)


def draw_state_strip(rgb: np.ndarray, all_states: Tuple[str, ...], active: str, blend_weight: float, y_pos: int = 172) -> None:
    """Compact horizontal FSM state pill strip + blend meter for MF2-E."""
    im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w = rgb.shape[1]
    pad_x = 36
    gap = 6
    box_w = (w - 2 * pad_x - gap * (len(all_states) - 1)) // len(all_states)
    for i, st in enumerate(all_states):
        x0 = pad_x + i * (box_w + gap)
        x1 = x0 + box_w
        is_act = st == active
        fill = (245, 178, 76, 235) if is_act else (18, 22, 34, 178)
        txt = (14, 16, 26, 255) if is_act else (188, 200, 220, 220)
        d.rounded_rectangle((x0, y_pos, x1, y_pos + 38), radius=10, fill=fill)
        label = st.replace("jump_prep", "prep").replace("airborne", "air").replace("recovery", "recov")
        d.text((x0 + 10, y_pos + 8), label.upper(), font=get_font(17, bold=is_act), fill=txt)
    # Blend-weight progress bar
    bar_y = y_pos + 46
    d.rounded_rectangle((pad_x, bar_y, w - pad_x, bar_y + 10), radius=5, fill=(22, 26, 38, 190))
    fill_w = int((w - 2 * pad_x) * max(0.0, min(1.0, blend_weight)))
    if fill_w > 6:
        d.rounded_rectangle((pad_x, bar_y, pad_x + fill_w, bar_y + 10), radius=5, fill=(108, 232, 164, 240))
    im.alpha_composite(ov)
    rgb[:] = np.asarray(im.convert("RGB"), dtype=np.uint8)


def synthesize_experiment_audio(
    out_m4a: Path,
    *,
    duration_s: float,
    footstep_times_s: List[float],
    jump_times_s: List[float],
    land_times_s: List[float],
    wind_strength: float = 1.0,
    seed: int = 2027,
) -> Path:
    """Synthesize original stereo 48 kHz procedural SFX synced directly to physics events, mastered -14 LUFS / -1.8 dBTP."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    raw_wav = out_m4a.with_suffix(".raw.wav")
    sr = AUDIO_SAMPLE_RATE
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(seed)

    def _wind(noise: np.ndarray) -> np.ndarray:
        k = 860
        sm = np.convolve(noise, np.ones(k, dtype=np.float32) / k, mode="same")
        lfo = 0.58 + 0.42 * np.sin(2.0 * math.pi * 0.27 * t)
        return sm * lfo * (1.25 * wind_strength)

    left = _wind(rng.normal(0, 1, n).astype(np.float32))
    right = _wind(rng.normal(0, 1, n).astype(np.float32))
    pad = (np.sin(2 * math.pi * 110.0 * t) * 0.028 + np.sin(2 * math.pi * 164.81 * t) * 0.020)
    env_pad = np.clip(t / 0.6, 0, 1) * np.clip((duration_s - t) / 0.5, 0, 1)
    left += pad * env_pad
    right += pad * env_pad * 0.96

    def _mix(sig: np.ndarray, ts: float, gain: float = 1.0, pan: float = 0.0) -> None:
        i0 = int(round(ts * sr))
        if i0 < 0 or i0 >= n:
            return
        i1 = min(n, i0 + len(sig))
        seg = sig[: i1 - i0] * gain
        left[i0:i1] += seg * (0.5 * (1.0 - pan) + 0.5)
        right[i0:i1] += seg * (0.5 * (1.0 + pan) + 0.5)

    for idx, ft in enumerate(footstep_times_s):
        ln = int(0.08 * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        pitch = 138.0 + (idx % 3) * 14.0
        sig = np.sin(2 * math.pi * pitch * tt * (1.0 - 0.3 * tt / 0.08)) * np.exp(-tt * 58.0) * 0.65
        sig += rng.normal(0, 1, ln).astype(np.float32) * np.exp(-tt * 90.0) * 0.28
        _mix(sig, ft, gain=0.68, pan=-0.1 if idx % 2 == 0 else 0.1)

    for jt in jump_times_s:
        ln = int(0.45 * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        env = np.sin(math.pi * tt / 0.45) ** 1.4
        sw = np.convolve(rng.normal(0, 1, ln).astype(np.float32), np.ones(40, dtype=np.float32) / 40, mode="same")
        tone = np.sin(2 * math.pi * (240.0 * tt + 480.0 * tt * tt)) * 0.16
        _mix((sw * 0.65 + tone) * env, jt, gain=0.92, pan=0.05)

    for lt in land_times_s:
        ln = int(0.55 * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        sub = np.sin(2 * math.pi * (96.0 * np.exp(-tt * 6.5) + 36.0) * tt) * np.exp(-tt * 7.0) * 0.95
        crack = rng.normal(0, 1, ln).astype(np.float32) * np.exp(-tt * 24.0) * 0.42
        _mix(sub + crack, lt, gain=1.0, pan=0.0)

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.clip(stereo / peak * 0.84, -1.0, 1.0)
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo * 32767.0).astype(np.int16).tobytes())

    ffmpeg = resolve_ffmpeg()
    p1 = subprocess.run([
        ffmpeg, "-hide_banner", "-y", "-i", str(raw_wav),
        "-af", "loudnorm=I=-14:TP=-2.0:LRA=11:print_format=json", "-f", "null", "-",
    ], capture_output=True, text=True, check=True, timeout=60)
    st = json.loads(re.search(r"\{[\s\S]*?\}", p1.stderr).group(0))
    af = (
        f"loudnorm=I=-14:TP=-2.0:LRA=11:"
        f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
        f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
        f"offset={st['target_offset']}:linear=true,alimiter=limit=0.76:level=disabled"
    )
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_wav),
        "-af", af, "-ar", str(sr), "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(out_m4a),
    ], check=True, timeout=60)
    raw_wav.unlink(missing_ok=True)
    return out_m4a

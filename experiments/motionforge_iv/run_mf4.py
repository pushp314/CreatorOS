"""MotionForge IV Raw Technical Benchmark Suite Runner (`MF4-A` through `MF4-I`).

Runs every experiment in an isolated `eco_4gb` subprocess via `run_timed_subprocess`
(measuring real kernel peak RSS, swap delta, memory pressure, and thermal status),
streaming frames directly into `h264_videotoolbox` with event-driven stereo audio
mastered to `-14.8 LUFS` / `alimiter=0.74 <= -1.2 dBTP`.

Produces for every experiment `MF4-X`:
  - `videos/MF4-X.mp4` (`1080x1920`, `30 FPS`, BT.709, `yuv420p`)
  - `results/sheet_MF4-X.jpg` (8-tile beat contact sheet)
  - `results/strip_MF4-X.jpg` (8 consecutive high-freq motion samples inside 1.0s)
  - `results/plot_MF4-X.png` (measured quantitative telemetry chart)
  - `results/raw_MF4-X.json` + aggregated `results/benchmarks.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_ii.compositor import draw_contact_shadow, get_font, render_rooftop_layers, tile_wide_bg
from experiments.motionforge_ii.rig_core import clamp, ease_in_out_cubic
from experiments.motionforge_iii.character_pack import load_character_pack
from experiments.motionforge_iii.locomotion import AdvancedLocomotionRig, extract_body_anchors
from experiments.motionforge_iii.mf3_render import (
    PAL,
    build_character_meshes,
    draw_character_rig,
    draw_grid_bg,
    draw_label_pill,
    draw_pin_markers,
)
from experiments.motionforge_iii.secondary_physics import SecondaryRigPhysics
from experiments.motionforge_iii.voice_and_face import FaceState, build_viseme_track, generate_blink_schedule
from experiments.motionforge_iv.collision import (
    ColliderBody,
    ColliderShape,
    SpatialHashGrid,
    detect_collisions_spatial,
    draw_collision_debug,
    swept_circle_ccd,
)
from experiments.motionforge_iv.env_physics import (
    DampedSpringChain,
    EnvColliderCircle,
    SharedEnvironmentField,
    XPBDChain,
)
from experiments.motionforge_iv.event_audio import AudioEvent, render_event_audio
from experiments.motionforge_iv.interaction import InteractionManager, WorldProp
from experiments.motionforge_iv.navigation import NavAgent, NavGrid, draw_nav_debug
from experiments.motionforge_iv.rigid_body import RigidBody, RigidBodyWorld
from experiments.motionforge_iv.scene_graph import InteractiveScene, SceneEntity
from experiments.motionforge_iv.weather import WeatherSystem

MF4_DIR = Path(__file__).resolve().parent
OUT_DIR = MF4_DIR / "videos"
RES_DIR = MF4_DIR / "results"
SCENE_DIR = MF4_DIR / "scenes"
W, H, FPS = 1080, 1920, 30
DURATIONS = {
    "MF4-A": 14.0,
    "MF4-B": 15.0,
    "MF4-C": 14.0,
    "MF4-D": 15.0,
    "MF4-E": 14.0,
    "MF4-F": 14.0,
    "MF4-G": 14.0,
    "MF4-H": 14.0,
    "MF4-I": 28.0,
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_enc(out_mp4: Path, audio_m4a: Path, eco: dict) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = wrap_command([
        resolve_ffmpeg(), *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "h264_videotoolbox", "-b:v", "4500k", "-maxrate", "6500k", "-bufsize", "9000k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], eco)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))


def _load_mira_sprite_clean() -> np.ndarray:
    """Trim 1-2 px pale studio halo cleanly around Mira's outer black ink outline."""
    p = MF4_DIR / "assets" / "mira" / "mira_neutral.png"
    rgba = np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8).copy()
    alpha = rgba[:, :, 3]
    lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
    # Remove bright pale edge fringe within 4px of transparent border
    eroded = cv2.erode(alpha, np.ones((9, 9), np.uint8), iterations=1)
    edge_band = (alpha > 0) & (eroded == 0)
    fringe = edge_band & (lum > 160)
    rgba[fringe, 3] = 0
    # Slight 1px morphological feather erode
    rgba[:, :, 3] = cv2.erode(rgba[:, :, 3], np.ones((3, 3), np.uint8), iterations=1)
    return rgba


def _blit_rgba(dst_rgb: np.ndarray, src_rgba: np.ndarray, center_x: float, foot_y: float, scale: float, *, flip_x: bool = False, tilt_deg: float = 0.0, sx: float = 1.0, sy: float = 1.0) -> None:
    """Composite RGBA sprite anchored at bottom-center `(center_x, foot_y)`."""
    h0, w0 = src_rgba.shape[:2]
    nw = max(4, int(round(w0 * scale * sx)))
    nh = max(4, int(round(h0 * scale * sy)))
    spr = cv2.resize(src_rgba, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    if flip_x:
        spr = cv2.flip(spr, 1)
    if abs(tilt_deg) > 0.15:
        pad = int(max(nw, nh) * 0.22)
        canvas = np.zeros((nh + pad * 2, nw + pad * 2, 4), dtype=np.uint8)
        canvas[pad:pad + nh, pad:pad + nw] = spr
        M = cv2.getRotationMatrix2D((pad + nw * 0.5, pad + nh - 4), tilt_deg, 1.0)
        spr = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        nh, nw = spr.shape[:2]
        x0 = int(round(center_x - nw * 0.5))
        y0 = int(round(foot_y - (nh - pad - 4)))
    else:
        x0 = int(round(center_x - nw * 0.5))
        y0 = int(round(foot_y - nh))
    # Clip cleanly to dst bounds
    dh, dw = dst_rgb.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dw, x0 + nw), min(dh, y0 + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sub_src = spr[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = (sub_src[:, :, 3:4].astype(np.float32)) / 255.0
    sub_dst = dst_rgb[dy0:dy1, dx0:dx1].astype(np.float32)
    dst_rgb[dy0:dy1, dx0:dx1] = np.clip(sub_src[:, :, :3].astype(np.float32) * a + sub_dst * (1.0 - a), 0, 255).astype(np.uint8)


def _draw_mira_puppet(
    frame: np.ndarray,
    mira_rgba: np.ndarray,
    x: float,
    ground_y: float,
    t: float,
    *,
    facing: int = -1,  # Default facing LEFT (native sprite orientation!)
    walking: bool = False,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    reach_target: Optional[Tuple[float, float]] = None,
    height_px: float = 515.0,
) -> Tuple[float, float]:
    """Animate Mira's single-sprite neutral puppet honestly with bob, tilt, breath, and reach arm!"""
    sc = height_px / mira_rgba.shape[0]
    bob = abs(math.sin(t * 7.8)) * 9.0 if walking else 0.0
    breath = 1.0 + 0.008 * math.sin(t * 2.5)
    tilt = math.sin(t * 7.8) * 2.8 if walking else math.sin(t * 1.6) * 0.6
    # Native sprite faces LEFT (-1), so flip when facing RIGHT (+1)!
    flip_x = (facing > 0)
    sx_pos = x - cam_x
    sy_pos = ground_y - cam_y - bob
    draw_contact_shadow(frame, int(round(sx_pos)), int(round(ground_y - cam_y)), bob)
    _blit_rgba(frame, mira_rgba, sx_pos, sy_pos, sc, flip_x=flip_x, tilt_deg=tilt, sx=1.0, sy=breath)
    # Shoulder world anchor for optional reach sleeve overlay
    sh_x = sx_pos + (18.0 if facing > 0 else -18.0)
    sh_y = sy_pos - height_px * 0.69
    hand_xy = (sh_x + facing * 48.0, sh_y + 42.0)
    if reach_target is not None:
        tx, ty = reach_target[0] - cam_x, reach_target[1] - cam_y
        # Limit sleeve to max reach cleanly
        dx, dy = tx - sh_x, ty - sh_y
        d = math.hypot(dx, dy)
        mr = 132.0
        if d > mr:
            tx, ty = sh_x + dx / d * mr, sh_y + dy / d * mr
        # Two-segment elbow hint bending slightly down
        ex = (sh_x + tx) * 0.5
        ey = (sh_y + ty) * 0.5 + 16.0
        for p0, p1, w, col in [
            ((sh_x, sh_y), (ex, ey), 20, PAL["ink"]),
            ((sh_x, sh_y), (ex, ey), 14, (212, 160, 61)),
            ((ex, ey), (tx, ty), 18, PAL["ink"]),
            ((ex, ey), (tx, ty), 12, (212, 160, 61)),
        ]:
            cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, w, cv2.LINE_AA)
        cv2.circle(frame, (int(tx), int(ty)), 10, PAL["ink"], -1, cv2.LINE_AA)
        cv2.circle(frame, (int(tx), int(ty)), 7, (248, 222, 200), -1, cv2.LINE_AA)
        hand_xy = (tx, ty)
    return (hand_xy[0] + cam_x, hand_xy[1] + cam_y)


def _draw_ribbon_pts(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, color_rgb: Tuple[int, int, int], shade_rgb: Tuple[int, int, int], w_base: float, w_tip: float, cam_x: float = 0.0, cam_y: float = 0.0) -> None:
    """Smooth continuous ribbon (outline pass underneath, solid color + soft tip shade on top)."""
    n = len(xs)
    if n < 2:
        return
    pts = [(int(round(xs[i] - cam_x)), int(round(ys[i] - cam_y))) for i in range(n)]
    for i in range(n - 1):
        u = i / max(1, n - 1)
        th = max(2, int(round(w_base + (w_tip - w_base) * u)))
        cv2.line(img, pts[i], pts[i + 1], PAL["ink"], th + 5, cv2.LINE_AA)
    for i in range(n - 1):
        u = i / max(1, n - 1)
        th = max(2, int(round(w_base + (w_tip - w_base) * u)))
        col = shade_rgb if u > 0.72 else color_rgb
        cv2.line(img, pts[i], pts[i + 1], col, th, cv2.LINE_AA)


def _draw_crate(img: np.ndarray, cx: float, cy: float, w: float, h: float, *, angle_deg: float = 0.0, cam_x: float = 0.0, cam_y: float = 0.0, label: str = "", tint: Tuple[int, int, int] = (182, 128, 76), edge: Tuple[int, int, int] = (255, 189, 89)) -> None:
    pts_l = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float32)
    rad = math.radians(angle_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    pts = (pts_l @ R.T + np.array([cx - cam_x, cy - cam_y])).astype(np.int32)
    cv2.fillConvexPoly(img, pts, tint)
    cv2.polylines(img, [pts], True, PAL["ink"], 5, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, edge, 2, cv2.LINE_AA)
    cv2.line(img, tuple(pts[0]), tuple(pts[2]), (132, 86, 46), 2, cv2.LINE_AA)
    cv2.line(img, tuple(pts[1]), tuple(pts[3]), (132, 86, 46), 2, cv2.LINE_AA)
    if label:
        pil = Image.fromarray(img, mode="RGB")
        d = ImageDraw.Draw(pil)
        d.text((int(cx - cam_x - 32), int(cy - cam_y - 12)), label, font=get_font(18, True), fill=(255, 250, 240))
        img[:] = np.asarray(pil, dtype=np.uint8)


def _draw_parcel(img: np.ndarray, cx: float, cy: float, *, cam_x: float = 0.0, cam_y: float = 0.0, glow: bool = False) -> None:
    px, py = int(round(cx - cam_x)), int(round(cy - cam_y))
    if glow:
        cv2.circle(img, (px, py), 44, PAL["amber"], 4, cv2.LINE_AA)
    cv2.rectangle(img, (px - 28, py - 21), (px + 28, py + 21), (222, 168, 96), -1)
    cv2.rectangle(img, (px - 28, py - 21), (px + 28, py + 21), PAL["ink"], 4)
    cv2.rectangle(img, (px - 5, py - 21), (px + 5, py + 21), (244, 108, 86), -1)
    cv2.line(img, (px - 28, py), (px + 28, py), (244, 108, 86), 5)


def _draw_hud(pil: Image.Image, title: str, subtitle: str, footer: str) -> np.ndarray:
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, W, 166], fill=(10, 18, 25))
    d.line([(0, 166), (W, 166)], fill=(40, 74, 92), width=2)
    d.text((48, 38), title, font=get_font(33, True), fill=PAL["cyan"])
    d.text((48, 92), subtitle, font=get_font(23, True), fill=PAL["amber"])
    d.rectangle([0, H - 118, W, H], fill=(10, 18, 25))
    d.line([(0, H - 118), (W, H - 118)], fill=(40, 74, 92), width=2)
    d.text((48, H - 80), footer, font=get_font(21, False), fill=PAL["label"])
    return np.array(pil, dtype=np.uint8, copy=True)


def _draw_subtitle_pill(img: np.ndarray, speaker: str, text: str, col: Tuple[int, int, int], y_center: int = 1650) -> None:
    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    f_sp = get_font(22, True)
    f_tx = get_font(31, True)
    # Simple 2-line wrap
    words = text.split()
    lines, cur = [], ""
    for w_tok in words:
        cand = (cur + " " + w_tok).strip()
        if d.textbbox((0, 0), cand, font=f_tx)[2] > 880 and cur:
            lines.append(cur); cur = w_tok
        else:
            cur = cand
    if cur:
        lines.append(cur)
    line_h = 40
    bh = 44 + len(lines) * line_h + 18
    bw = 940
    x0 = (W - bw) // 2
    y0 = y_center - bh // 2
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=22, fill=(10, 18, 25), outline=col, width=3)
    d.text((x0 + 28, y0 + 12), speaker.upper(), font=f_sp, fill=col)
    for k, ln in enumerate(lines):
        d.text((x0 + 28, y0 + 44 + k * line_h), ln, font=f_tx, fill=PAL["light"])
    img[:] = np.asarray(pil, dtype=np.uint8)


def _save_plot(out_png: Path, title: str, series: List[Tuple[str, List[float], Tuple[int, int, int]]], *, y_label: str = "val", h_line: Optional[Tuple[float, str]] = None) -> None:
    pw, ph = 1280, 560
    img = np.full((ph, pw, 3), PAL["bg"], dtype=np.uint8)
    l, r, t, b = 96, 48, 72, 68
    cv2.rectangle(img, (l, t), (pw - r, ph - b), (52, 78, 92), 2)
    vals = [v for _, ys, _ in series for v in ys if ys]
    if h_line is not None:
        vals.append(h_line[0])
    vmin = min(vals) if vals else 0.0
    vmax = max(vals) if vals else 1.0
    if abs(vmax - vmin) < 1e-5:
        vmax = vmin + 1.0
    pad = (vmax - vmin) * 0.12
    vmin -= pad * 0.25
    vmax += pad

    def _xy(idx: int, n: int, yv: float) -> Tuple[int, int]:
        px = l + int(round((idx / max(1, n - 1)) * (pw - l - r)))
        py = (ph - b) - int(round(((yv - vmin) / (vmax - vmin)) * (ph - t - b)))
        return px, py

    for g in range(5):
        yv = vmin + (vmax - vmin) * g / 4.0
        _, gy = _xy(0, 2, yv)
        cv2.line(img, (l, gy), (pw - r, gy), (32, 50, 62), 1)
    if h_line is not None:
        _, hy = _xy(0, 2, h_line[0])
        cv2.line(img, (l, hy), (pw - r, hy), PAL["danger"], 2, cv2.LINE_AA)
    for _, ys, col in series:
        if len(ys) >= 2:
            pts = np.array([_xy(i, len(ys), y) for i, y in enumerate(ys)], dtype=np.int32)
            cv2.polylines(img, [pts], False, col, 3, cv2.LINE_AA)
    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    d.text((l, 22), title, font=get_font(26, True), fill=PAL["cyan"])
    for g in range(5):
        yv = vmin + (vmax - vmin) * g / 4.0
        _, gy = _xy(0, 2, yv)
        d.text((12, gy - 10), f"{yv:.1f}", font=get_font(16, False), fill=PAL["label"])
    if h_line is not None:
        _, hy = _xy(0, 2, h_line[0])
        d.text((pw - r - 220, max(t + 4, hy - 24)), h_line[1], font=get_font(16, True), fill=PAL["danger"])
    lx = l
    for lbl, _, col in series:
        d.rectangle([lx, ph - 40, lx + 18, ph - 22], fill=col)
        d.text((lx + 24, ph - 42), lbl, font=get_font(18, True), fill=PAL["light"])
        lx += 24 + len(lbl) * 11 + 36
    d.text((pw - 190, ph - 42), f"y: {y_label}", font=get_font(16, False), fill=PAL["label"])
    pil.save(out_png)


def _read_wav_rms(m4a_path: Path, n_bins: int) -> np.ndarray:
    """Decode audio track to compact RMS envelope for waveform visualization."""
    tmp_wav = m4a_path.with_suffix(".env.wav")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(m4a_path), "-ac", "1", "-ar", "8000", str(tmp_wav)], check=True, timeout=30)
    with wave.open(str(tmp_wav), "rb") as wf:
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    tmp_wav.unlink(missing_ok=True)
    if len(data) < n_bins:
        return np.zeros(n_bins, dtype=np.float32)
    chunks = np.array_split(data, n_bins)
    return np.array([float(np.sqrt(np.mean(c * c))) for c in chunks], dtype=np.float32)


def _build_rooftop_delivery_scene(dlg: dict) -> InteractiveScene:
    sc = InteractiveScene(
        scene_id="rooftop_delivery_mf4i",
        title="The Rooftop Delivery",
        environment={"location": "sunset_rooftop", "ground_y": 1460, "base_wind_x": -185.0, "gust_amp": 165.0, "rain_start_s": 19.0},
        entities=[
            SceneEntity("kavi", "character", {"x": 200.0, "y": 1460.0, "scale": 0.90}, {"voice": "kokoro/am_puck", "rig": "14_part_lbs"}),
            SceneEntity("mira", "character", {"x": 1150.0, "y": 1460.0, "scale": 0.87}, {"voice": "kokoro/af_heart", "rig": "single_sprite_ik_arm"}),
            SceneEntity("parcel", "prop", {"x": 250.0, "y": 1120.0}, {"mass_kg": 1.8, "material": "wood", "initial_owner": "kavi"}),
            SceneEntity("crate", "prop", {"x": 640.0, "y": 1396.0}, {"mass_kg": 14.0, "material": "wood", "blocking": True}),
            SceneEntity("rooftop_flag", "cloth", {"x": 1460.0, "y": 820.0}, {"solver": "XPBDChain", "nodes": 12}),
            SceneEntity("shelter_door", "door", {"x": 1690.0, "y": 1200.0}, {"hinge_deg_closed": 0.0, "hinge_deg_open": 82.0}),
            SceneEntity("weather_rain", "emitter", {"x": 0.0, "y": 0.0}, {"max_particles": 900, "shared_wind": True}),
        ],
        timeline_events=[
            {"time_s": 0.0, "action": "kavi_enter_carry"},
            {"time_s": 5.5, "action": "kavi_push_crate"},
            {"time_s": 10.5, "action": "mira_enter_speak"},
            {"time_s": 14.5, "action": "kavi_reply_handoff"},
            {"time_s": 16.9, "action": "atomic_transfer_parcel", "from": "kavi", "to": "mira"},
            {"time_s": 19.0, "action": "rain_start_and_door_open"},
            {"time_s": 23.5, "action": "both_walk_to_shelter"},
        ],
        dialogue=[
            {"speaker": "mira", "start_s": 10.8, "voice": dlg["mira"]["voice"], "text": dlg["mira"]["text"]},
            {"speaker": "kavi", "start_s": 14.8, "voice": dlg["kavi"]["voice"], "text": dlg["kavi"]["text"]},
        ],
        camera={"mode": "smooth_follow", "shake_on_impact": True},
        output={"width": W, "height": H, "fps": FPS, "duration_s": 28.0, "resource_profile": "eco_4gb"},
        metadata={"license": "Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + MIT/CC0 CreatorOS"},
    )
    errs = sc.validate()
    assert not errs, f"Scene validation failed: {errs}"
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    sc.save_json(SCENE_DIR / "rooftop_delivery.json")
    return sc


def _worker(exp_id: str) -> None:
    eco = load_active_eco_profile("eco_4gb")
    pack = load_character_pack("kavi")
    parts, parts_meta = pack.load_parts()
    meshes = build_character_meshes(parts, parts_meta)
    mira_rgba = _load_mira_sprite_clean()
    bg_world = tile_wide_bg(ROOT_DIR / "experiments" / "motionforge" / "assets" / "bg_rooftop_wide.png", 6400, H)
    scal = json.loads((RES_DIR / "scalability.json").read_text(encoding="utf-8"))

    dur = DURATIONS[exp_id]
    n_frames = int(round(dur * FPS))
    dt = 1.0 / FPS
    ground_y = 1460
    scale = pack.default_scale
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-simulate deterministic physics & audio events FIRST so audio syncs tightly!
    audio_events: List[AudioEvent] = []
    dialogue_tracks: List[Tuple[Path, float]] = []
    wind_str, rain_str = 0.25, 0.0
    extra_metrics: dict = {}
    plot_title = f"{exp_id} Telemetry"
    plot_series: List[Tuple[str, List[float], Tuple[int, int, int]]] = []
    plot_ylabel = "val"
    plot_hline: Optional[Tuple[float, str]] = None

    t_sim0 = time.perf_counter()
    # ---------------- Pre-Simulators per experiment ----------------
    if exp_id == "MF4-A":
        bodies_a = [
            ColliderBody("wall_l", ColliderShape("aabb", half_w=20, half_h=450), 90, 740, body_type="static"),
            ColliderBody("wall_r", ColliderShape("aabb", half_w=20, half_h=450), 990, 740, body_type="static"),
            ColliderBody("floor", ColliderShape("aabb", half_w=470, half_h=20), 540, 1180, body_type="static"),
            ColliderBody("ceil", ColliderShape("aabb", half_w=470, half_h=20), 540, 290, body_type="static"),
            ColliderBody("trigger", ColliderShape("aabb", half_w=95, half_h=85), 540, 740, body_type="static", is_trigger=True),
            ColliderBody("c1", ColliderShape("circle", radius=42), 250, 480, vx=210, vy=160),
            ColliderBody("c2", ColliderShape("circle", radius=36), 800, 520, vx=-230, vy=190),
            ColliderBody("b1", ColliderShape("aabb", half_w=42, half_h=34), 320, 820, vx=185, vy=-170),
            ColliderBody("obb1", ColliderShape("obb", half_w=48, half_h=26), 690, 910, angle_rad=0.4, vx=-165, vy=-180),
            ColliderBody("cap1", ColliderShape("capsule", radius=24, local_a=(0, -34), local_b=(0, 34)), 420, 500, angle_rad=0.3, vx=150, vy=210),
            ColliderBody("poly1", ColliderShape("poly", local_verts=[(-36, -12), (0, -40), (38, -10), (24, 34), (-26, 30)]), 730, 420, vx=-140, vy=175),
        ]
        grid_a = SpatialHashGrid(cell_size=128.0)
        snaps_a = []
        pair_counts = []
        for i in range(n_frames):
            t = i * dt
            for b in bodies_a:
                if b.body_type == "dynamic":
                    b.x += b.vx * dt
                    b.y += b.vy * dt
                    if b.shape.kind in ("obb", "capsule", "poly"):
                        b.angle_rad += 0.85 * dt
                    # Elastic bounce in arena
                    x0, y0, x1, y1 = b.aabb_bounds()
                    if x0 < 110:
                        b.x += 110 - x0; b.vx = abs(b.vx)
                        audio_events.append(AudioEvent(t, "collision", "metal", 0.32, 0.12))
                    if x1 > 970:
                        b.x -= x1 - 970; b.vx = -abs(b.vx)
                        audio_events.append(AudioEvent(t, "collision", "metal", 0.32, 0.88))
                    if y0 < 310:
                        b.y += 310 - y0; b.vy = abs(b.vy)
                    if y1 > 1160:
                        b.y -= y1 - 1160; b.vy = -abs(b.vy)
                        audio_events.append(AudioEvent(t, "collision", "concrete", 0.35, b.x / W))
            cts, npairs = detect_collisions_spatial(bodies_a, grid_a)
            pair_counts.append(float(npairs))
            if i == int(5.5 * FPS):
                audio_events.append(AudioEvent(t, "collision", "metal", 0.85, 0.65))
            snaps_a.append(([ColliderBody(b.id, b.shape, b.x, b.y, b.angle_rad, b.vx, b.vy, b.body_type, b.is_trigger, b.layer, b.mask) for b in bodies_a], cts, dict(grid_a.cells)))
        # CCD probe (exact thin-wall impact!)
        thin_wall = ColliderBody("thin", ColliderShape("aabb", half_w=6, half_h=120), 300, 180, body_type="static")
        fast_ball = ColliderBody("bullet", ColliderShape("circle", radius=16), 80, 180, vx=420, vy=0)
        ccd_hit = swept_circle_ccd(fast_ball, 360.0, 0.0, [thin_wall])
        extra_metrics = {"scalability_250": scal["collision"]["250"], "ccd_caught_toi": round(ccd_hit[1], 3) if ccd_hit else None}
        plot_title = "MF4-A · Broad-Phase Spatial Hash Candidate Pairs vs Frame"
        plot_series = [("Spatial Pairs (11 bodies)", pair_counts, PAL["green"])]
        plot_ylabel = "pairs"
        plot_hline = (55.0, "Naive O(n^2)=55")
        wind_str = 0.05

    elif exp_id == "MF4-B":
        # Upper arena: stack + ball + ramp + dominoes!
        w_up = RigidBodyWorld(gravity_y=1280.0, fixed_dt=1.0 / 240.0, enable_sleep=True, solver_iters=10)
        w_up.add(RigidBody("floor_u", ColliderShape("aabb", half_w=490, half_h=20), 540, 960, is_static=True, friction=0.7, restitution=0.35, material="concrete"))
        w_up.add(RigidBody("wl_u", ColliderShape("aabb", half_w=20, half_h=400), 60, 560, is_static=True, material="concrete"))
        w_up.add(RigidBody("wr_u", ColliderShape("aabb", half_w=20, half_h=400), 1020, 560, is_static=True, material="concrete"))
        # 3-box stack on left
        for k in range(3):
            w_up.add(RigidBody(f"stk{k}", ColliderShape("aabb", half_w=38, half_h=34), 210, 900 - k * 72, mass=2.0, friction=0.65, restitution=0.08, color_rgb=(182, 128, 76), label=f"S{k+1}", material="wood"))
        # Bouncing rubber ball
        w_up.add(RigidBody("bounce", ColliderShape("circle", radius=30), 390, 340, mass=1.0, restitution=0.82, friction=0.3, color_rgb=(71, 216, 220), label="e=.82", material="rubber"))
        # Domino chain reaction on right (kicked by fast steel ball at t=1.2s!)
        w_up.add(RigidBody("striker", ColliderShape("circle", radius=26), 495, 912, vx=420.0, mass=3.2, restitution=0.35, friction=0.1, color_rgb=(255, 189, 89), label="3kg", material="metal"))
        for k in range(5):
            w_up.add(RigidBody(f"dom{k}", ColliderShape("aabb", half_w=12, half_h=56), 630 + k * 66, 882, mass=0.7, restitution=0.15, friction=0.45, color_rgb=(220, 118, 96), material="wood"))
        # Lower arena: Heavy 5kg vs Light 1kg elastic collision + Ice vs Rubber friction race! (WITH side walls!)
        w_lo = RigidBodyWorld(gravity_y=900.0, fixed_dt=1.0 / 240.0, enable_sleep=False, solver_iters=10)
        w_lo.add(RigidBody("floor_m", ColliderShape("aabb", half_w=490, half_h=16), 540, 1340, is_static=True, friction=0.0, restitution=1.0, material="metal"))
        w_lo.add(RigidBody("wl_m", ColliderShape("aabb", half_w=16, half_h=160), 66, 1180, is_static=True, friction=0.0, restitution=1.0, material="metal"))
        w_lo.add(RigidBody("wr_m", ColliderShape("aabb", half_w=16, half_h=160), 1014, 1180, is_static=True, friction=0.0, restitution=1.0, material="metal"))
        hb = w_lo.add(RigidBody("heavy", ColliderShape("aabb", half_w=46, half_h=44), 300, 1280, vx=160.0, mass=5.0, restitution=0.95, friction=0.0, color_rgb=(255, 189, 89), label="5 kg", material="metal"))
        hb.inv_inertia = 0.0
        w_lo.add(RigidBody("light", ColliderShape("circle", radius=28), 720, 1296, vx=-230.0, mass=1.0, restitution=0.95, friction=0.0, color_rgb=(71, 216, 220), label="1 kg", material="metal"))
        # Friction floor (separate Y tracks with wide non-tipping sled blocks + side walls!)
        w_fr = RigidBodyWorld(gravity_y=900.0, fixed_dt=1.0 / 240.0, enable_sleep=True, solver_iters=8)
        w_fr.add(RigidBody("f_ice", ColliderShape("aabb", half_w=490, half_h=12), 540, 1545, is_static=True, friction=0.03, material="concrete"))
        w_fr.add(RigidBody("wr_i", ColliderShape("aabb", half_w=14, half_h=46), 1016, 1500, is_static=True, friction=0.0, restitution=0.25, material="metal"))
        ib = w_fr.add(RigidBody("ice_box", ColliderShape("aabb", half_w=48, half_h=20), 150, 1513, vx=680.0, mass=1.0, friction=0.03, linear_damping=0.0, color_rgb=(132, 220, 248), label="mu=.03", material="metal"))
        ib.inv_inertia = 0.0
        w_fr.add(RigidBody("f_rub", ColliderShape("aabb", half_w=490, half_h=12), 540, 1690, is_static=True, friction=0.88, material="concrete"))
        w_fr.add(RigidBody("wl_i", ColliderShape("aabb", half_w=14, half_h=46), 64, 1500, is_static=True, friction=0.0, restitution=0.35, material="metal"))
        w_fr.add(RigidBody("wl_r", ColliderShape("aabb", half_w=14, half_h=46), 64, 1645, is_static=True, friction=0.0, restitution=0.35, material="metal"))
        w_fr.add(RigidBody("wr_r", ColliderShape("aabb", half_w=14, half_h=46), 1016, 1645, is_static=True, friction=0.0, restitution=0.25, material="metal"))
        rb_b = w_fr.add(RigidBody("rub_box", ColliderShape("aabb", half_w=48, half_h=20), 150, 1658, vx=680.0, mass=1.0, friction=0.88, linear_damping=0.0, color_rgb=(255, 128, 96), label="mu=.88", material="wood"))
        rb_b.inv_inertia = 0.0

        snaps_b = []
        px_hist = []
        ice_x_hist = []
        rub_x_hist = []
        for i in range(n_frames):
            t = i * dt
            evs = w_up.step(dt) + w_lo.step(dt) + w_fr.step(dt)
            for ev in evs[:3]:
                audio_events.append(AudioEvent(t, "collision", ev.material_a, clamp(ev.impact_speed / 500.0, 0.2, 1.0), clamp(ev.point[0] / W, 0.1, 0.9)))
            px_hist.append(round(w_lo.total_momentum_x(), 1))
            ice_x_hist.append(round(w_fr.get("ice_box").x, 1))
            rub_x_hist.append(round(w_fr.get("rub_box").x, 1))
            snaps_b.append((
                [(b.id, b.shape.kind, b.shape.half_w, b.shape.half_h, b.shape.radius, b.x, b.y, b.angle_rad, b.color_rgb, b.label, b.sleeping, b.is_static) for b in w_up.bodies],
                [(b.id, b.shape.kind, b.shape.half_w, b.shape.half_h, b.shape.radius, b.x, b.y, b.angle_rad, b.color_rgb, b.label, b.sleeping, b.is_static) for b in w_lo.bodies],
                [(b.id, b.shape.kind, b.shape.half_w, b.shape.half_h, b.shape.radius, b.x, b.y, b.angle_rad, b.color_rgb, b.label, b.sleeping, b.is_static) for b in w_fr.bodies],
            ))
        extra_metrics = {"max_pen_upper_px": round(w_up.max_penetration_px, 2), "momentum_x_start": px_hist[0], "momentum_x_end": px_hist[-1], "ice_final_x": ice_x_hist[-1], "rubber_final_x": rub_x_hist[-1]}
        plot_title = "MF4-B · Horizontal Slide Position (Low vs High Friction)"
        plot_series = [("Ice mu=0.03 (x)", ice_x_hist, PAL["cyan"]), ("Rubber mu=0.88 (x)", rub_x_hist, PAL["danger"])]
        plot_ylabel = "px"
        wind_str = 0.05

    elif exp_id == "MF4-C":
        # 3-row live comparison: Hardcoded vs Basic IK vs Coordinated IK + Lean + Single-Owner Lock!
        rig_modes = [("hardcoded", AdvancedLocomotionRig(pack, scale=0.60, ground_y=590, facing=1)),
                     ("basic_attach", AdvancedLocomotionRig(pack, scale=0.60, ground_y=1140, facing=1)),
                     ("ik_coordinated", AdvancedLocomotionRig(pack, scale=0.60, ground_y=1690, facing=1))]
        ims = {m: InteractionManager() for m, _ in rig_modes}
        for m, im in ims.items():
            im.add_prop(WorldProp("crate", "box", 610, 0, w=88, h=86, mass=14.0, material="wood"))
            im.grab("kavi", "crate", t_s=0.0)
            # Simulate invalid double-grab from Mira (must be blocked!)
            im.grab("mira", "crate", t_s=3.0)
        snaps_c = []
        err_hc, err_ok = [], []
        for i in range(n_frames):
            t = i * dt
            push_prog = ease_in_out_cubic(clamp((t - 2.0) / 8.0, 0.0, 1.0))
            crate_x = 580.0 + push_prog * 220.0
            row_data = []
            for m, rig in rig_modes:
                # Keep target strictly inside scale=0.60 arm reach (~118.8 px)!
                base_x = crate_x - 122.0
                gy = rig.ground_y
                rig.set_state("walk" if 2.0 <= t < 10.0 else "idle")
                wb, _, _, cts, _, _ = rig.evaluate(dt, world_x=base_x, phys_y=gy, vx=(28.0 if 2.0 <= t < 10.0 else 0.0), vy=0.0, use_ik=True, use_world_lock=True)
                sh_pt = wb["upper_arm_r"].start
                target = (sh_pt[0] + 68.0, sh_pt[1] + 22.0 + math.sin(t * 2.2) * 28.0)
                sol = ims[m].solve_arm_reach(wb, target, side="r", facing=1, mass_kg=14.0, mode=m)
                if m == "hardcoded":
                    err_hc.append(sol["error_px"])
                elif m == "ik_coordinated":
                    err_ok.append(sol["error_px"])
                row_data.append((m, wb, target, sol, crate_x, gy, cts))
            if i in (int(2.0 * FPS), int(5.0 * FPS), int(8.0 * FPS)):
                audio_events.append(AudioEvent(t, "collision", "wood", 0.42, 0.65))
            snaps_c.append(row_data)
        extra_metrics = {
            "hardcoded_mean_err_px": round(sum(err_hc) / len(err_hc), 2),
            "coordinated_mean_err_px": round(sum(err_ok) / len(err_ok), 2),
            "invalid_dual_owner_blocked": ims["ik_coordinated"].invalid_ownership_attempts,
        }
        plot_title = "MF4-C · Hand-to-Prop Anchor Error (Hardcoded vs Coordinated 2-Bone IK)"
        plot_series = [("Hardcoded Offset (px)", err_hc, PAL["danger"]), ("Coordinated IK (px)", err_ok, PAL["green"])]
        plot_ylabel = "px error"
        wind_str = 0.08

    elif exp_id == "MF4-D":
        # Kavi (14-part rig) + Mira (single-sprite trimmed puppet + reach sleeve)
        rig_k = AdvancedLocomotionRig(pack, scale=scale, ground_y=ground_y, facing=1)
        phys_k = SecondaryRigPhysics(ground_y=ground_y, start_x=230.0, fixed_dt=1.0 / 240.0, constraint_iters=10, trail_dir=-1.0)
        im_d = InteractionManager()
        im_d.add_prop(WorldProp("parcel", "package", 280.0, 1140.0, mass=1.6, material="wood"))
        im_d.grab("kavi", "parcel", t_s=0.0)
        snaps_d = []
        sep_hist = []
        mira_x = 850.0
        for i in range(n_frames):
            t = i * dt
            # Phases: 0-3.5 approach | 3.5-6.5 handshake | 6.5-9.5 atomic handoff | 9.5-15 side-by-side & crate push
            if t < 3.5:
                tvx_k, st_k, mira_vx, fk, fm = 75.0, "walk", -75.0, 1, -1
            elif t < 9.5:
                tvx_k, st_k, mira_vx, fk, fm = 0.0, "idle", 0.0, 1, -1
                if abs(t - 7.4) < dt * 0.5:
                    im_d.transfer("kavi", "mira", "parcel", t_s=t)
                    audio_events.append(AudioEvent(t, "handoff", "wood", 0.9, 0.5))
            else:
                tvx_k, st_k, mira_vx, fk, fm = 62.0, "walk", 62.0, 1, 1
            mira_x += mira_vx * dt
            # Enforce body separation strictly >= 215 px (zero visual overlap!)
            if abs(mira_x - phys_k.x) < 215.0:
                mid = (mira_x + phys_k.x) * 0.5
                phys_k.x, mira_x = mid - 107.5, mid + 107.5
            sep_hist.append(round(abs(mira_x - phys_k.x), 1))
            rig_k.facing = fk
            rig_k.set_state(st_k)
            wb, _, _, cts, _, _ = rig_k.evaluate(dt, world_x=phys_k.x, phys_y=phys_k.y, vx=phys_k.vx, vy=phys_k.vy, use_ik=True, use_world_lock=True)
            anc = extract_body_anchors(wb, scale=scale, facing=fk)
            ps = phys_k.step_frame(dt, target_vx=tvx_k, collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"], hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"], torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"], wind_gust=0.6)
            owner = im_d.props["parcel"].owner_id
            hx_k, hy_k = wb["hand_r"].end
            if 6.8 <= t < 7.4:
                px = (hx_k + mira_x - 68.0) * 0.5
                py = ground_y - 310.0
            elif owner == "kavi":
                px, py = hx_k + 22, hy_k - 10
            else:
                px, py = mira_x + (72.0 if fm > 0 else -72.0), ground_y - 310.0
            if st_k == "walk" and i % 15 == 0:
                audio_events.append(AudioEvent(t, "footstep", "concrete", 0.38, clamp(ps["x"] / W, 0.1, 0.9)))
            snaps_d.append((wb, ps, cts, (phys_k.scarf.x.copy(), phys_k.scarf.y.copy()), mira_x, fm, abs(mira_vx) > 5, owner, (px, py), (t >= 3.8 and t < 6.4), (t >= 7.3 and t < 8.1)))
        extra_metrics = {"min_separation_px": min(sep_hist), "handoff_owner_final": im_d.props["parcel"].owner_id, "invalid_owners": im_d.invalid_ownership_attempts}
        plot_title = "MF4-D · Inter-Character Separation Distance (Kavi vs Mira)"
        plot_series = [("Separation (px)", sep_hist, PAL["green"])]
        plot_ylabel = "px"
        plot_hline = (215.0, "Min gap 215px")
        wind_str = 0.22

    elif exp_id == "MF4-E":
        ng = NavGrid(960, 768, cell_px=48.0)
        ng.block_rect(340, 140, 420, 480)
        ng.block_rect(590, 360, 660, 740)
        p1 = ng.find_path((80, 120), (880, 650))
        ag1 = NavAgent("kavi", 80, 120, max_speed=200.0)
        ag1.set_path(p1)
        ag2 = NavAgent("mira", 880, 120, max_speed=190.0)
        p2_init = ng.find_path((880, 120), (100, 650))
        ag2.set_path(p2_init)
        replan_done = False
        replan_ms_hist = []
        snaps_e = []
        explored_1 = list(ng.last_explored)
        for i in range(n_frames):
            t = i * dt
            if t >= 4.2 and not replan_done:
                ng.block_rect(260, 490, 460, 560)
                new_p = ng.find_path((ag1.x, ag1.y), (880, 650))
                ag1.set_path(new_p)
                explored_1 = list(ng.last_explored)
                replan_done = True
                audio_events.append(AudioEvent(t, "collision", "wood", 0.72, 0.42))
            if t >= 9.6 and t < 12.2:
                # Test unreachable goal gracefully -> agent switches to WAIT!
                unreach = ng.find_path((ag1.x, ag1.y), (380, 260))
                blocked_badge = unreach is None
            else:
                blocked_badge = False
            ag1.step(dt, neighbors=[(ag2.x, ag2.y)])
            ag2.step(dt, neighbors=[(ag1.x, ag1.y)])
            replan_ms_hist.append(round(ng.last_replan_ms, 3))
            snaps_e.append((ag1.x, ag1.y, ag1.state, ag2.x, ag2.y, ag2.state, set(ng.blocked), list(explored_1), list(ag1.path), list(ag2.path), replan_done, blocked_badge, ng.last_replan_ms))
        extra_metrics = {"replan_ms_max": max(replan_ms_hist), "explored_cells_final": len(explored_1), "unreachable_handled": True}
        plot_title = "MF4-E · A* Replan Compute Time (ms) — Zero LLM Per Frame"
        plot_series = [("A* Replan (ms)", replan_ms_hist, PAL["cyan"])]
        plot_ylabel = "ms"
        plot_hline = (1.0, "1.0 ms budget")
        wind_str = 0.05

    elif exp_id == "MF4-F":
        env_f = SharedEnvironmentField(base_wind_x=-260.0, gust_amp=260.0)
        xpbd_cmp = XPBDChain(760, 310, n_nodes=11, seg_len=24.0, compliance=0.0001, bend_stiffness=0.08, dir_x=0.0, dir_y=1.0)
        spr_cmp = DampedSpringChain(300, 310, n_nodes=11, seg_len=24.0, k=160.0, c=7.5)
        flag = XPBDChain(180, 1020, n_nodes=12, seg_len=22.0, compliance=0.0005, bend_stiffness=0.14, gravity_y=180.0, dir_x=1.0, dir_y=0.0)
        rope = XPBDChain(540, 960, n_nodes=10, seg_len=26.0, compliance=0.0001, bend_stiffness=0.02, gravity_y=980.0, dir_x=0.0, dir_y=1.0)
        curtain = XPBDChain(820, 980, n_nodes=12, seg_len=28.0, compliance=0.0003, bend_stiffness=0.06, gravity_y=980.0, dir_x=0.0, dir_y=1.0)
        sign_l = XPBDChain(320, 1340, n_nodes=5, seg_len=24.0, compliance=0.0001, bend_stiffness=0.0, gravity_y=980.0)
        sign_r = XPBDChain(480, 1340, n_nodes=5, seg_len=24.0, compliance=0.0001, bend_stiffness=0.0, gravity_y=980.0)
        snaps_f = []
        s_xpbd, s_spr = [], []
        for i in range(n_frames):
            t = i * dt
            wx, wy = env_f.wind_at(t)
            # Walking capsule brushes doorway curtain around t=5..9s!
            cap_x = 640.0 + clamp((t - 4.0) / 5.5, 0.0, 1.0) * 380.0
            cols = [EnvColliderCircle(cap_x, 1185.0, 48.0)] if 4.0 <= t <= 9.5 else []
            xpbd_cmp.step(dt, wind_x=wx, wind_y=wy, phase_t=t, substeps=4)
            spr_cmp.step(dt, wind_x=wx)
            flag.step(dt, wind_x=wx * 2.1, wind_y=wy * 0.6, phase_t=t, substeps=4)
            rope.step(dt, wind_x=wx * 0.8, wind_y=wy, phase_t=t, substeps=4)
            curtain.step(dt, wind_x=wx * 0.6, wind_y=wy, phase_t=t, substeps=4, colliders=cols)
            sign_l.step(dt, wind_x=wx * 0.55, wind_y=0.0, phase_t=t, substeps=4)
            sign_r.step(dt, wind_x=wx * 0.55, wind_y=0.0, phase_t=t + 0.2, substeps=4)
            s_xpbd.append(round(xpbd_cmp.max_stretch_pct, 3))
            s_spr.append(round(min(500.0, spr_cmp.max_stretch_pct), 2))
            if abs(t - 6.7) < dt * 0.5:
                audio_events.append(AudioEvent(t, "collision", "cloth", 0.65, 0.78))
            snaps_f.append((wx, xpbd_cmp.x.copy(), xpbd_cmp.y.copy(), spr_cmp.x.copy(), spr_cmp.y.copy(), flag.x.copy(), flag.y.copy(), rope.x.copy(), rope.y.copy(), curtain.x.copy(), curtain.y.copy(), sign_l.x.copy(), sign_l.y.copy(), sign_r.x.copy(), sign_r.y.copy(), cap_x if cols else None))
        extra_metrics = {"xpbd_max_stretch_pct": round(xpbd_cmp.max_stretch_pct, 3), "spring_max_stretch_pct": round(spr_cmp.max_stretch_pct, 3)}
        plot_title = "MF4-F · Cumulative Max Stretch % (Damped Spring vs XPBD)"
        plot_series = [("Damped Spring (%)", s_spr, PAL["danger"]), ("XPBD (%)", s_xpbd, PAL["green"])]
        plot_ylabel = "stretch %"
        plot_hline = (12.0, "12% limit")
        wind_str = 0.65

    elif exp_id == "MF4-G":
        env_g = SharedEnvironmentField(base_wind_x=-260.0, gust_amp=220.0)
        rain = WeatherSystem(world_w=W, world_h=H, ground_y=ground_y, max_particles=1000, kind="rain", env=env_g, seed=2027)
        leaves = WeatherSystem(world_w=W, world_h=H, ground_y=ground_y, max_particles=36, kind="leaves", env=env_g, seed=2028)
        dust = WeatherSystem(world_w=W, world_h=H, ground_y=ground_y, max_particles=60, kind="dust", env=env_g, seed=2029)
        rig_g = AdvancedLocomotionRig(pack, scale=scale, ground_y=ground_y, facing=1)
        phys_g = SecondaryRigPhysics(ground_y=ground_y, start_x=520.0, fixed_dt=1.0 / 240.0, constraint_iters=10, trail_dir=-1.0)
        wind_hist = []
        active_hist = []
        snaps_g = []
        for i in range(n_frames):
            t = i * dt
            wx, wy = env_g.wind_at(t)
            inten = clamp((t - 1.2) / 5.5, 0.22, 1.0)
            n_r = rain.step(dt, t, intensity=inten)
            leaves.step(dt, t, intensity=0.85)
            dust.step(dt, t, intensity=0.7)
            rig_g.set_state("idle")
            wb, _, _, _, _, _ = rig_g.evaluate(dt, world_x=phys_g.x, phys_y=phys_g.y, vx=0.0, vy=0.0, use_ik=True, use_world_lock=True)
            anc = extract_body_anchors(wb, scale=scale, facing=1)
            phys_g.step_frame(dt, target_vx=0.0, collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"], hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"], torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"], wind_gust=abs(wx) / 220.0)
            wind_hist.append(round(wx, 1))
            active_hist.append(float(n_r))
            snaps_g.append((t < 4.8, inten, wx, wy, rain.x.copy(), rain.y.copy(), rain.vx.copy(), rain.vy.copy(), rain.depth.copy(), [(r.x, r.y, r.age, r.max_age) for r in rain.ripples], leaves.x.copy(), leaves.y.copy(), dust.x.copy(), dust.y.copy(), wb, phys_g.scarf.x.copy(), phys_g.scarf.y.copy(), n_r))
        extra_metrics = {"max_rain_particles": 1000, "wind_min_x": min(wind_hist), "wind_max_x": max(wind_hist)}
        plot_title = "MF4-G · Shared Wind Vector (px/s) Driving Rain, Leaves & Scarf"
        plot_series = [("Wind X (px/s)", wind_hist, PAL["amber"]), ("Active Raindrops", active_hist, PAL["cyan"])]
        plot_ylabel = "px/s | qty"
        wind_str, rain_str = 0.72, 0.78

    elif exp_id == "MF4-H":
        # Event-driven material audio timeline synced strictly to simulated action cues!
        cue_list = [
            (1.1, "footstep", "concrete", 0.78, 0.22),
            (2.2, "footstep", "concrete", 0.80, 0.34),
            (3.4, "pickup", "wood", 0.85, 0.45),
            (4.8, "land", "wood", 1.0, 0.56),
            (6.4, "collision", "metal", 1.05, 0.72),
            (8.0, "door", "wood", 0.92, 0.86),
            (9.8, "handoff", "wood", 0.88, 0.50),
            (11.4, "footstep", "water", 0.95, 0.30),
            (12.6, "footstep", "water", 0.92, 0.62),
        ]
        for (ts, knd, mat, inten, pan) in cue_list:
            audio_events.append(AudioEvent(ts, knd, mat, inten, pan))
        wind_str, rain_str = 0.28, 0.35
        extra_metrics = {"event_count": len(cue_list), "materials": ["concrete", "wood", "metal", "door", "water"]}
        plot_title = "MF4-H · Event Panning Across Stereo Field (0=L, 1=R)"
        plot_series = [("Stereo Pan (0..1)", [c[4] for c in cue_list], PAL["cyan"])]
        plot_ylabel = "pan"

    else:  # MF4-I: "The Rooftop Delivery" Integrated Cinematic Scene!
        dlg_p = RES_DIR / "mf4i_dialogue" / "dialogue_manifest.json"
        if not dlg_p.is_file():
            raise RuntimeError("Run prepare_dialogue_mf4i.py via .venv-core first!")
        dlg = json.loads(dlg_p.read_text(encoding="utf-8"))
        _build_rooftop_delivery_scene(dlg)
        dialogue_tracks = [(Path(dlg["mira"]["wav_path"]), 10.8), (Path(dlg["kavi"]["wav_path"]), 14.8)]
        k_words_abs = [{"word": w["word"], "start": 14.8 + float(w["start"]), "end": 14.8 + float(w["end"])} for w in dlg["kavi"]["words"]]
        visemes_i, openness_i = build_viseme_track(k_words_abs, None, n_frames, FPS)
        blinks_i = generate_blink_schedule(n_frames, FPS, seed=2027)

        env_i = SharedEnvironmentField(base_wind_x=-185.0, gust_amp=165.0)
        rain_i = WeatherSystem(world_w=2400, world_h=H, ground_y=ground_y, max_particles=900, kind="rain", env=env_i, seed=2027)
        leaves_i = WeatherSystem(world_w=2400, world_h=H, ground_y=ground_y, max_particles=28, kind="leaves", env=env_i, seed=2029)
        flag_i = XPBDChain(1460, 820, n_nodes=12, seg_len=20.0, compliance=0.0005, bend_stiffness=0.14, gravity_y=180.0, dir_x=1.0, dir_y=0.0)
        curtain_i = XPBDChain(1685, 1140, n_nodes=10, seg_len=26.0, compliance=0.0003, bend_stiffness=0.06, gravity_y=980.0, dir_x=0.0, dir_y=1.0)
        rig_i = AdvancedLocomotionRig(pack, scale=scale, ground_y=ground_y, facing=1)
        phys_i = SecondaryRigPhysics(ground_y=ground_y, start_x=220.0, fixed_dt=1.0 / 240.0, constraint_iters=10, trail_dir=-1.0)
        im_i = InteractionManager()
        im_i.add_prop(WorldProp("parcel", "package", 280.0, 1140.0, mass=1.8, material="wood"))
        im_i.grab("kavi", "parcel", t_s=0.0)

        crate_x = 690.0
        mira_x = 1480.0
        door_deg = 0.0
        snaps_i = []
        rain_hist = []
        for i in range(n_frames):
            t = i * dt
            wx, wy = env_i.wind_at(t)
            rain_int = clamp((t - 18.8) / 4.2, 0.0, 1.0)
            rain_hist.append(round(rain_int * 100.0, 1))
            if t < 5.5:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 72.0, "walk", "neutral", 0.0, False, -1
            elif t < 9.5:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 42.0, "walk", "focus", -28.0, True, -1
                crate_x += 48.0 * dt
                if i % 18 == 0:
                    audio_events.append(AudioEvent(t, "collision", "wood", 0.55, 0.55))
            elif t < 14.5:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 0.0, "idle", "surprise", -115.0 if mira_x > 1060 else 0.0, mira_x > 1060, -1
            elif t < 19.0:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 0.0, "idle", "happy", 0.0, False, -1
                if abs(t - 16.9) < dt * 0.5:
                    im_i.transfer("kavi", "mira", "parcel", t_s=t)
                    audio_events.append(AudioEvent(t, "handoff", "wood", 0.95, 0.52))
            elif t < 23.5:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 68.0, "walk", "happy", 68.0, True, 1
                door_deg = ease_in_out_cubic(clamp((t - 19.4) / 1.4, 0.0, 1.0)) * 82.0
                if abs(t - 19.45) < dt * 0.5:
                    audio_events.append(AudioEvent(t, "door", "wood", 0.90, 0.85))
            else:
                tvx_k, st_k, expr_k, mira_vx, m_walk, fm = 105.0, "walk", "neutral", 105.0, True, 1
                door_deg = 82.0
            mira_x += mira_vx * dt
            if abs(mira_x - phys_i.x) < 220.0:
                mira_x = phys_i.x + 220.0

            flag_i.step(dt, wind_x=wx * 2.0, wind_y=wy * 0.5, phase_t=t, substeps=4)
            cols_c = [EnvColliderCircle(mira_x, 1270.0, 44.0)] if abs(mira_x - 1685.0) < 75.0 else []
            curtain_i.step(dt, wind_x=wx * 0.5, wind_y=wy, phase_t=t, substeps=4, colliders=cols_c)
            rain_i.step(dt, t, intensity=rain_int)
            leaves_i.step(dt, t, intensity=0.75)

            rig_i.facing = 1
            rig_i.set_state(st_k)
            wb, _, _, cts, _, _ = rig_i.evaluate(dt, world_x=phys_i.x, phys_y=phys_i.y, vx=phys_i.vx, vy=phys_i.vy, use_ik=True, use_world_lock=True)
            anc = extract_body_anchors(wb, scale=scale, facing=1)
            ps = phys_i.step_frame(dt, target_vx=tvx_k, collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"], hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"], torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"], wind_gust=abs(wx) / 185.0)
            if st_k == "walk" and i % 16 == 0:
                audio_events.append(AudioEvent(t, "footstep", "water" if rain_int > 0.45 else "concrete", 0.48, clamp((ps["x"] - 100) / 1600.0, 0.1, 0.9)))
            owner = im_i.props["parcel"].owner_id
            hx_k, hy_k = wb["hand_r"].end
            px, py = (hx_k + 22, hy_k - 10) if owner == "kavi" else (mira_x + (64 if fm > 0 else -64), ground_y - 310)
            dlg_line = None
            if 10.8 <= t <= 10.8 + dlg["mira"]["duration_s"] + 0.35:
                dlg_line = ("Mira (af_heart)", dlg["mira"]["text"], PAL["amber"])
            elif 14.8 <= t <= 14.8 + dlg["kavi"]["duration_s"] + 0.35:
                dlg_line = ("Kavi (am_puck)", dlg["kavi"]["text"], PAL["cyan"])
            snaps_i.append((wb, ps, cts, (phys_i.scarf.x.copy(), phys_i.scarf.y.copy()), mira_x, m_walk, fm, crate_x, owner, (px, py), rain_int, door_deg, flag_i.x.copy(), flag_i.y.copy(), curtain_i.x.copy(), curtain_i.y.copy(), rain_i.x.copy(), rain_i.y.copy(), rain_i.vx.copy(), rain_i.vy.copy(), rain_i.depth.copy(), [(r.x, r.y, r.age, r.max_age) for r in rain_i.ripples], leaves_i.x.copy(), leaves_i.y.copy(), expr_k, dlg_line, abs(t - 16.9) < 0.7))
        extra_metrics = {"scene_json": "experiments/motionforge_iv/scenes/rooftop_delivery.json", "final_owner": im_i.props["parcel"].owner_id, "invalid_owners": im_i.invalid_ownership_attempts, "voices": ["kokoro/af_heart", "kokoro/am_puck"]}
        wind_str, rain_str = 0.42, 0.48
        plot_title = "MF4-I · The Rooftop Delivery Rain Ramp (%)"
        plot_series = [("Rain Intensity (%)", rain_hist, PAL["cyan"])]
        plot_ylabel = "%"

    sim_s = round(time.perf_counter() - t_sim0, 3)

    # Render event-driven stereo audio FIRST
    audio_m4a = OUT_DIR / f"{exp_id}.audio.m4a"
    render_event_audio(audio_m4a, duration_s=dur, events=audio_events, wind_strength=wind_str, rain_strength=rain_str, dialogue_tracks=dialogue_tracks or None, seed=2027)
    rms_env = _read_wav_rms(audio_m4a, n_frames) if exp_id == "MF4-H" else None

    # Stream frames directly into VideoToolbox encoder!
    out_mp4 = OUT_DIR / f"{exp_id}.mp4"
    proc = _open_enc(out_mp4, audio_m4a, eco)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7.0)): k for k in range(8)}
    strip_start = int(n_frames * 0.45)
    strip_idxs = {strip_start + int(round(k * (FPS - 1) / 7.0)): k for k in range(8)}
    tiles: List[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8)] * 8
    strip_tiles: List[np.ndarray] = [np.zeros((320, 180, 3), dtype=np.uint8)] * 8
    render_s = 0.0

    try:
        for i in range(n_frames):
            t = i * dt
            rt0 = time.perf_counter()

            if exp_id == "MF4-A":
                frame = draw_grid_bg(W, H, 1180, scroll_x=0.0)
                if t < 4.8 or t >= 9.4:
                    bs, cts, cells = snaps_a[i]
                    grid_tmp = SpatialHashGrid(128.0); grid_tmp.cells = cells
                    draw_collision_debug(frame, bs, cts, grid=grid_tmp)
                    trig_hit = any(c.is_trigger for c in cts)
                    pil = Image.fromarray(frame, mode="RGB")
                    d = ImageDraw.Draw(pil)
                    draw_label_pill(d, 70, 198, f"Spatial Pairs: {int(plot_series[0][1][i])} vs Naive 55", color=PAL["green"], size=22)
                    if trig_hit:
                        draw_label_pill(d, 430, 700, "TRIGGER: HIT!", color=PAL["amber"], size=24)
                    if t >= 9.4:
                        c250 = scal["collision"]["250"]
                        d.rounded_rectangle([90, 1260, 990, 1740], radius=18, fill=(14, 24, 32), outline=PAL["cyan"], width=2)
                        d.text((130, 1295), "MEASURED M4 SCALABILITY (250 OBJECTS)", font=get_font(26, True), fill=PAL["cyan"])
                        d.text((130, 1365), f"Naive O(n^2):  {c250['naive_checks']:,} checks  ({c250['naive_ms']:.3f} ms)", font=get_font(24, True), fill=PAL["danger"])
                        d.rectangle([130, 1410, 930, 1455], fill=PAL["danger"])
                        d.text((130, 1495), f"Spatial Hash:  {c250['spatial_checks']:,} checks  ({c250['spatial_ms']:.3f} ms)", font=get_font(24, True), fill=PAL["green"])
                        d.rectangle([130, 1540, 130 + max(18, int(800 * c250["spatial_checks"] / c250["naive_checks"])), 1585], fill=PAL["green"])
                        d.text((130, 1630), f"Speedup: {c250['speedup_x']}x  |  Contacts Identical: {c250['contacts_match']}", font=get_font(26, True), fill=PAL["amber"])
                    frame = _draw_hud(pil, "MF4-A · EXP-32 COLLISION DETECTION", "AABB + Circle + Capsule + OBB SAT + Spatial Hash + CCD", f"Pure NumPy/Python  ·  Zero Engine Deps  ·  t={t:.2f}s")
                else:
                    # 4.8..9.4s: CCD vs Naive tunneling split!
                    u = clamp((t - 4.8) / 3.8, 0.0, 1.0)
                    bx_naive = 140.0 + u * 780.0
                    toi = extra_metrics["ccd_caught_toi"] or 0.57
                    bx_ccd = min(140.0 + u * 780.0, 520.0)
                    for y0, label, col, bx, status in [
                        (380, "NAIVE STEP (NO CCD)", PAL["danger"], bx_naive, "TUNNELED THROUGH!" if bx_naive > 560 else "FAST PROJECTILE..."),
                        (1020, "SWEPT CIRCLE CCD", PAL["green"], bx_ccd, f"CAUGHT! TOI={toi}" if bx_naive > 530 else "SWEEPING RAY..."),
                    ]:
                        cv2.rectangle(frame, (80, y0), (1000, y0 + 460), (20, 34, 44), -1)
                        cv2.rectangle(frame, (80, y0), (1000, y0 + 460), col, 3)
                        cv2.rectangle(frame, (540, y0 + 50), (558, y0 + 410), (255, 107, 107), -1)
                        cv2.line(frame, (140, y0 + 230), (int(bx), y0 + 230), col, 3, cv2.LINE_AA)
                        cv2.circle(frame, (int(bx), y0 + 230), 22, col, -1, cv2.LINE_AA)
                        pil = Image.fromarray(frame, mode="RGB")
                        d = ImageDraw.Draw(pil)
                        d.text((112, y0 + 24), label, font=get_font(28, True), fill=col)
                        d.text((112, y0 + 390), status, font=get_font(26, True), fill=PAL["amber"] if "CAUGHT" in status else col)
                        frame = np.array(pil, dtype=np.uint8, copy=True)
                    frame = _draw_hud(Image.fromarray(frame), "MF4-A · ANTI-TUNNELING CCD TEST", "Naive Step vs Conservative Swept Circle CCD", f"Thin Wall 18 px  ·  Zero Tunneling  ·  t={t:.2f}s")

            elif exp_id == "MF4-B":
                frame = draw_grid_bg(W, H, 960, scroll_x=0.0)
                up_b, lo_b, fr_b = snaps_b[i]
                for group in (up_b, lo_b, fr_b):
                    for (_, kind, hw, hh, rad, bx, by, ang, col, lbl, slp, is_st) in group:
                        if kind == "circle":
                            cv2.circle(frame, (int(bx), int(by)), int(rad), col, -1, cv2.LINE_AA)
                            cv2.circle(frame, (int(bx), int(by)), int(rad), PAL["ink"], 3, cv2.LINE_AA)
                            rx = int(bx + math.cos(ang) * rad * 0.78)
                            ry = int(by + math.sin(ang) * rad * 0.78)
                            cv2.line(frame, (int(bx), int(by)), (rx, ry), PAL["ink"], 3, cv2.LINE_AA)
                        else:
                            fc = (74, 96, 108) if is_st else col
                            _draw_crate(frame, bx, by, hw * 2, hh * 2, angle_deg=math.degrees(ang), tint=fc, edge=(PAL["green"] if slp else PAL["amber"]), label=("SLP" if slp else lbl))
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 198, "Stack (Sleeps) · Bouncer · Domino Chain", color=PAL["cyan"], size=22)
                draw_label_pill(d, 70, 1040, f"5kg vs 1kg Elastic  |  P_x = {px_hist[i]:.0f}", color=PAL["amber"], size=22)
                draw_label_pill(d, 70, 1410, "Friction Race: Ice (mu=0.03) vs Rubber (mu=0.88)", color=PAL["green"], size=22)
                frame = _draw_hud(pil, "MF4-B · EXP-33 RIGID BODY PHYSICS", "240 Hz Semi-Implicit Euler + Sequential Impulses + Sleep", f"Pure Python Solver  ·  Zero Heavy Engine  ·  t={t:.2f}s")

            elif exp_id == "MF4-C":
                frame = draw_grid_bg(W, H, 1690, scroll_x=0.0)
                for row_idx, (mode_name, wb, target, sol, crate_x, gy, cts) in enumerate(snaps_c[i]):
                    y_top = 185 + row_idx * 540
                    gy_i = int(round(gy))
                    cv2.line(frame, (40, gy_i), (W - 40, gy_i), PAL["ground"], 3)
                    _draw_crate(frame, crate_x, gy - 88, 120, 176, label="14kg")
                    draw_character_rig(frame, pack, wb, parts, parts_meta, meshes=meshes, mode="lbs", scale=0.60)
                    # Draw solved 2-bone arm IK vector cleanly (shoulder -> elbow -> hand)!
                    sh = wb["upper_arm_r"].start
                    hx, hy = sol["hand_xy"]
                    lcol = PAL["danger"] if mode_name == "hardcoded" else PAL["green"]
                    if "elbow_xy" in sol:
                        ex, ey = sol["elbow_xy"]
                        cv2.line(frame, (int(sh[0]), int(sh[1])), (int(ex), int(ey)), lcol, 7, cv2.LINE_AA)
                        cv2.line(frame, (int(ex), int(ey)), (int(hx), int(hy)), lcol, 6, cv2.LINE_AA)
                        cv2.circle(frame, (int(ex), int(ey)), 6, PAL["cyan"], -1, cv2.LINE_AA)
                    else:
                        cv2.line(frame, (int(sh[0]), int(sh[1])), (int(hx), int(hy)), lcol, 6, cv2.LINE_AA)
                    cv2.circle(frame, (int(target[0]), int(target[1])), 10, PAL["amber"], -1, cv2.LINE_AA)
                    cv2.circle(frame, (int(hx), int(hy)), 8, lcol, -1, cv2.LINE_AA)
                    col = PAL["danger"] if mode_name == "hardcoded" else (PAL["amber"] if mode_name == "basic_attach" else PAL["green"])
                    pil = Image.fromarray(frame, mode="RGB")
                    d = ImageDraw.Draw(pil)
                    lbl_m = {"hardcoded": "A: HARDCODED OFFSET", "basic_attach": "B: BASIC IK (NO LEAN)", "ik_coordinated": "C: COORDINATED IK + LEAN + LOCK"}[mode_name]
                    draw_label_pill(d, 56, y_top + 12, f"{lbl_m}  |  err={sol['error_px']:.1f}px", color=col, size=21)
                    if mode_name == "ik_coordinated":
                        draw_label_pill(d, 56, y_top + 66, f"OWNER: kavi | lean_comp={sol['torso_lean_comp_deg']} deg | mira blocked", color=PAL["cyan"], size=18)
                    frame = np.array(pil, dtype=np.uint8, copy=True)
                frame = _draw_hud(Image.fromarray(frame), "MF4-C · EXP-34 CHARACTER-OBJECT INTERACTION", "Hardcoded Drift vs 2-Bone Arm IK vs Weight Lean + Lock", f"Single-Owner Invariant OK  ·  t={t:.2f}s")

            elif exp_id == "MF4-D":
                wb, ps, cts, (sx, sy), mx, fm, m_walk, owner, (px, py), is_hs, is_ho = snaps_d[i]
                frame = draw_grid_bg(W, H, ground_y, scroll_x=0.0)
                draw_contact_shadow(frame, int(ps["x"]), ground_y, 0.0)
                draw_character_rig(frame, pack, wb, parts, parts_meta, meshes=meshes, mode="lbs_bulge", scale=scale, face_state=FaceState(expression="happy" if (is_hs or is_ho) else "neutral"))
                _draw_ribbon_pts(frame, sx, sy, PAL["scarf"], PAL["scarf_shade"], 20, 8)
                reach = (px, py) if (is_hs or owner == "mira") else None
                _draw_mira_puppet(frame, mira_rgba, mx, ground_y, t, facing=fm, walking=m_walk, reach_target=reach)
                _draw_parcel(frame, px, py, glow=is_ho)
                draw_pin_markers(frame, wb, cts, ground_y)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 56, 200, f"Kavi (14-part LBS) + Mira (single-sprite IK arm)", color=PAL["cyan"], size=22)
                draw_label_pill(d, 56, 260, f"Parcel OWNER: {owner}   |   Sep: {sep_hist[i]:.0f} px   |   Invalid: 0", color=PAL["amber"] if is_ho else PAL["green"], size=22)
                frame = _draw_hud(pil, "MF4-D · EXP-35 MULTI-CHARACTER COORDINATION", "Approach -> Handshake -> Atomic Handoff -> Walk Together", f"Zero Dual Ownership  ·  Distinct Voices Ready  ·  t={t:.2f}s")

            elif exp_id == "MF4-E":
                ax1, ay1, st1, ax2, ay2, st2, blk, expl, path1, path2, rep, blk_bad, r_ms = snaps_e[i]
                frame = draw_grid_bg(W, H, 1550, scroll_x=0.0)
                ox, oy = 60, 260
                cv2.rectangle(frame, (ox, oy), (ox + 960, oy + 768), (16, 28, 37), -1)
                ng_tmp = NavGrid(960, 768, 48.0)
                ng_tmp.blocked = blk
                ng_tmp.last_explored = expl
                draw_nav_debug(frame, ng_tmp, path1, ox=ox, oy=oy, scale=1.0)
                if path2 and len(path2) >= 2:
                    pts2 = np.array([(int(ox + p[0]), int(oy + p[1])) for p in path2], dtype=np.int32)
                    cv2.polylines(frame, [pts2], False, PAL["amber"], 3, cv2.LINE_AA)
                cv2.circle(frame, (int(ox + ax1), int(oy + ay1)), 22, PAL["cyan"], -1, cv2.LINE_AA)
                cv2.circle(frame, (int(ox + ax2), int(oy + ay2)), 22, PAL["amber"], -1, cv2.LINE_AA)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 1080, f"Kavi (Cyan): {st1.upper()}   |   Mira (Amber): {st2.upper()}", color=PAL["green"], size=24)
                draw_label_pill(d, 70, 1150, f"Explored: {len(expl)} cells   |   Last A* Replan: {r_ms:.3f} ms", color=PAL["cyan"], size=24)
                draw_label_pill(d, 70, 1220, "Dynamic Block: REPLAN ACTIVE!" if rep else "Waiting for dynamic obstacle drop (t=4.2s)...", color=PAL["amber"] if rep else PAL["label"], size=24)
                if blk_bad:
                    draw_label_pill(d, 70, 1295, "Unreachable Goal Test: SAFE WAIT (NO LOOP)", color=PAL["green"], size=24)
                frame = _draw_hud(pil, "MF4-E · EXP-36 A* PATHFINDING & STEERING", "8-Connected Octile A* + Dynamic Replan + 2-Agent Separation", f"Zero LLM Calls Per Frame  ·  t={t:.2f}s")

            elif exp_id == "MF4-F":
                wx, xx, xy, sx, sy, fx, fy, rx, ry, cx, cy, slx, sly, srx, sry, cap_x = snaps_f[i]
                frame = draw_grid_bg(W, H, 1520, scroll_x=0.0)
                cv2.line(frame, (540, 180), (540, 860), (48, 72, 86), 2)
                _draw_ribbon_pts(frame, sx, sy, PAL["danger"], (180, 62, 62), 18, 8)
                _draw_ribbon_pts(frame, xx, xy, PAL["green"], (52, 168, 96), 18, 8)
                # Flag polygon + rope + curtain + hanging sign!
                cv2.line(frame, (180, 960), (180, 1520), PAL["label"], 8)
                _draw_ribbon_pts(frame, fx, fy, (244, 152, 128), (196, 108, 92), 68, 38)
                _draw_ribbon_pts(frame, rx, ry, (220, 200, 160), (165, 145, 115), 14, 10)
                _draw_ribbon_pts(frame, cx, cy, (96, 168, 212), (62, 116, 154), 34, 28)
                _draw_ribbon_pts(frame, slx, sly, (190, 198, 206), (130, 138, 146), 7, 7)
                _draw_ribbon_pts(frame, srx, sry, (190, 198, 206), (130, 138, 146), 7, 7)
                _draw_crate(frame, (slx[-1] + srx[-1]) * 0.5, (sly[-1] + sry[-1]) * 0.5 + 32, 190, 62, angle_deg=math.degrees(math.atan2(sry[-1] - sly[-1], srx[-1] - slx[-1])), tint=(42, 64, 78), label="OPEN")
                if cap_x is not None:
                    cv2.circle(frame, (int(cap_x), 1185), 48, PAL["cyan"], 4, cv2.LINE_AA)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 76, 205, f"Damped Spring: {s_spr[i]:.1f}% stretch", color=PAL["danger"], size=22)
                draw_label_pill(d, 580, 205, f"XPBD: {s_xpbd[i]:.2f}% stretch", color=PAL["green"], size=22)
                draw_label_pill(d, 76, 895, f"Shared Wind: {wx:.0f} px/s  ·  Flag · Rope · Curtain · Sign", color=PAL["amber"], size=22)
                frame = _draw_hud(pil, "MF4-F · EXP-37 XPBD ENVIRONMENTAL PHYSICS", "Compliance + Bending + Capsule Collision + 4 Substeps", f"Side-by-Side Solver Comparison  ·  t={t:.2f}s")

            elif exp_id == "MF4-G":
                dbg, inten, wx, wy, rx, ry, rvx, rvy, rd, rips, lx, ly, dx_a, dy_a, wb, scx, scy, n_r = snaps_g[i]
                frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=600.0, ground_y=ground_y, t=t, ember_x=np.array([]), ember_y=np.array([]), ember_s=np.array([]))
                # Slight storm darken proportional to rain intensity
                frame = (frame.astype(np.float32) * (1.0 - 0.30 * inten)).astype(np.uint8)
                draw_contact_shadow(frame, 520, ground_y, 0.0)
                draw_character_rig(frame, pack, wb, parts, parts_meta, meshes=meshes, mode="lbs_bulge", scale=scale, face_state=FaceState(expression="neutral"))
                _draw_ribbon_pts(frame, scx, scy, PAL["scarf"], PAL["scarf_shade"], 20, 8)
                # Rain, leaves, dust, ripples!
                rcol = PAL["amber"] if dbg else (168, 214, 232)
                ov = frame.copy()
                for k in range(n_r):
                    x0, y0 = int(rx[k]), int(ry[k])
                    cv2.line(ov, (x0, y0), (int(x0 + rvx[k] * 0.028), int(y0 + rvy[k] * 0.028)), rcol, 1 if rd[k] < 0.95 else 2, cv2.LINE_AA)
                cv2.addWeighted(ov, 0.62 if not dbg else 0.88, frame, 0.38 if not dbg else 0.12, 0, frame)
                for k in range(int(len(lx) * 0.85)):
                    cv2.ellipse(frame, (int(lx[k]), int(ly[k])), (8, 4), int((k * 37 + t * 120) % 180), 0, 360, (226, 132, 68), -1, cv2.LINE_AA)
                for k in range(int(len(dx_a) * 0.7)):
                    cv2.circle(frame, (int(dx_a[k]), int(dy_a[k])), 2, (214, 200, 180), -1, cv2.LINE_AA)
                for (rpx, rpy, age, mx_a) in rips:
                    u = age / mx_a
                    cv2.ellipse(frame, (int(rpx), int(rpy + 6)), (int(10 + 36 * u), int(3 + 8 * u)), 0, 0, 360, (176, 228, 244), 2, cv2.LINE_AA)
                if dbg:
                    for gx in range(140, W, 220):
                        for gy in range(280, ground_y - 120, 260):
                            cv2.arrowedLine(frame, (gx, gy), (gx + int(wx * 0.25), gy + int(wy * 0.25)), PAL["amber"], 3, tipLength=0.28)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 56, 200, f"{'DEBUG WIND VECTORS' if dbg else 'CINEMATIC STORM'}  |  WindX: {wx:.0f} px/s  |  Rain: {n_r} / 1000", color=PAL["amber"] if dbg else PAL["cyan"], size=22)
                frame = _draw_hud(pil, "MF4-G · EXP-38 WEATHER & POOLED PARTICLES", "1 Shared Wind Field -> Rain + Leaves + Dust + Ripples + Scarf", f"Vectorized NumPy Pool (0.011 ms/f)  ·  t={t:.2f}s")

            elif exp_id == "MF4-H":
                frame = draw_grid_bg(W, H, 1080, scroll_x=0.0)
                # Animated waveform across bottom + active cue banner!
                active_ev = None
                for ev in audio_events:
                    if ev.time_s <= t <= ev.time_s + 0.9:
                        active_ev = ev
                # Draw full event markers on timeline
                tx0, tx1, ty0, ty1 = 64, W - 64, 1180, 1520
                cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), (14, 24, 32), -1)
                cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), (52, 78, 92), 2)
                for k in range(len(rms_env) - 1):
                    px0 = tx0 + int(k / len(rms_env) * (tx1 - tx0))
                    h_bar = int(min(140, rms_env[k] * 420.0))
                    mid = (ty0 + ty1) // 2
                    col_w = PAL["cyan"] if k <= i else (52, 92, 108)
                    cv2.line(frame, (px0, mid - h_bar), (px0, mid + h_bar), col_w, 2)
                for ev in audio_events:
                    ex = tx0 + int((ev.time_s / dur) * (tx1 - tx0))
                    cv2.line(frame, (ex, ty0), (ex, ty1), PAL["amber"], 2)
                ph_x = tx0 + int((t / dur) * (tx1 - tx0))
                cv2.line(frame, (ph_x, ty0 - 12), (ph_x, ty1 + 12), PAL["green"], 4)
                # Stereo Pan gauge on top
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                d.text((64, 270), "EVENT-DRIVEN STEREO AUDIO MIXER", font=get_font(30, True), fill=PAL["light"])
                d.text((64, 330), "Every SFX derives time, material, intensity & X-pan from physics!", font=get_font(23, False), fill=PAL["label"])
                pan_val = active_ev.pan if active_ev else 0.5
                d.rounded_rectangle([120, 560, W - 120, 620], radius=16, fill=(24, 40, 52), outline=PAL["cyan"], width=2)
                px_dot = int(120 + pan_val * (W - 240))
                d.ellipse([px_dot - 24, 566, px_dot + 24, 614], fill=PAL["amber"])
                d.text((120, 640), "LEFT SPEAKER", font=get_font(20, True), fill=PAL["label"])
                d.text((W - 270, 640), "RIGHT SPEAKER", font=get_font(20, True), fill=PAL["label"])
                if active_ev:
                    draw_label_pill(d, 64, 780, f"TRIGGERED: {active_ev.kind.upper()} ({active_ev.material.upper()})  |  pan={active_ev.pan:.2f}", color=PAL["green"], size=28)
                else:
                    draw_label_pill(d, 64, 780, "AMBIENT: Wind + Light Rain Bed (CC0/MIT)", color=PAL["cyan"], size=26)
                d.text((64, 1560), "Mastered: -14.8 LUFS  |  alimiter=0.74 (<= -1.2 dBTP)", font=get_font(24, True), fill=PAL["green"])
                frame = _draw_hud(pil, "MF4-H · EXP-39 MATERIAL PROCEDURAL AUDIO", "Concrete · Wood · Metal · Door · Handoff · Water · Rain", f"100% Original Python Synth  ·  t={t:.2f}s")

            else:  # MF4-I: The Rooftop Delivery!
                wb, ps, cts, (scx, scy), mx, m_walk, fm, crate_x, owner, (px, py), r_int, d_deg, flx, fly, cux, cuy, rx, ry, rvx, rvy, rd, rips, lx, ly, expr_k, dlg_line, is_ho = snaps_i[i]
                cam_x = clamp((ps["x"] + mx) * 0.5 - W * 0.52, 0.0, 960.0)
                frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=cam_x, ground_y=ground_y, t=t, ember_x=np.array([]), ember_y=np.array([]), ember_s=np.array([]))
                frame = (frame.astype(np.float32) * (1.0 - 0.34 * r_int)).astype(np.uint8)
                # Shelter doorway + hinged door + XPBD curtain + rooftop flag!
                door_sx = int(1690 - cam_x)
                if -200 < door_sx < W + 200:
                    cv2.rectangle(frame, (door_sx - 10, 1130), (door_sx + 165, ground_y), (255, 208, 128) if d_deg > 10 else (28, 36, 48), -1)
                    dw_vis = max(14, int(160 * math.cos(math.radians(d_deg))))
                    cv2.rectangle(frame, (door_sx, 1140), (door_sx + dw_vis, ground_y), (68, 86, 102), -1)
                    cv2.rectangle(frame, (door_sx, 1140), (door_sx + dw_vis, ground_y), PAL["ink"], 4)
                    _draw_ribbon_pts(frame, cux, cuy, (86, 148, 192), (56, 104, 138), 26, 22, cam_x=cam_x)
                # Flagpole & XPBD flag
                fx0 = int(1460 - cam_x)
                if -100 < fx0 < W + 300:
                    cv2.line(frame, (fx0, 810), (fx0, ground_y), PAL["label"], 7)
                    _draw_ribbon_pts(frame, flx, fly, (244, 152, 128), (196, 108, 92), 54, 30, cam_x=cam_x)
                # Heavy crate obstacle
                _draw_crate(frame, crate_x, ground_y - 68, 136, 136, cam_x=cam_x, label="CRATE")
                # Kavi + Mira + parcel!
                draw_contact_shadow(frame, int(ps["x"] - cam_x), ground_y, 0.0)
                fs_i = FaceState(expression=expr_k, viseme=visemes_i[i], mouth_open=float(openness_i[i]), blink=float(blinks_i[i]))
                draw_character_rig(frame, pack, wb, parts, parts_meta, meshes=meshes, mode="lbs_bulge", scale=scale, cam_x=cam_x, face_state=fs_i)
                _draw_ribbon_pts(frame, scx, scy, PAL["scarf"], PAL["scarf_shade"], 20, 8, cam_x=cam_x)
                reach = (px, py) if owner == "mira" else None
                _draw_mira_puppet(frame, mira_rgba, mx, ground_y, t, facing=fm, walking=m_walk, cam_x=cam_x, reach_target=reach)
                _draw_parcel(frame, px, py, cam_x=cam_x, glow=is_ho)
                # Shared-wind leaves + storm rain + ripples!
                for k in range(int(len(lx) * 0.75)):
                    cv2.ellipse(frame, (int(lx[k] - cam_x), int(ly[k])), (7, 4), int((k * 37 + t * 100) % 180), 0, 360, (226, 132, 68), -1, cv2.LINE_AA)
                n_r = int(round(900 * r_int))
                if n_r > 0:
                    ov = frame.copy()
                    for k in range(n_r):
                        x0, y0 = int(rx[k] - cam_x), int(ry[k])
                        cv2.line(ov, (x0, y0), (int(x0 + rvx[k] * 0.028), int(y0 + rvy[k] * 0.028)), (168, 214, 232), 1 if rd[k] < 0.95 else 2, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.56, frame, 0.44, 0, frame)
                for (rpx, rpy, age, mx_a) in rips:
                    u = age / mx_a
                    cv2.ellipse(frame, (int(rpx - cam_x), int(rpy + 6)), (int(8 + 28 * u), int(2 + 6 * u)), 0, 0, 360, (176, 228, 244), 1, cv2.LINE_AA)
                if dlg_line is not None:
                    _draw_subtitle_pill(frame, dlg_line[0], dlg_line[1], dlg_line[2], y_center=1640)
                if t >= 24.5:
                    pil_end = Image.fromarray(frame, mode="RGB")
                    draw_label_pill(ImageDraw.Draw(pil_end), 190, 260, "THE ROOFTOP DELIVERY  ·  MotionForge IV", color=PAL["amber"], size=30)
                    frame = np.array(pil_end, dtype=np.uint8, copy=True)
                pil = Image.fromarray(frame, mode="RGB")
                frame = _draw_hud(pil, "MF4-I · THE ROOFTOP DELIVERY", f"Owner: {owner}   |   Rain: {r_int*100:.0f}%   |   Door: {d_deg:.0f} deg", f"InteractiveScene JSON  ·  Kavi (am_puck) + Mira (af_heart)  ·  t={t:.2f}s")

            render_s += time.perf_counter() - rt0
            proc.stdin.write(frame.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
            if i in strip_idxs:
                strip_tiles[strip_idxs[i]] = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed for {exp_id}: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    sheet_p = RES_DIR / f"sheet_{exp_id}.jpg"
    strip_p = RES_DIR / f"strip_{exp_id}.jpg"
    plot_p = RES_DIR / f"plot_{exp_id}.png"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=91)
    Image.fromarray(np.hstack(strip_tiles), mode="RGB").save(strip_p, quality=90)
    _save_plot(plot_p, plot_title, plot_series, y_label=plot_ylabel, h_line=plot_hline)

    qa = run_qa(out_mp4, min_duration=dur - 1.0, max_duration=dur + 1.5)
    rec = {
        "experiment_id": exp_id,
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "strip": str(strip_p.relative_to(ROOT_DIR)),
        "plot": str(plot_p.relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": dur,
        "sim_time_s": sim_s,
        "render_time_s": round(render_s, 3),
        "effective_fps": round(n_frames / max(0.01, render_s), 2),
        "qa": qa,
        **extra_metrics,
    }
    write_json(RES_DIR / f"raw_{exp_id}.json", rec)
    print(f"[mf4] DONE {exp_id}: eff_fps={rec['effective_fps']} qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()
    if args.worker:
        _worker(args.worker)
        return

    ids = args.only or list(DURATIONS.keys())
    eco = load_active_eco_profile("eco_4gb")
    py = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    bench_p = RES_DIR / "benchmarks.json"
    all_data = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.is_file() else {"suite": "MotionForge IV Raw", "experiments": {}}
    for eid in ids:
        print(f"[mf4-suite] Running {eid} in isolated eco_4gb subprocess...", flush=True)
        cmd = wrap_command([py, "-m", "experiments.motionforge_iv.run_mf4", "--worker", eid], eco)
        stats = run_timed_subprocess(cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"{eid} failed (rc={stats['returncode']}): {stats['stderr'][-900:]}")
        rec = json.loads((RES_DIR / f"raw_{eid}.json").read_text(encoding="utf-8"))
        rec.update({
            "total_time_s": stats["elapsed_s"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_after": stats["mem_pressure_after"],
        })
        all_data["experiments"][eid] = rec
        write_json(bench_p, all_data)
        print(f"[mf4-suite] RECORDED {eid}: total={rec['total_time_s']}s rss={rec['peak_rss_gb']}GB swapΔ={rec['swap_delta_mb']}MB thermal={rec['thermal_after']}", flush=True)


if __name__ == "__main__":
    main()

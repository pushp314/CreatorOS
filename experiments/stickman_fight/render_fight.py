"""Stickman Fight Renderer — Local FLUX.2 Klein 4B Arena & Keyframe + 2-Bone IK Fight Choreography.

Outputs:
  - `experiments/stickman_fight/videos/STICKMAN-FIGHT-RAW.mp4` (`1080x1920`, `30 FPS`, `15.0s`, BT.709)
  - `experiments/stickman_fight/results/thumbnail.jpg` (`1080x1920`)
  - `experiments/stickman_fight/results/sheet_fight.jpg` (12-tile contact sheet)
  - `experiments/stickman_fight/results/fight_qa.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from experiments.motionforge_ii.compositor import get_font
from experiments.motionforge_ii.rig_core import Vec2, clamp, ease_in_out_cubic, lerp, solve_two_bone_ik
FIGHT_DUR_S = 15.0

SF_DIR = Path(__file__).resolve().parent
ASSET_DIR = SF_DIR / "assets"
AUD_DIR = SF_DIR / "audio"
VID_DIR = SF_DIR / "videos"
RES_DIR = SF_DIR / "results"
W, H, FPS = 1080, 1920, 30
GROUND_Y = 1480.0

C_CYAN = (71, 245, 212)
C_CYAN_CORE = (228, 255, 250)
C_CRIM = (255, 61, 94)
C_AMBER = (255, 194, 82)
C_CRIM_CORE = (255, 232, 224)
C_INK = (10, 12, 18)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


@dataclass
class FighterPose:
    hip: Vec2
    facing: int = 1                # +1 right, -1 left
    torso_deg: float = 0.0         # forward lean (+ = lean toward facing)
    head_deg: float = 0.0
    lf_tgt: Vec2 = (0.0, 0.0)      # world foot targets
    rf_tgt: Vec2 = (0.0, 0.0)
    lh_tgt: Vec2 = (0.0, 0.0)      # world hand targets
    rh_tgt: Vec2 = (0.0, 0.0)
    weapon_ang_deg: float = 0.0    # world angle of bo-staff / katana
    weapon_active: bool = True
    eye_flare: float = 0.0
    smear_arc: Tuple[float, float, float] | None = None  # (start_deg, end_deg, alpha)


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    col: Tuple[int, int, int]
    kind: str = "spark"  # "spark" | "dust" | "rock"


def _add_glow_circle(img: np.ndarray, cx: int, cy: int, rad: int, col: Tuple[int, int, int], alpha: float) -> None:
    if alpha <= 0.01 or rad < 4:
        return
    x0, y0 = max(0, cx - rad), max(0, cy - rad)
    x1, y1 = min(W, cx + rad), min(H, cy + rad)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / float(rad * rad)
    mask = np.clip(1.0 - d2, 0.0, 1.0) ** 2.2 * alpha
    sub = img[y0:y1, x0:x1].astype(np.float32)
    sub += mask[..., None] * np.array(col, dtype=np.float32)
    img[y0:y1, x0:x1] = np.clip(sub, 0, 255).astype(np.uint8)


def _solve_fighter_joints(p: FighterPose, *, scale: float = 1.0) -> dict:
    torso_len = 112.0 * scale
    thigh, shin = 76.0 * scale, 78.0 * scale
    ua, la = 62.0 * scale, 60.0 * scale
    t_rad = math.radians(-90.0 + p.torso_deg * p.facing)
    sh = (p.hip[0] + math.cos(t_rad) * torso_len, p.hip[1] + math.sin(t_rad) * torso_len)
    hd = (sh[0] + math.cos(t_rad + math.radians(p.head_deg * p.facing)) * 34.0 * scale, sh[1] + math.sin(t_rad + math.radians(p.head_deg * p.facing)) * 34.0 * scale)

    def _ik_limb(root: Vec2, tgt: Vec2, l1: float, l2: float, bsign: int):
        u_w, l_loc, mid, _ = solve_two_bone_ik(root, tgt, l1, l2, bend_sign=bsign, min_elbow_deg=4.0, max_elbow_deg=155.0)
        end_rad = math.radians(u_w + l_loc)
        end = (mid[0] + math.cos(end_rad) * l2, mid[1] + math.sin(end_rad) * l2)
        return mid, end

    lk, lf = _ik_limb(p.hip, p.lf_tgt, thigh, shin, p.facing)
    rk, rf = _ik_limb(p.hip, p.rf_tgt, thigh, shin, p.facing)
    le, lh = _ik_limb(sh, p.lh_tgt, ua, la, -p.facing)
    re, rh = _ik_limb(sh, p.rh_tgt, ua, la, -p.facing)
    return {"hip": p.hip, "sh": sh, "hd": hd, "lk": lk, "lf": lf, "rk": rk, "rf": rf, "le": le, "lh": lh, "re": re, "rh": rh}


def _draw_ribbon_trail(img: np.ndarray, anchor: Vec2, t_s: float, facing: int, col: Tuple[int, int, int], *, wind: float = -1.0, length: float = 115.0, width: int = 12) -> None:
    pts = []
    for k in range(9):
        u = k / 8.0
        px = anchor[0] + wind * facing * length * u
        py = anchor[1] + math.sin(t_s * 14.0 - u * 4.8) * (24.0 * u) + 18.0 * u * u
        pts.append((int(px), int(py)))
    for k in range(8):
        th = max(2, int(width * (1.0 - k / 9.5)))
        cv2.line(img, pts[k], pts[k + 1], col, th, cv2.LINE_AA)


def _draw_stickman(
    img: np.ndarray,
    p: FighterPose,
    col_aura: Tuple[int, int, int],
    col_core: Tuple[int, int, int],
    weapon: str,  # "staff" | "katana"
    t_s: float,
    *,
    alpha: float = 1.0,
    scale: float = 1.0,
    is_ghost: bool = False,
) -> dict:
    j = _solve_fighter_joints(p, scale=scale)
    layer = img.copy() if (alpha < 0.99 or is_ghost) else img

    def _pt(v: Vec2) -> Tuple[int, int]:
        return (int(round(v[0])), int(round(v[1])))

    def _bone(a: Vec2, b: Vec2, w: int) -> None:
        if is_ghost:
            cv2.line(layer, _pt(a), _pt(b), col_aura, w + 4, cv2.LINE_AA)
            return
        # Crisp neon aura outline -> sleek obsidian anime stickman body!
        cv2.line(layer, _pt(a), _pt(b), col_aura, w + 9, cv2.LINE_AA)
        cv2.line(layer, _pt(a), _pt(b), C_INK, w, cv2.LINE_AA)

    # Flowing headband / scarf behind head & shoulders
    if not is_ghost:
        _draw_ribbon_trail(layer, (j["hd"][0] - p.facing * 12 * scale, j["hd"][1] - 4 * scale), t_s, p.facing, col_aura, length=128 * scale if weapon == "staff" else 148 * scale, width=10 if weapon == "staff" else 16)
        if weapon == "staff":
            _draw_ribbon_trail(layer, (j["hd"][0] - p.facing * 12 * scale, j["hd"][1] + 5 * scale), t_s + 0.9, p.facing, col_core, length=92 * scale, width=7)

    # Ground contact shadow
    if not is_ghost:
        sh_f = math.exp(-max(0.0, GROUND_Y - p.hip[1] - 140 * scale) / 280.0)
        cv2.ellipse(layer, (int(p.hip[0]), int(GROUND_Y + 6)), (int(66 * scale * sh_f + 12), int(14 * scale * sh_f + 3)), 0.0, 0, 360, (6, 8, 14), -1, cv2.LINE_AA)

    # Back leg & arm
    _bone(j["hip"], j["lk"], int(17 * scale)); _bone(j["lk"], j["lf"], int(15 * scale))
    _bone(j["sh"], j["le"], int(15 * scale)); _bone(j["le"], j["lh"], int(13 * scale))
    # Spine + Head
    _bone(j["hip"], j["sh"], int(20 * scale))
    hr = int(28 * scale)
    if is_ghost:
        cv2.circle(layer, _pt(j["hd"]), hr + 2, col_aura, -1, cv2.LINE_AA)
    else:
        cv2.circle(layer, _pt(j["hd"]), hr + 5, col_aura, -1, cv2.LINE_AA)
        cv2.circle(layer, _pt(j["hd"]), hr, C_INK, -1, cv2.LINE_AA)
        # Sharp glowing anime eye slit!
        ex = int(j["hd"][0] + p.facing * 12 * scale)
        ey = int(j["hd"][1] - 2 * scale)
        cv2.ellipse(layer, (ex, ey), (int(9 * scale), int(4 * scale + p.eye_flare * 2)), p.facing * -14.0, 0, 360, col_core, -1, cv2.LINE_AA)
        if p.eye_flare > 0.25:
            _add_glow_circle(layer, ex, ey, int(44 * scale * p.eye_flare), col_aura, 0.55 * p.eye_flare)

    # Front leg & arm
    _bone(j["hip"], j["rk"], int(18 * scale)); _bone(j["rk"], j["rf"], int(16 * scale))
    _bone(j["sh"], j["re"], int(16 * scale)); _bone(j["re"], j["rh"], int(14 * scale))

    # Weapon: Cyan Energy Bo-Staff OR Crimson Katana!
    if p.weapon_active and not is_ghost:
        wr = math.radians(p.weapon_ang_deg)
        hand = j["rh"]
        if weapon == "staff":
            a = (hand[0] - math.cos(wr) * 108 * scale, hand[1] - math.sin(wr) * 108 * scale)
            b = (hand[0] + math.cos(wr) * 128 * scale, hand[1] + math.sin(wr) * 128 * scale)
            cv2.line(layer, _pt(a), _pt(b), col_aura, int(18 * scale), cv2.LINE_AA)
            cv2.line(layer, _pt(a), _pt(b), col_core, int(7 * scale), cv2.LINE_AA)
        else:
            hilt = (hand[0] - math.cos(wr) * 32 * scale, hand[1] - math.sin(wr) * 32 * scale)
            tip = (hand[0] + math.cos(wr) * 172 * scale, hand[1] + math.sin(wr) * 172 * scale)
            cv2.line(layer, _pt(hilt), _pt(hand), (42, 46, 56), int(10 * scale), cv2.LINE_AA)
            cv2.line(layer, _pt(hand), _pt(tip), col_aura, int(16 * scale), cv2.LINE_AA)
            cv2.line(layer, _pt(hand), _pt(tip), col_core, int(6 * scale), cv2.LINE_AA)
        # Anime curved slash/strike smear crescent!
        if p.smear_arc is not None:
            s0, s1, sa = p.smear_arc
            ov = layer.copy()
            cv2.ellipse(ov, _pt(hand), (int(175 * scale), int(145 * scale)), 0.0, s0, s1, col_aura, int(34 * scale), cv2.LINE_AA)
            cv2.ellipse(ov, _pt(hand), (int(175 * scale), int(145 * scale)), 0.0, s0 + 8, s1 - 8, col_core, int(12 * scale), cv2.LINE_AA)
            cv2.addWeighted(ov, sa, layer, 1.0 - sa, 0.0, layer)

    if alpha < 0.99 or is_ghost:
        cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0.0, img)
    return j


def _stance(x: float, y: float, facing: int, *, crouch: float = 0.0, lean: float = 8.0, w_ang: float = -25.0, eye: float = 0.0) -> FighterPose:
    hip_y = y - 138.0 + crouch * 34.0
    return FighterPose(
        hip=(x, hip_y), facing=facing, torso_deg=lean + crouch * 14.0, head_deg=-lean * 0.4,
        lf_tgt=(x - 52 * facing, GROUND_Y), rf_tgt=(x + 56 * facing, GROUND_Y),
        lh_tgt=(x + 48 * facing, hip_y - 72.0 + crouch * 14.0),
        rh_tgt=(x - 24 * facing, hip_y - 54.0),
        weapon_ang_deg=w_ang if facing > 0 else (180.0 - w_ang), eye_flare=eye,
    )


def _run_pose(x: float, ph: float, facing: int, *, lean: float = 28.0, w_ang: float = -150.0) -> FighterPose:
    bob = abs(math.sin(ph)) * 18.0
    hip_y = GROUND_Y - 128.0 - bob
    return FighterPose(
        hip=(x, hip_y), facing=facing, torso_deg=lean, head_deg=-14.0,
        lf_tgt=(x + math.sin(ph) * 86 * facing, GROUND_Y - max(0.0, -math.cos(ph)) * 46),
        rf_tgt=(x + math.sin(ph + math.pi) * 86 * facing, GROUND_Y - max(0.0, -math.cos(ph + math.pi)) * 46),
        lh_tgt=(x + math.sin(ph + math.pi) * 62 * facing, hip_y - 56),
        rh_tgt=(x + math.sin(ph) * 58 * facing, hip_y - 48),
        weapon_ang_deg=w_ang if facing > 0 else (180.0 - w_ang), eye_flare=0.75,
    )


def _eval_choreography(t: float) -> Tuple[FighterPose, FighterPose, float, float, int, Vec2 | None, bool]:
    """Return `(cyan, crimson, cam_zoom, shake, impact_mode, spark_xy, show_keyframe)`."""
    # impact_mode: 0=none, 1=white flash, 2=B&W manga impact frame!
    cam_zoom = 1.0
    shake = 0.0
    imp = 0
    spark = None
    show_kf = False

    if t < 1.45:
        # BEAT 1: Dramatic standoff -> Cyan ignites eyes -> both drop into anticipation crouch!
        crouch = ease_in_out_cubic(clamp((t - 0.85) / 0.55, 0.0, 1.0))
        cy = _stance(260, GROUND_Y, 1, crouch=crouch, lean=10, w_ang=-32, eye=clamp((t - 0.40) / 0.4, 0.0, 1.0))
        cr = _stance(820, GROUND_Y, -1, crouch=crouch, lean=12, w_ang=28, eye=clamp((t - 0.65) / 0.4, 0.0, 1.0))
        cam_zoom = 1.0 + 0.08 * ease_in_out_cubic(t / 1.45)

    elif t < 2.35:
        # BEAT 2a: Cyan blitz dash -> leaping flying side kick!
        u = (t - 1.45) / 0.90
        cx = lerp(260, 625, ease_in_out_cubic(min(1.0, u / 0.72)))
        cy = _run_pose(cx, t * 18.0, 1, lean=32)
        if u > 0.62:
            ku = (u - 0.62) / 0.38
            hip_y = GROUND_Y - 135.0 - math.sin(ku * math.pi) * 155.0
            cy = FighterPose(
                hip=(cx + ku * 55, hip_y), facing=1, torso_deg=-26, head_deg=18,
                lf_tgt=(cx - 18, hip_y + 72), rf_tgt=(cx + 158, hip_y - 12),
                lh_tgt=(cx - 56, hip_y - 42), rh_tgt=(cx + 35, hip_y - 84),
                weapon_ang_deg=-12, eye_flare=1.0, smear_arc=(-45, 30, 0.62),
            )
        cr = _stance(790, GROUND_Y, -1, crouch=0.35, lean=-6, w_ang=-80, eye=0.9)
        if u > 0.72:
            cr.rh_tgt = (735, GROUND_Y - 195); cr.weapon_ang_deg = 95

    elif t < 2.52:
        # HIT-STOP #1: Cyan kick meets Crimson blade block! 2f B&W manga impact!
        cy = FighterPose(
            hip=(640, GROUND_Y - 210), facing=1, torso_deg=-24, head_deg=16,
            lf_tgt=(590, GROUND_Y - 132), rf_tgt=(742, GROUND_Y - 204),
            lh_tgt=(565, GROUND_Y - 245), rh_tgt=(655, GROUND_Y - 285),
            weapon_ang_deg=-18, eye_flare=1.0,
        )
        cr = FighterPose(
            hip=(795, GROUND_Y - 122), facing=-1, torso_deg=-12, head_deg=10,
            lf_tgt=(848, GROUND_Y), rf_tgt=(736, GROUND_Y),
            lh_tgt=(752, GROUND_Y - 205), rh_tgt=(742, GROUND_Y - 212),
            weapon_ang_deg=92, eye_flare=1.0,
        )
        spark = (745, GROUND_Y - 205)
        shake = 22.0
        imp = 2 if (2.35 <= t < 2.42) else 1
        cam_zoom = 1.16

    elif t < 4.25:
        # BEAT 2b: Crimson counter slash -> Cyan backflip arc overhead!
        u = (t - 2.52) / 1.73
        cr_x = lerp(795, 580, ease_in_out_cubic(min(1.0, u / 0.55)))
        sl_u = clamp((t - 3.05) / 0.48, 0.0, 1.0)
        cr = _stance(cr_x, GROUND_Y, -1, crouch=0.35, lean=22 if sl_u > 0.2 else 6, w_ang=-60 + 185 * sl_u, eye=0.9)
        if 0.1 < sl_u < 0.85:
            cr.rh_tgt = (cr_x - 86, GROUND_Y - 190)
            cr.smear_arc = (130, 295, 0.82)
            shake = 10.0 * math.sin(sl_u * math.pi)
        # Cyan parabolic backflip!
        cx = lerp(640, 285, ease_in_out_cubic(u))
        air_y = math.sin(clamp(u / 0.85, 0.0, 1.0) * math.pi) * 340.0
        rot = -u * 360.0 if u < 0.85 else 0.0
        hip_y = GROUND_Y - 140.0 - air_y
        cy = FighterPose(
            hip=(cx, hip_y), facing=1, torso_deg=rot * 0.25 if abs(rot) < 120 else -32,
            lf_tgt=(cx - 42, hip_y + 82), rf_tgt=(cx + 46, hip_y + 62),
            lh_tgt=(cx - 46, hip_y - 54), rh_tgt=(cx + 58, hip_y - 44),
            weapon_ang_deg=25 + rot * 0.5, eye_flare=0.9,
        )
        cam_zoom = 1.06

    elif t < 6.80:
        # BEAT 3: RAPID CLASHING FLURRY (6 alternating energy clashes in center!)
        u = (t - 4.25) / 2.55
        hit_k = int((t - 4.25) / 0.36)
        phase = ((t - 4.25) % 0.36) / 0.36
        cx = 470 + math.sin(t * 9.0) * 38
        crx = 610 - math.sin(t * 9.0) * 38
        cy = _stance(cx, GROUND_Y, 1, crouch=0.28 + 0.15 * math.sin(t * 22), lean=18, w_ang=-65 + 115 * phase if hit_k % 2 == 0 else 55 - 115 * phase, eye=1.0)
        cr = _stance(crx, GROUND_Y, -1, crouch=0.28 + 0.15 * math.cos(t * 22), lean=20, w_ang=65 - 115 * phase if hit_k % 2 == 0 else -55 + 115 * phase, eye=1.0)
        cy.rh_tgt = (cx + 76, GROUND_Y - 190 - math.sin(hit_k * 2.1) * 45)
        cr.rh_tgt = (crx - 76, GROUND_Y - 190 - math.sin(hit_k * 2.1) * 45)
        cy.smear_arc = (-70, 55, 0.55)
        cr.smear_arc = (125, 250, 0.55)
        if phase < 0.22:
            spark = ((cx + crx) * 0.5, GROUND_Y - 210 - math.sin(hit_k * 2.1) * 40)
            shake = 12.0
            imp = 1 if (phase < 0.08 and hit_k in (0, 2, 5)) else 0
        cam_zoom = 1.12 + 0.05 * math.sin(u * math.pi)

    elif t < 8.65:
        # BEAT 4: Crimson launches Cyan high -> Cyan slams down with arena shockwave!
        u = (t - 6.80) / 1.85
        if u < 0.74:
            au = u / 0.74
            arc = math.sin(au * math.pi) * 510.0
            cx = lerp(470, 310, au)
            hip_y = GROUND_Y - 140.0 - arc
            cy = FighterPose(
                hip=(cx, hip_y), facing=1, torso_deg=-32 if au < 0.5 else 34,
                lf_tgt=(cx - 35, hip_y + 92), rf_tgt=(cx + 42, hip_y + 72),
                lh_tgt=(cx - 50, hip_y - 68), rh_tgt=(cx + 62, hip_y - 52),
                weapon_ang_deg=70, eye_flare=1.0,
            )
            cr = _stance(680, GROUND_Y, -1, crouch=0.2, lean=-14 if au < 0.25 else 8, w_ang=-40, eye=0.95)
            if u < 0.14:
                spark = (510, GROUND_Y - 240); shake = 18.0; imp = 2 if u < 0.05 else 0
        else:
            su = (u - 0.74) / 0.26
            cy = _stance(310, GROUND_Y, 1, crouch=0.72 * (1.0 - su * 0.4), lean=28, w_ang=15, eye=1.0)
            cr = _stance(760, GROUND_Y, -1, crouch=0.25, lean=-8, w_ang=-22, eye=1.0)
            shake = 24.0 * (1.0 - su)
            spark = (310, GROUND_Y - 12) if su < 0.25 else None

    elif t < 10.52:
        # BEAT 5a: Ultimate Charge + dramatic cut to FLUX.2 Klein 4B `keyframe_clash.png`!
        u = (t - 8.65) / 1.87
        if 0.34 <= u <= 0.74:
            show_kf = True
            cy = _stance(210, GROUND_Y, 1, crouch=0.55, lean=20, w_ang=-45, eye=1.2)
            cr = _stance(870, GROUND_Y, -1, crouch=0.55, lean=20, w_ang=45, eye=1.2)
            cam_zoom = 1.04 + (u - 0.34) * 0.45
        elif u < 0.34:
            cy = _stance(230, GROUND_Y, 1, crouch=0.52, lean=22, w_ang=-55, eye=1.2)
            cr = _stance(850, GROUND_Y, -1, crouch=0.52, lean=22, w_ang=55, eye=1.2)
            cam_zoom = 1.05
        else:
            du = (u - 0.74) / 0.26
            cy = _run_pose(lerp(210, 505, du), t * 22.0, 1, lean=36, w_ang=-15)
            cr = _run_pose(lerp(870, 575, du), t * 22.0 + 1.4, -1, lean=36, w_ang=15)
            cam_zoom = 1.18

    elif t < 10.78:
        # ULTIMATE HIT-STOP (4-frame B&W lightning manga impact!)
        cy = FighterPose(
            hip=(492, GROUND_Y - 265), facing=1, torso_deg=32, head_deg=-18,
            lf_tgt=(405, GROUND_Y - 195), rf_tgt=(515, GROUND_Y - 178),
            lh_tgt=(445, GROUND_Y - 340), rh_tgt=(550, GROUND_Y - 315),
            weapon_ang_deg=-38, eye_flare=1.3, smear_arc=(-90, 40, 0.90),
        )
        cr = FighterPose(
            hip=(588, GROUND_Y - 265), facing=-1, torso_deg=32, head_deg=-18,
            lf_tgt=(675, GROUND_Y - 195), rf_tgt=(565, GROUND_Y - 178),
            lh_tgt=(635, GROUND_Y - 340), rh_tgt=(530, GROUND_Y - 315),
            weapon_ang_deg=218, eye_flare=1.3, smear_arc=(140, 270, 0.90),
        )
        spark = (540, GROUND_Y - 295)
        shake = 32.0
        imp = 2 if (10.52 <= t < 10.66) else 1
        cam_zoom = 1.24

    else:
        # BEAT 6: Skid separation -> kneel -> glowing eyes locked -> title sting!
        u = clamp((t - 10.78) / 1.15, 0.0, 1.0)
        eu = 1.0 - (1.0 - u) ** 3
        cy = _stance(lerp(485, 225, eu), GROUND_Y, 1, crouch=0.58 * (1.0 - 0.35 * eu), lean=16, w_ang=-28, eye=1.0)
        cr = _stance(lerp(595, 855, eu), GROUND_Y, -1, crouch=0.58 * (1.0 - 0.35 * eu), lean=16, w_ang=28, eye=1.0)
        shake = 12.0 * (1.0 - u)
        cam_zoom = lerp(1.18, 1.0, eu)

    return cy, cr, cam_zoom, shake, imp, spark, show_kf


def _spawn_burst(parts: List[Particle], x: float, y: float, rng: np.random.Generator, col: Tuple[int, int, int], count: int = 24, speed: float = 680.0, kind: str = "spark") -> None:
    for _ in range(count):
        ang = float(rng.uniform(0, math.tau))
        sp = float(rng.uniform(speed * 0.35, speed))
        if kind == "dust":
            ang = float(rng.uniform(-math.pi * 0.92, -math.pi * 0.08))
            sp *= 0.45
        parts.append(Particle(x, y, math.cos(ang) * sp, math.sin(ang) * sp, 0.0, float(rng.uniform(0.28, 0.72)), float(rng.uniform(3, 9 if kind == "spark" else 18)), col, kind))


def _load_cover_rgb(path: Path) -> np.ndarray:
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    arena_base = _load_cover_rgb(ASSET_DIR / "arena_bg.png")
    kf_clash = _load_cover_rgb(ASSET_DIR / "keyframe_clash.png")
    # Darken arena slightly so neon stickmen pop brilliantly!
    arena_dark = np.clip(arena_base.astype(np.float32) * 0.68, 0, 255).astype(np.uint8)

    out_mp4 = VID_DIR / "STICKMAN-FIGHT-RAW.mp4"
    aud_m4a = AUD_DIR / "fight_master.m4a"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(aud_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "7500k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    rng = np.random.default_rng(777)
    parts: List[Particle] = []
    cyan_hist: List[FighterPose] = []
    crim_hist: List[FighterPose] = []
    shockwaves: List[List[float]] = []  # [x, y, radius, max_r, col_idx]
    n_frames = int(round(FIGHT_DUR_S * FPS))
    tile_idxs = {int(ts * FPS) for ts in (0.7, 2.0, 2.38, 3.25, 4.9, 6.2, 7.25, 8.25, 9.65, 10.58, 11.4, 13.6)}
    tiles: List[np.ndarray] = []
    t0 = time.perf_counter()
    f_big, f_sm = get_font(78, True), get_font(28, True)
    prev_imp = 0

    try:
        for i in range(n_frames):
            t = i / float(FPS)
            dt = 1.0 / FPS
            cy, cr, cam_zoom, shake, imp, spark, show_kf = _eval_choreography(t)

            if show_kf:
                fr = kf_clash.copy()
                # Subtle energy pulse lines around the real FLUX.2 Klein 4B keyframe!
                ov = fr.copy()
                for _ in range(28):
                    a = float(rng.uniform(0, math.tau))
                    r0, r1 = float(rng.uniform(220, 380)), float(rng.uniform(760, 1250))
                    cv2.line(ov, (int(W / 2 + math.cos(a) * r0), int(H / 2 + math.sin(a) * r0)), (int(W / 2 + math.cos(a) * r1), int(H / 2 + math.sin(a) * r1)), (255, 255, 255), int(rng.integers(2, 6)), cv2.LINE_AA)
                cv2.addWeighted(ov, 0.35, fr, 0.65, 0.0, fr)
            else:
                fr = arena_dark.copy()
                # Subtle arena drifting embers
                for k in range(24):
                    ex = int((k * 97 + t * 55 + math.sin(t * 2 + k) * 35) % W)
                    ey = int((k * 163 - t * 65) % (GROUND_Y + 40))
                    cv2.circle(fr, (ex, ey), 3, C_AMBER if k % 2 == 0 else C_CYAN, -1, cv2.LINE_AA)

                # Energy charge convergence before ultimate clash!
                if 8.65 <= t < 9.30:
                    _add_glow_circle(fr, int(cy.hip[0]), int(cy.hip[1] - 40), 170, C_CYAN, 0.42)
                    _add_glow_circle(fr, int(cr.hip[0]), int(cr.hip[1] - 40), 170, C_CRIM, 0.42)

                # Ghost afterimages during fast motion!
                for k, gp in enumerate(cyan_hist[-3:]):
                    _draw_stickman(fr, gp, C_CYAN, C_CYAN_CORE, "staff", t, alpha=0.14 + 0.08 * k, is_ghost=True)
                for k, gp in enumerate(crim_hist[-3:]):
                    _draw_stickman(fr, gp, C_CRIM, C_CRIM_CORE, "katana", t, alpha=0.14 + 0.08 * k, is_ghost=True)

                _draw_stickman(fr, cy, C_CYAN, C_CYAN_CORE, "staff", t)
                _draw_stickman(fr, cr, C_CRIM, C_CRIM_CORE, "katana", t)

                # Spawn bursts on clashes/slams/skid!
                if spark is not None and (prev_imp == 0 or i % 2 == 0):
                    _spawn_burst(parts, spark[0], spark[1], rng, C_AMBER if i % 2 == 0 else C_CYAN, count=26, speed=880.0)
                    shockwaves.append([spark[0], spark[1], 32.0, 520.0 if t > 10.0 else 280.0, 0 if t > 10.0 else 1])
                if 10.80 <= t <= 11.75 and i % 2 == 0:
                    _spawn_burst(parts, cy.hip[0], GROUND_Y, rng, (186, 178, 170), count=5, speed=260.0, kind="dust")
                    _spawn_burst(parts, cr.hip[0], GROUND_Y, rng, (186, 178, 170), count=5, speed=260.0, kind="dust")

                # Update & draw shockwaves
                nxt_sw = []
                for sx, sy, sr, mr, ci in shockwaves:
                    sr += (mr - sr) * 0.24 + 14.0
                    if sr < mr:
                        col = (255, 248, 232) if ci == 0 else C_AMBER
                        cv2.circle(fr, (int(sx), int(sy)), int(sr), col, max(2, int(10 * (1.0 - sr / mr))), cv2.LINE_AA)
                        nxt_sw.append([sx, sy, sr, mr, ci])
                shockwaves = nxt_sw

                # Update & draw particles
                nxt_p = []
                for pt in parts:
                    pt.life += dt
                    if pt.life >= pt.max_life:
                        continue
                    pt.x += pt.vx * dt
                    pt.y += pt.vy * dt
                    pt.vy += (920.0 if pt.kind == "spark" else -90.0) * dt
                    pt.vx *= 0.94
                    al = 1.0 - pt.life / pt.max_life
                    if pt.kind == "spark":
                        cv2.line(fr, (int(pt.x), int(pt.y)), (int(pt.x - pt.vx * 0.025), int(pt.y - pt.vy * 0.025)), pt.col, max(2, int(pt.size * al)), cv2.LINE_AA)
                    else:
                        cv2.circle(fr, (int(pt.x), int(pt.y)), max(2, int(pt.size * (0.6 + 0.8 * (1 - al)))), pt.col, -1, cv2.LINE_AA)
                    nxt_p.append(pt)
                parts = nxt_p

            cyan_hist.append(cy)
            crim_hist.append(cr)
            prev_imp = imp

            # Impact flashes & B&W manga hit-stop frame!
            if imp == 2:
                gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
                bw = np.where(gray > 95, 255, 0).astype(np.uint8)
                fr = np.stack([bw, bw, bw], axis=2)
                if spark is not None:
                    for k in range(18):
                        a = k * (math.tau / 18.0) + (t * 3.0)
                        cv2.line(fr, (int(spark[0] + math.cos(a) * 60), int(spark[1] + math.sin(a) * 60)), (int(spark[0] + math.cos(a) * 760), int(spark[1] + math.sin(a) * 760)), (255, 255, 255) if k % 2 == 0 else (0, 0, 0), 7, cv2.LINE_AA)
            elif imp == 1:
                fr = np.clip(fr.astype(np.float32) * 0.45 + 165.0, 0, 255).astype(np.uint8)

            # Dynamic camera zoom + impact shake
            if cam_zoom > 1.005 or shake > 0.5:
                zw, zh = int(W / cam_zoom), int(H / cam_zoom)
                cx_c = W // 2 + (int(rng.uniform(-shake, shake)) if shake > 0.5 else 0)
                cy_c = int(H * 0.54) + (int(rng.uniform(-shake, shake)) if shake > 0.5 else 0)
                x0 = int(clamp(cx_c - zw // 2, 0, W - zw))
                y0 = int(clamp(cy_c - zh // 2, 0, H - zh))
                fr = cv2.resize(fr[y0 : y0 + zh, x0 : x0 + zw], (W, H), interpolation=cv2.INTER_LINEAR)

            # Minimal cinematic letterbox bars
            fr[:92, :] = C_INK
            fr[H - 92 :, :] = C_INK

            # Clean final title sting (12.85..15.0s)
            if t >= 12.85:
                u = clamp((t - 12.85) / 0.35, 0.0, 1.0)
                ov = fr.copy()
                ov[:, :] = (8, 10, 16)
                cv2.addWeighted(ov, 0.52 * u, fr, 1.0 - 0.52 * u, 0.0, fr)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                d.text((W // 2 - 220, 440), "KAZE", font=f_big, fill=C_CYAN, anchor="mm")
                d.text((W // 2, 440), "VS", font=f_sm, fill=(245, 248, 252), anchor="mm")
                d.text((W // 2 + 220, 440), "KIRA", font=f_big, fill=C_CRIM, anchor="mm")
                d.text((W // 2, 520), "FLUX.2 KLEIN 4B  ·  2-BONE IK  ·  CREATOROS", font=get_font(24, True), fill=C_AMBER, anchor="mm")
                fr = np.array(pil, dtype=np.uint8, copy=True)

            proc.stdin.write(fr.tobytes())
            if i in tile_idxs:
                tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait(timeout=180) != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err[-400:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    while len(tiles) < 12:
        tiles.append(tiles[-1])
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8]), np.hstack(tiles[8:12])]), mode="RGB").save(RES_DIR / "sheet_fight.jpg", quality=92)

    # High-contrast thumbnail from FLUX.2 keyframe_clash.png!
    th_im = kf_clash.copy()
    tf = np.linspace(0.84, 0.0, 340, dtype=np.float32)[:, None, None]
    th_im[:340] = np.clip(th_im[:340].astype(np.float32) * (1.0 - tf) + np.array([6, 8, 14], dtype=np.float32) * tf, 0, 255).astype(np.uint8)
    tp = Image.fromarray(th_im)
    td = ImageDraw.Draw(tp)
    td.text((W // 2, 118), "KAZE  VS  KIRA", font=get_font(86, True), fill=(255, 250, 245), anchor="mm")
    td.text((W // 2, 200), "STICKMAN CLASH · FLUX.2 + 2-BONE IK", font=get_font(30, True), fill=C_AMBER, anchor="mm")
    tp.save(RES_DIR / "thumbnail.jpg", quality=94)

    qa = run_qa(out_mp4, min_duration=12.0, max_duration=18.0)
    rec = {
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "thumbnail": str((RES_DIR / "thumbnail.jpg").relative_to(ROOT_DIR)),
        "sheet": str((RES_DIR / "sheet_fight.jpg").relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": qa["format_duration_s"],
        "render_time_s": ren_s,
        "qa": qa,
    }
    (RES_DIR / "fight_qa.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[fight-ren] DONE dur={qa['format_duration_s']}s size={rec['file_size_bytes']/1e6:.2f}MB ren={ren_s:.1f}s qa={qa['passed']} lufs={qa['integrated_lufs']} tp={qa['true_peak_dbfs']}", flush=True)


if __name__ == "__main__":
    main()

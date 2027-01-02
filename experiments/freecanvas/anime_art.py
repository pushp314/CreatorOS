"""Luminous Ukiyo-Noir — Custom Procedural 2D Anime Rendering Engine (`anime_art.py`).

100% original procedural graphic-anime style (inspired by ink-wash woodblock aesthetics,
bold angular cel-shading, dynamic rim lighting, and kinetic manga impact frames).
Pure NumPy + OpenCV + Pillow — zero external assets, zero copyright risk, 1080x1920 @ 30 FPS.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

RGB = Tuple[int, int, int]

# Signature Palette: Midnight Himalayan Ukiyo-Noir
C_INK = (7, 10, 18)
C_SKY_TOP = (8, 13, 26)
C_SKY_MID = (18, 30, 52)
C_SKY_HOR = (34, 62, 86)
C_JADE = (71, 245, 212)       # Rhea's spirit lantern
C_JADE_DIM = (28, 128, 118)
C_CRIMSON = (242, 48, 84)     # Echo / danger / Rhea's scarf
C_CRIMSON_DARK = (128, 22, 42)
C_AMBER = (255, 192, 88)      # Dev's kintsugi gold & warm rim
C_SILVER = (224, 236, 246)    # Dev's mask & umbrella-blade
C_SKIN = (248, 224, 206)
C_SKIN_SHADE = (206, 174, 168)
C_RHEA_COAT = (24, 34, 52)
C_RHEA_HAIR = (18, 22, 34)
C_DEV_CLOAK = (14, 18, 28)
C_BRONZE = (72, 96, 94)
C_BRONZE_HI = (118, 152, 146)
C_STONE = (26, 36, 50)
C_STONE_HI = (52, 68, 88)


def solve_2bone_ik(ax: float, ay: float, tx: float, ty: float, l1: float, l2: float, bend_sign: int = 1) -> Tuple[float, float, float, float]:
    """Analytical two-bone IK solver returning `(joint_x, joint_y, end_x, end_y)`."""
    dx, dy = tx - ax, ty - ay
    d = max(1e-3, math.hypot(dx, dy))
    d_cl = min(d, l1 + l2 - 0.5)
    d_cl = max(d_cl, abs(l1 - l2) + 0.5)
    base = math.atan2(dy, dx)
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d_cl * d_cl - l2 * l2) / (2.0 * l1 * d_cl)))
    ang = base + bend_sign * math.acos(cos_a)
    jx = ax + math.cos(ang) * l1
    jy = ay + math.sin(ang) * l1
    ex = ax + (dx / d) * d_cl
    ey = ay + (dy / d) * d_cl
    return jx, jy, ex, ey


def add_glow(img: np.ndarray, cx: int, cy: int, rad: int, color: RGB, strength: float = 0.45) -> None:
    """Fast localized ROI radial glow (no full-frame allocations!)."""
    h, w = img.shape[:2]
    x0, x1 = max(0, cx - rad), min(w, cx + rad)
    y0, y1 = max(0, cy - rad), min(h, cy + rad)
    if x1 <= x0 or y1 <= y0 or strength <= 0.01:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / float(max(1, rad))
    fall = (np.clip(1.0 - dist, 0.0, 1.0) ** 2.3) * strength
    patch = img[y0:y1, x0:x1].astype(np.float32)
    col = np.asarray(color, dtype=np.float32)
    img[y0:y1, x0:x1] = np.clip(patch + col * fall[..., None], 0, 255).astype(np.uint8)


def _poly(img: np.ndarray, pts: List[Tuple[float, float]], fill: RGB, outline: RGB = C_INK, thick: int = 4) -> None:
    arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
    cv2.fillPoly(img, [arr], fill, cv2.LINE_AA)
    if thick > 0:
        cv2.polylines(img, [arr], True, outline, thick, cv2.LINE_AA)


def _ribbon(img: np.ndarray, pts: List[Tuple[float, float]], w0: float, w1: float, fill: RGB, outline: RGB = C_INK) -> None:
    n = len(pts)
    for i in range(n - 1):
        u = i / max(1, n - 1)
        th = max(2, int(round(w0 + (w1 - w0) * u)))
        a = (int(pts[i][0]), int(pts[i][1]))
        b = (int(pts[i + 1][0]), int(pts[i + 1][1]))
        cv2.line(img, a, b, outline, th + 6, cv2.LINE_AA)
    for i in range(n - 1):
        u = i / max(1, n - 1)
        th = max(2, int(round(w0 + (w1 - w0) * u)))
        a = (int(pts[i][0]), int(pts[i][1]))
        b = (int(pts[i + 1][0]), int(pts[i + 1][1]))
        cv2.line(img, a, b, fill, th, cv2.LINE_AA)


def make_sky_cache(w: int, h: int, tint_crimson: float = 0.0) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(C_SKY_TOP, dtype=np.float32)
    mid = np.array(C_SKY_MID, dtype=np.float32)
    hor = np.array(C_SKY_HOR, dtype=np.float32)
    if tint_crimson > 0.01:
        hor = hor * (1.0 - tint_crimson) + np.array([115, 28, 48], dtype=np.float32) * tint_crimson
        mid = mid * (1.0 - tint_crimson * 0.7) + np.array([58, 18, 36], dtype=np.float32) * (tint_crimson * 0.7)
    grad = np.where(yy < 0.45, top + (mid - top) * (yy / 0.45), mid + (hor - mid) * ((yy - 0.45) / 0.55))
    img = np.broadcast_to(grad, (h, w, 3)).astype(np.uint8).copy()
    # Huge dramatic moon halo behind clouds
    add_glow(img, int(w * 0.68), int(h * 0.22), 340, (170, 210, 240) if tint_crimson < 0.4 else (240, 92, 110), 0.30)
    cv2.circle(img, (int(w * 0.68), int(h * 0.22)), 92, (230, 240, 248) if tint_crimson < 0.4 else (255, 190, 180), -1, cv2.LINE_AA)
    return img


def draw_courtyard(
    img: np.ndarray,
    *,
    cam_x: float = 0.0,
    ground_y: int = 1480,
    t_s: float = 0.0,
    bell_angle_deg: float = 0.0,
    bell_glow: float = 0.2,
    danger: float = 0.0,
    shatter: float = 0.0,
) -> None:
    """Multi-plane Himalayan clocktower courtyard w/ cedar silhouettes, stone arch & swinging spirit-bell."""
    w, h = img.shape[1], img.shape[0]
    # Layer 1: Far Himalayan ridges (0.18x parallax)
    pts_far = [(0, ground_y)]
    for x in range(-120, w + 160, 110):
        px = x - int(cam_x * 0.18) % 220
        ry = 760 + int(120 * math.sin(x * 0.0085 + 0.5) + 60 * math.cos(x * 0.021))
        pts_far.append((px, ry))
    pts_far.append((w + 200, ground_y))
    _poly(img, pts_far, (14, 22, 36), outline=(14, 22, 36), thick=0)

    # Layer 2: Closer mist ridge + crooked cedar trees (0.35x parallax)
    pts_mid = [(0, ground_y)]
    for x in range(-120, w + 160, 130):
        px = x - int(cam_x * 0.35) % 260
        ry = 980 + int(80 * math.sin(x * 0.011 + 2.1))
        pts_mid.append((px, ry))
    pts_mid.append((w + 200, ground_y))
    _poly(img, pts_mid, (18, 28, 42), outline=(18, 28, 42), thick=0)
    # Atmospheric mist band
    mist = img.copy()
    cv2.rectangle(mist, (0, 860), (w, 1280), (46, 76, 98) if danger < 0.4 else (88, 32, 48), -1)
    cv2.addWeighted(mist, 0.18, img, 0.82, 0.0, img)

    # Layer 3: Towering stone clocktower / torii archway framing the spirit-bell (0.65x parallax)
    ax = int(w * 0.5 - cam_x * 0.25)
    # Stone pillars
    _poly(img, [(ax - 355, ground_y), (ax - 315, 420), (ax - 245, 420), (ax - 220, ground_y)], C_STONE, C_INK, 5)
    _poly(img, [(ax + 220, ground_y), (ax + 245, 420), (ax + 315, 420), (ax + 355, ground_y)], C_STONE, C_INK, 5)
    # Rim edges on pillars
    cv2.line(img, (ax - 248, 420), (ax - 225, ground_y), C_CRIMSON if danger > 0.45 else C_JADE_DIM, 4)
    cv2.line(img, (ax + 248, 420), (ax + 225, ground_y), C_CRIMSON if danger > 0.45 else C_AMBER, 4)
    # Curved top lintel roof (classic Himalayan/East-Asian silhouette)
    _poly(img, [(ax - 440, 390), (ax - 350, 330), (ax + 350, 330), (ax + 440, 390), (ax + 410, 445), (ax - 410, 445)], (20, 26, 38), C_INK, 6)
    _poly(img, [(ax - 390, 465), (ax + 390, 465), (ax + 380, 510), (ax - 380, 510)], C_STONE_HI, C_INK, 5)

    # Swaying paper prayer talismans hanging from beam
    for tx_off in (-310, -190, 190, 310):
        sway = math.sin(t_s * 3.1 + tx_off * 0.02) * (14.0 + 18.0 * danger)
        bx, by = ax + tx_off, 505
        _poly(img, [(bx - 12, by), (bx + 12, by), (bx + 14 + sway, by + 115), (bx - 10 + sway, by + 115)], (226, 218, 196), C_INK, 2)
        cv2.line(img, (bx, by + 16), (int(bx + sway * 0.75), by + 95), C_CRIMSON, 3)

    # Hanging Spirit-Bell!
    draw_spirit_bell(img, ax, 505, scale=0.92, angle_deg=bell_angle_deg, glow=bell_glow, danger=danger, t_s=t_s)

    # Floating shattered ink shards during Act III surge
    if shatter > 0.02:
        rng = np.random.default_rng(707)
        for k in range(26):
            sx = ax + float(rng.uniform(-440, 440)) * (0.4 + 0.8 * shatter)
            sy = 640 + float(rng.uniform(-280, 380)) + math.sin(t_s * 2.0 + k) * 26.0
            rad = float(rng.uniform(10, 32))
            ang = t_s * float(rng.uniform(0.6, 2.2)) + k
            pts = [(sx + math.cos(ang + j * 2.1) * rad, sy + math.sin(ang + j * 2.1) * rad * 0.65) for j in range(3)]
            _poly(img, pts, (14, 18, 28), C_CRIMSON if k % 2 == 0 else C_JADE, 2)

    # Layer 4: Wet courtyard slate floor + reflective vertical light streaks
    cv2.rectangle(img, (0, ground_y), (w, h), (16, 22, 32), -1)
    cv2.line(img, (0, ground_y), (w, ground_y), (86, 118, 134), 4)
    step = 135
    ox = -(int(cam_x) % step)
    for x in range(ox - step, w + step, step):
        cv2.line(img, (x, ground_y), (int(x + (x - w * 0.5) * 0.55), h), (30, 42, 58), 2)
    for ry in (ground_y + 52, ground_y + 135, ground_y + 250):
        cv2.line(img, (0, ry), (w, ry), (26, 38, 52), 2)
    # Moon / bell reflection shimmer on wet slate
    add_glow(img, ax, ground_y + 140, 260, C_CRIMSON if danger > 0.4 else C_JADE_DIM, 0.20 + 0.15 * bell_glow)


def draw_spirit_bell(img: np.ndarray, cx: int, cy: int, *, scale: float = 1.0, angle_deg: float = 0.0, glow: float = 0.2, danger: float = 0.0, t_s: float = 0.0) -> None:
    """Detailed ornate bronze spirit-bell swinging from `(cx, cy)` with glowing runes & trembling rings."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _rot(lx: float, ly: float) -> Tuple[float, float]:
        return cx + (lx * ca - ly * sa) * scale, cy + (lx * sa + ly * ca) * scale

    # Chain rope
    cv2.line(img, (cx, cy - 30), (int(_rot(0, 58)[0]), int(_rot(0, 58)[1])), (92, 108, 116), int(8 * scale), cv2.LINE_AA)
    # Glowing core aura
    bcx, bcy = _rot(0, 175)
    add_glow(img, int(bcx), int(bcy), int(230 * scale), C_CRIMSON if danger > 0.35 else C_JADE, 0.25 + 0.55 * glow)

    # Outer bronze bell silhouette
    bell_pts = [
        _rot(-38, 55), _rot(38, 55), _rot(76, 102), _rot(92, 210),
        _rot(128, 290), _rot(-128, 290), _rot(-92, 210), _rot(-76, 102),
    ]
    _poly(img, bell_pts, C_BRONZE, C_INK, max(3, int(6 * scale)))
    # Specular highlight strip (cel-shaded!)
    hi_pts = [_rot(-46, 106), _rot(-14, 106), _rot(-28, 282), _rot(-76, 282)]
    _poly(img, hi_pts, C_BRONZE_HI, C_BRONZE_HI, 0)
    # Engraved glowing rune bands
    rune_col = C_CRIMSON if danger > 0.35 else C_JADE
    for ry in (152, 232):
        p0, p1 = _rot(-82 - (ry - 150) * 0.28, ry), _rot(82 + (ry - 150) * 0.28, ry)
        cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), rune_col, max(2, int(6 * scale)), cv2.LINE_AA)
    # Swinging clapper tongue
    cl_x, cl_y = _rot(math.sin(t_s * 16.0) * 8.0 * glow, 314)
    cv2.circle(img, (int(cl_x), int(cl_y)), max(6, int(18 * scale)), rune_col if glow > 0.4 else (142, 162, 162), -1, cv2.LINE_AA)
    cv2.circle(img, (int(cl_x), int(cl_y)), max(6, int(18 * scale)), C_INK, 3, cv2.LINE_AA)


def draw_anime_sigil(img: np.ndarray, cx: int, cy: int, rad: float, t_s: float, strength: float = 1.0) -> None:
    """Rotating sacred geometry astral sigil ring behind the clocktower during Act III."""
    if strength <= 0.02:
        return
    ov = img.copy()
    cv2.circle(ov, (cx, cy), int(rad), C_JADE, 4, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), int(rad * 0.84), C_CRIMSON, 3, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), int(rad * 0.52), C_AMBER, 2, cv2.LINE_AA)
    for k in range(2):
        ang0 = t_s * (0.45 if k == 0 else -0.65)
        pts = [(cx + math.cos(ang0 + j * 2.0944) * rad * 0.84, cy + math.sin(ang0 + j * 2.0944) * rad * 0.84) for j in range(3)]
        arr = np.array(pts, dtype=np.int32)
        cv2.polylines(ov, [arr], True, C_CRIMSON if k == 0 else C_JADE, 3, cv2.LINE_AA)
    for j in range(12):
        a = t_s * 0.3 + j * (math.pi / 6.0)
        p0 = (int(cx + math.cos(a) * rad * 0.84), int(cy + math.sin(a) * rad * 0.84))
        p1 = (int(cx + math.cos(a) * rad), int(cy + math.sin(a) * rad))
        cv2.line(ov, p0, p1, C_SILVER, 2, cv2.LINE_AA)
    cv2.addWeighted(ov, min(0.85, strength * 0.72), img, 1.0 - min(0.85, strength * 0.72), 0.0, img)


def draw_ink_tendrils(img: np.ndarray, origin_x: int, origin_y: int, t_s: float, extend: float = 1.0, count: int = 5) -> None:
    """Writhing calligraphic shadow smoke tendrils erupting from the bell with glowing crimson edges."""
    if extend <= 0.02:
        return
    for k in range(count):
        ang_base = -math.pi * 0.5 + (k - (count - 1) * 0.5) * 0.48
        pts = []
        segs = 14
        length = (340 + 180 * (k % 2)) * extend
        for j in range(segs):
            u = j / float(segs - 1)
            swirl = math.sin(t_s * 5.2 + k * 1.4 + u * 5.5) * 62.0 * u
            a = ang_base + math.sin(t_s * 1.8 + k) * 0.22 * u
            px = origin_x + math.cos(a) * length * u + math.cos(a + 1.57) * swirl
            py = origin_y + math.sin(a) * length * u + math.sin(a + 1.57) * swirl + 240.0 * u * u
            pts.append((px, py))
        _ribbon(img, pts, 34 * extend, 4, (12, 10, 18), outline=C_CRIMSON)
        # Glowing eye slits on main tendrils
        if k in (1, 3) and extend > 0.55:
            ex, ey = int(pts[7][0]), int(pts[7][1])
            cv2.ellipse(img, (ex, ey), (14, 6), 15.0 if k == 1 else -15.0, 0, 360, C_CRIMSON, -1, cv2.LINE_AA)
            cv2.circle(img, (ex, ey), 3, (255, 235, 220), -1, cv2.LINE_AA)


def draw_rhea_fullbody(
    img: np.ndarray,
    foot_x: float,
    ground_y: float,
    *,
    t_s: float = 0.0,
    pose: str = "idle",  # "idle" | "run" | "crouch" | "raise"
    facing: int = 1,
    lantern_glow: float = 1.0,
    scale: float = 1.0,
) -> Tuple[int, int]:
    """Articulated IK graphic-anime Rhea with flowing crimson scarf + glowing jade lantern!"""
    sc = scale
    bob = 0.0
    hip_x = foot_x
    hip_y = ground_y - 195 * sc
    lean = 0.0
    if pose == "run":
        p = t_s * 11.5
        bob = abs(math.sin(p)) * 18.0 * sc
        hip_y -= bob
        lean = 26.0 * facing * sc
        lf_t = (hip_x + math.sin(p) * 85 * sc, ground_y - max(0.0, -math.cos(p)) * 42 * sc)
        rf_t = (hip_x + math.sin(p + math.pi) * 85 * sc, ground_y - max(0.0, -math.cos(p + math.pi)) * 42 * sc)
    elif pose == "crouch":
        hip_y = ground_y - 140 * sc
        lean = 32.0 * facing * sc
        lf_t = (hip_x - 42 * facing * sc, ground_y)
        rf_t = (hip_x + 56 * facing * sc, ground_y)
    else:
        bob = math.sin(t_s * 2.5) * 4.0 * sc
        hip_y -= bob
        lf_t = (hip_x - 28 * sc, ground_y)
        rf_t = (hip_x + 30 * sc, ground_y)

    # Flowing 10-node crimson scarf behind shoulders!
    sh_x = hip_x + lean
    sh_y = hip_y - 135 * sc
    scarf_pts = [(sh_x - 6 * facing * sc, sh_y + 12 * sc)]
    wind_amp = 48.0 if pose == "run" else 28.0
    for j in range(1, 10):
        u = j / 9.0
        sx = sh_x - facing * (22 + 195 * u) * sc
        sy = sh_y + (20 + math.sin(t_s * (8.5 if pose == "run" else 4.2) - u * 4.2) * wind_amp * u - 14 * u * u) * sc
        scarf_pts.append((sx, sy))
    _ribbon(img, scarf_pts, 26 * sc, 9 * sc, C_CRIMSON, outline=C_INK)

    # Contact shadow
    cv2.ellipse(img, (int(foot_x), int(ground_y + 4)), (int(66 * sc), int(15 * sc)), 0.0, 0, 360, (6, 10, 16), -1, cv2.LINE_AA)

    # IK Legs
    for ft, col in ((lf_t, (18, 22, 34)), (rf_t, (26, 32, 48))):
        kx, ky, ex, ey = solve_2bone_ik(hip_x, hip_y, ft[0], ft[1], 102 * sc, 100 * sc, bend_sign=facing)
        cv2.line(img, (int(hip_x), int(hip_y)), (int(kx), int(ky)), C_INK, int(28 * sc), cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(ex), int(ey)), C_INK, int(24 * sc), cv2.LINE_AA)
        cv2.line(img, (int(hip_x), int(hip_y)), (int(kx), int(ky)), col, int(20 * sc), cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(ex), int(ey)), col, int(16 * sc), cv2.LINE_AA)
        _poly(img, [(ex - 10 * facing * sc, ey), (ex + 28 * facing * sc, ey), (ex + 24 * facing * sc, ey - 14 * sc), (ex - 8 * facing * sc, ey - 14 * sc)], (16, 20, 28), C_INK, 3)

    # Haori coat flare polygon with tailored waist & pleated tail
    flare = math.sin(t_s * 5.0) * 14.0 * sc + (48.0 * sc if pose == "run" else 0.0)
    coat_pts = [
        (sh_x - 32 * sc, sh_y + 4 * sc),
        (sh_x + 32 * sc, sh_y + 4 * sc),
        (sh_x + 26 * facing * sc, sh_y + 72 * sc),
        (hip_x + 56 * sc + (16 * sc if facing > 0 else 0), hip_y + 82 * sc),
        (hip_x + 12 * sc, hip_y + 74 * sc),
        (hip_x - 68 * sc - flare * facing, hip_y + 92 * sc),
        (sh_x - 24 * facing * sc, sh_y + 74 * sc),
    ]
    _poly(img, coat_pts, C_RHEA_COAT, C_INK, 5)
    # Subtle darker back-fold shadow + bright jade rim stripe
    _poly(img, [coat_pts[0], coat_pts[6], coat_pts[5], (hip_x - 8 * sc, hip_y + 74 * sc)], (18, 22, 34), None, 0)
    cv2.line(img, (int(sh_x + 30 * facing * sc), int(sh_y + 6 * sc)), (int(hip_x + 52 * facing * sc), int(hip_y + 80 * sc)), C_JADE, 4, cv2.LINE_AA)
    # Neck + draped crimson collar wrap
    cv2.rectangle(img, (int(sh_x - 10 * sc), int(sh_y - 20 * sc)), (int(sh_x + 10 * sc), int(sh_y + 8 * sc)), C_SKIN_SHADE, -1)
    _poly(img, [(sh_x - 28 * sc, sh_y - 6 * sc), (sh_x + 28 * sc, sh_y - 6 * sc), (sh_x + 22 * sc, sh_y + 18 * sc), (sh_x - 22 * sc, sh_y + 18 * sc)], C_CRIMSON, C_INK, 3)

    # Front arm holding jade lantern!
    if pose == "raise":
        ht_x, ht_y = sh_x + 92 * facing * sc, sh_y - 88 * sc
    elif pose == "run":
        ht_x, ht_y = sh_x + 76 * facing * sc, sh_y + 24 * sc + math.sin(t_s * 11.5) * 14 * sc
    else:
        ht_x, ht_y = sh_x + 78 * facing * sc, sh_y + 38 * sc
    ex, ey, hx, hy = solve_2bone_ik(sh_x + 18 * facing * sc, sh_y + 12 * sc, ht_x, ht_y, 72 * sc, 72 * sc, bend_sign=-facing)
    cv2.line(img, (int(sh_x + 18 * facing * sc), int(sh_y + 12 * sc)), (int(ex), int(ey)), C_INK, int(24 * sc), cv2.LINE_AA)
    cv2.line(img, (int(ex), int(ey)), (int(hx), int(hy)), C_INK, int(20 * sc), cv2.LINE_AA)
    cv2.line(img, (int(sh_x + 18 * facing * sc), int(sh_y + 12 * sc)), (int(ex), int(ey)), C_RHEA_COAT, int(16 * sc), cv2.LINE_AA)
    cv2.line(img, (int(ex), int(ey)), (int(hx), int(hy)), C_RHEA_COAT, int(13 * sc), cv2.LINE_AA)

    # Swinging jade spirit lantern!
    l_sway = math.sin(t_s * 4.2) * 8.0 * sc
    lx, ly = int(hx + l_sway), int(hy + 44 * sc)
    cv2.line(img, (int(hx), int(hy)), (lx, ly - int(22 * sc)), C_SILVER, 3, cv2.LINE_AA)
    add_glow(img, lx, ly, int(190 * sc), C_JADE, 0.55 * lantern_glow)
    cv2.circle(img, (lx, ly), int(22 * sc), C_JADE, -1, cv2.LINE_AA)
    cv2.circle(img, (lx, ly), int(12 * sc), (235, 255, 250), -1, cv2.LINE_AA)
    cv2.rectangle(img, (lx - int(18 * sc), ly - int(26 * sc)), (lx + int(18 * sc), ly - int(16 * sc)), C_INK, -1)
    cv2.rectangle(img, (lx - int(16 * sc), ly + int(18 * sc)), (lx + int(16 * sc), ly + int(25 * sc)), C_INK, -1)

    # Head + layered dark anime bob + jade-lit eye
    hd_x, hd_y = int(sh_x + 4 * facing * sc), int(sh_y - 48 * sc)
    # Back hair volume sweeping behind neck
    _poly(img, [
        (hd_x - 42 * sc, hd_y - 8 * sc), (hd_x - 46 * sc, hd_y + 32 * sc),
        (hd_x - 16 * sc, hd_y + 42 * sc), (hd_x + 22 * sc, hd_y + 32 * sc),
        (hd_x + 36 * sc, hd_y - 10 * sc),
    ], C_RHEA_HAIR, C_INK, 3)
    cv2.ellipse(img, (hd_x + int(4 * facing * sc), hd_y), (int(33 * sc), int(36 * sc)), 0.0, 0, 360, C_SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hd_x + int(4 * facing * sc), hd_y), (int(33 * sc), int(36 * sc)), 0.0, 0, 360, C_INK, 4, cv2.LINE_AA)
    hair_pts = [
        (hd_x - 42 * sc, hd_y + 18 * sc), (hd_x - 46 * sc, hd_y - 22 * sc),
        (hd_x - 18 * sc, hd_y - 46 * sc), (hd_x + 22 * sc, hd_y - 44 * sc),
        (hd_x + 44 * sc, hd_y - 14 * sc), (hd_x + 30 * sc, hd_y - 4 * sc),
        (hd_x + 8 * sc, hd_y - 18 * sc), (hd_x - 12 * sc, hd_y - 8 * sc),
        (hd_x - 28 * sc, hd_y + 28 * sc),
    ]
    _poly(img, hair_pts, C_RHEA_HAIR, C_INK, 4)
    cv2.line(img, (int(hd_x - 16 * sc), int(hd_y - 32 * sc)), (int(hd_x + 20 * sc), int(hd_y - 28 * sc)), (52, 72, 92), 2, cv2.LINE_AA)
    cv2.ellipse(img, (hd_x + int(16 * facing * sc), hd_y + int(3 * sc)), (int(6 * sc), int(8 * sc)), 0.0, 0, 360, C_JADE, -1, cv2.LINE_AA)
    cv2.circle(img, (hd_x + int(17 * facing * sc), hd_y + int(1 * sc)), max(1, int(2.5 * sc)), (240, 255, 250), -1, cv2.LINE_AA)
    return lx, ly


def draw_dev_fullbody(
    img: np.ndarray,
    foot_x: float,
    ground_y: float,
    *,
    t_s: float = 0.0,
    air_y: float = 0.0,
    pose: str = "idle",  # "idle" | "crouch" | "slash" | "guard"
    facing: int = -1,
    umbrella_open: float = 1.0,
    slash_phase: float = 0.0,
    scale: float = 1.0,
) -> None:
    """Articulated graphic-anime Dev with billowing obsidian cloak, kintsugi fox-mask & umbrella-blade!"""
    sc = scale
    hip_x = foot_x
    hip_y = ground_y - air_y - (155 if pose == "crouch" else 210) * sc
    sh_x = hip_x + (24 * facing if pose in ("crouch", "slash") else 0) * sc
    sh_y = hip_y - 148 * sc

    # Ground shadow shrinks during high leap!
    sh_fade = math.exp(-max(0.0, air_y) / 260.0)
    cv2.ellipse(img, (int(foot_x), int(ground_y + 4)), (int(78 * sc * sh_fade + 16), int(16 * sc * sh_fade + 4)), 0.0, 0, 360, (6, 8, 14), -1, cv2.LINE_AA)

    # Sweeping obsidian trench cloak
    flare = (68.0 if air_y > 10 else 32.0) * sc + math.sin(t_s * 4.5) * 14.0 * sc
    cloak_pts = [
        (sh_x - 46 * sc, sh_y), (sh_x + 46 * sc, sh_y),
        (hip_x + 68 * sc + (flare if facing < 0 else 0), hip_y + 115 * sc),
        (hip_x - 68 * sc - (flare if facing > 0 else 0), hip_y + 125 * sc),
    ]
    _poly(img, cloak_pts, C_DEV_CLOAK, C_INK, 5)
    # Amber gold rim highlight
    cv2.line(img, (int(sh_x + 44 * facing * sc), int(sh_y)), (int(hip_x + 62 * facing * sc), int(hip_y + 112 * sc)), C_AMBER, 4, cv2.LINE_AA)

    # Legs
    lf = (hip_x - 42 * sc, ground_y - air_y + (20 if air_y > 20 else 0))
    rf = (hip_x + 46 * sc, ground_y - air_y)
    for ft in (lf, rf):
        kx, ky, ex, ey = solve_2bone_ik(hip_x, hip_y, ft[0], ft[1], 108 * sc, 108 * sc, bend_sign=facing)
        cv2.line(img, (int(hip_x), int(hip_y)), (int(kx), int(ky)), C_INK, int(28 * sc), cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(ex), int(ey)), C_INK, int(24 * sc), cv2.LINE_AA)
        cv2.line(img, (int(hip_x), int(hip_y)), (int(kx), int(ky)), (20, 24, 34), int(18 * sc), cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(ex), int(ey)), (20, 24, 34), int(15 * sc), cv2.LINE_AA)

    # High collar + porcelain kintsugi half-mask head
    hd_x, hd_y = int(sh_x), int(sh_y - 48 * sc)
    _poly(img, [(hd_x - 44 * sc, sh_y + 14 * sc), (hd_x + 44 * sc, sh_y + 14 * sc), (hd_x + 34 * sc, sh_y - 26 * sc), (hd_x - 34 * sc, sh_y - 26 * sc)], C_DEV_CLOAK, C_INK, 4)
    cv2.circle(img, (hd_x, hd_y), int(39 * sc), C_DEV_CLOAK, -1, cv2.LINE_AA)
    # Spiky hair silhouette
    _poly(img, [(hd_x - 44 * sc, hd_y - 4 * sc), (hd_x - 36 * sc, hd_y - 46 * sc), (hd_x, hd_y - 54 * sc), (hd_x + 38 * sc, hd_y - 42 * sc), (hd_x + 44 * sc, hd_y - 6 * sc)], (14, 18, 28), C_INK, 4)
    # White cracked oni/fox mask
    mx = hd_x + int(12 * facing * sc)
    _poly(img, [(mx - 22 * sc, hd_y - 16 * sc), (mx + 22 * sc, hd_y - 16 * sc), (mx + 14 * sc, hd_y + 30 * sc), (mx - 14 * sc, hd_y + 30 * sc)], C_SILVER, C_INK, 3)
    cv2.line(img, (mx - int(6 * sc), hd_y - int(14 * sc)), (mx + int(6 * sc), hd_y + int(22 * sc)), C_AMBER, 3, cv2.LINE_AA)  # kintsugi gold crack!
    cv2.ellipse(img, (mx + int(7 * facing * sc), hd_y), (int(8 * sc), int(4 * sc)), 0.0, 0, 360, C_AMBER, -1, cv2.LINE_AA)

    # Geometric curved anime tactical umbrella-blade (wagasa canopy + ribs + glowing edge!)
    ang = math.radians(-125 * facing if pose == "slash" else (-48 * facing if pose == "guard" else -15 * facing))
    if pose == "slash":
        ang += math.radians(175 * facing * slash_phase)
    ux0, uy0 = sh_x + 28 * facing * sc, sh_y + 20 * sc
    ux1, uy1 = ux0 + math.cos(ang) * 205 * sc, uy0 + math.sin(ang) * 205 * sc
    # Dark wrapped handle + metallic shaft
    hx_end, hy_end = ux0 - math.cos(ang) * 28 * sc, uy0 - math.sin(ang) * 28 * sc
    cv2.line(img, (int(hx_end), int(hy_end)), (int(ux1), int(uy1)), C_INK, max(6, int(13 * sc)), cv2.LINE_AA)
    cv2.line(img, (int(ux0), int(uy0)), (int(ux1), int(uy1)), C_SILVER, max(3, int(7 * sc)), cv2.LINE_AA)
    if umbrella_open > 0.25:
        perp = ang + math.pi * 0.5
        span = 112.0 * umbrella_open * sc
        tip = (ux1 + math.cos(ang) * 34 * sc, uy1 + math.sin(ang) * 34 * sc)
        c_pts = [tip]
        for j in range(11):
            u = (j / 10.0) * 2.0 - 1.0  # -1..+1
            arch = (1.0 - u * u) * 34.0 * sc
            c_pts.append((
                ux1 - math.cos(ang) * (58.0 * sc - arch) + math.cos(perp) * (span * u),
                uy1 - math.sin(ang) * (58.0 * sc - arch) + math.sin(perp) * (span * u),
            ))
        _poly(img, c_pts, (26, 34, 48), C_SILVER, 4)
        # Canopy ribs converging to tip
        for k_idx in (2, 4, 6, 8, 10):
            cv2.line(img, (int(tip[0]), int(tip[1])), (int(c_pts[k_idx][0]), int(c_pts[k_idx][1])), (78, 96, 118), 2, cv2.LINE_AA)
        # Luminous amber blade-edge rim across lower canopy lip
        cv2.polylines(img, [np.array(c_pts[1:], dtype=np.int32)], False, C_AMBER, max(3, int(4 * sc)), cv2.LINE_AA)
        # Glowing metallic ferrule tip
        cv2.circle(img, (int(tip[0]), int(tip[1])), max(3, int(5 * sc)), C_AMBER, -1, cv2.LINE_AA)
    if pose == "slash" and 0.15 < slash_phase < 0.85:
        # Bold anime slash crescent smear!
        ov = img.copy()
        cv2.ellipse(ov, (int(ux0), int(uy0)), (int(235 * sc), int(185 * sc)), 0.0, -70, 95, C_SILVER, int(28 * sc), cv2.LINE_AA)
        cv2.ellipse(ov, (int(ux0), int(uy0)), (int(235 * sc), int(185 * sc)), 0.0, -60, 80, C_AMBER, int(10 * sc), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.82, img, 0.18, 0.0, img)


def draw_rhea_closeup(img: np.ndarray, cx: int, cy: int, *, scale: float = 1.0, mouth_open: float = 0.0, blink: float = 0.0, brow_tilt: float = 0.0, t_s: float = 0.0, danger: float = 0.0) -> None:
    """Refined Luminous Ukiyo-Noir cel-shaded close-up portrait of Rhea."""
    sc = scale
    rim_col = C_CRIMSON if danger > 0.55 else C_JADE
    hair_sway = math.sin(t_s * 3.8) * 14.0 * sc

    # Layered sweeping back hair with tapered silhouette
    back_hair = [
        (cx - 215 * sc - hair_sway, cy + 310 * sc),
        (cx - 212 * sc - hair_sway * 0.4, cy + 60 * sc),
        (cx - 196 * sc, cy - 110 * sc),
        (cx - 115 * sc, cy - 215 * sc),
        (cx, cy - 242 * sc),
        (cx + 115 * sc, cy - 215 * sc),
        (cx + 196 * sc, cy - 110 * sc),
        (cx + 212 * sc + hair_sway * 0.4, cy + 60 * sc),
        (cx + 218 * sc + hair_sway, cy + 300 * sc),
    ]
    _poly(img, back_hair, C_RHEA_HAIR, C_INK, 6)
    # Soft rim arc on crown of hair
    cv2.line(img, (int(cx - 125 * sc), int(cy - 192 * sc)), (int(cx + 10 * sc), int(cy - 228 * sc)), rim_col, max(2, int(4 * sc)), cv2.LINE_AA)

    # Haori shoulders & draped pleated crimson scarf
    _poly(img, [(cx - 335 * sc, cy + 440 * sc), (cx - 185 * sc, cy + 205 * sc), (cx + 185 * sc, cy + 205 * sc), (cx + 335 * sc, cy + 440 * sc)], C_RHEA_COAT, C_INK, 6)
    scarf_main = [
        (cx - 182 * sc, cy + 196 * sc), (cx - 115 * sc, cy + 180 * sc),
        (cx + 115 * sc, cy + 180 * sc), (cx + 182 * sc, cy + 196 * sc),
        (cx + 205 * sc, cy + 322 * sc), (cx + 60 * sc, cy + 345 * sc),
        (cx - 60 * sc, cy + 345 * sc), (cx - 205 * sc, cy + 322 * sc),
    ]
    _poly(img, scarf_main, C_CRIMSON, C_INK, 5)
    # Diagonal fold shadows on crimson scarf
    _poly(img, [(cx - 182 * sc, cy + 258 * sc), (cx + 185 * sc, cy + 235 * sc), (cx + 202 * sc, cy + 318 * sc), (cx - 185 * sc, cy + 305 * sc)], (168, 28, 56), None, 0)
    cv2.line(img, (int(cx - 155 * sc), int(cy + 252 * sc)), (int(cx + 165 * sc), int(cy + 234 * sc)), (110, 14, 34), max(2, int(4 * sc)), cv2.LINE_AA)
    cv2.line(img, (int(cx - 125 * sc), int(cy + 298 * sc)), (int(cx + 135 * sc), int(cy + 286 * sc)), (110, 14, 34), max(2, int(4 * sc)), cv2.LINE_AA)

    # Neck + cast chin shadow
    _poly(img, [(cx - 46 * sc, cy + 118 * sc), (cx + 46 * sc, cy + 118 * sc), (cx + 54 * sc, cy + 215 * sc), (cx - 54 * sc, cy + 215 * sc)], C_SKIN_SHADE, C_INK, 4)
    # Smooth curved 11-point anime jawline/face
    face_pts = [
        (cx - 140 * sc, cy - 92 * sc),
        (cx + 140 * sc, cy - 92 * sc),
        (cx + 142 * sc, cy - 6 * sc),
        (cx + 128 * sc, cy + 62 * sc),
        (cx + 92 * sc, cy + 122 * sc),
        (cx + 38 * sc, cy + 168 * sc),
        (cx, cy + 184 * sc),
        (cx - 38 * sc, cy + 168 * sc),
        (cx - 92 * sc, cy + 122 * sc),
        (cx - 128 * sc, cy + 62 * sc),
        (cx - 142 * sc, cy - 6 * sc),
    ]
    _poly(img, face_pts, C_SKIN, C_INK, 5)
    # Soft cel shade along right cheek & under bangs
    _poly(img, [(cx + 88 * sc, cy - 55 * sc), (cx + 140 * sc, cy - 55 * sc), (cx + 128 * sc, cy + 62 * sc), (cx + 82 * sc, cy + 124 * sc)], (232, 198, 178), None, 0)
    # Crisp luminous rim light along left cheek
    cv2.polylines(img, [np.array(face_pts[6:], dtype=np.int32)], False, rim_col, max(3, int(5 * sc)), cv2.LINE_AA)

    # Expressive almond anime eyes with dark wing lash + layered iris + twin glints!
    eye_col = C_CRIMSON if danger > 0.65 else C_JADE
    eye_deep = (132, 16, 46) if danger > 0.65 else (18, 128, 118)
    for sgn in (-1, 1):
        ex = int(cx + sgn * 66 * sc)
        ey = int(cy + 16 * sc)
        eh = max(3, int(33 * sc * (1.0 - blink * 0.92)))
        ew = int(44 * sc)
        # Eye white
        cv2.ellipse(img, (ex, ey), (ew, eh), 0.0, 0, 360, (250, 253, 255), -1, cv2.LINE_AA)
        if eh > 9:
            # Outer dark iris rim -> bright lower glow -> deep pupil
            cv2.ellipse(img, (ex, ey + int(3 * sc)), (int(25 * sc), min(eh - 2, int(29 * sc))), 0.0, 0, 360, eye_deep, -1, cv2.LINE_AA)
            cv2.ellipse(img, (ex, ey + int(9 * sc)), (int(20 * sc), max(4, min(eh - 6, int(19 * sc)))), 0.0, 0, 360, eye_col, -1, cv2.LINE_AA)
            cv2.circle(img, (ex, ey + int(4 * sc)), max(3, int(11 * sc)), C_INK, -1, cv2.LINE_AA)
            # Twin crisp anime specular highlights
            cv2.circle(img, (ex - int(10 * sc), ey - int(9 * sc)), max(2, int(8 * sc)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (ex + int(9 * sc), ey + int(11 * sc)), max(1, int(4 * sc)), (240, 255, 250), -1, cv2.LINE_AA)
        # Sweeping upper winged lash line
        cv2.ellipse(img, (ex, ey - int(2 * sc)), (ew + 4, eh + 2), 0.0, 182, 358, C_INK, max(4, int(10 * sc)), cv2.LINE_AA)
        # Delicate lower lash tick
        cv2.ellipse(img, (ex, ey + int(2 * sc)), (int(ew * 0.7), max(2, eh - 1)), 0.0, 35, 145, (48, 42, 54), max(2, int(3 * sc)), cv2.LINE_AA)
        # Refined expressive brow
        by = int(cy - 44 * sc)
        dy_in = int(brow_tilt * 16.0 * sc)
        cv2.line(img, (ex - sgn * int(34 * sc), by + dy_in), (ex + sgn * int(38 * sc), by - dy_in), C_INK, max(3, int(7 * sc)), cv2.LINE_AA)

    # Subtle anime nose bridge shadow + blush
    cv2.line(img, (int(cx - 2 * sc), int(cy + 62 * sc)), (int(cx + 3 * sc), int(cy + 78 * sc)), (198, 158, 140), max(2, int(3 * sc)), cv2.LINE_AA)

    # Layered sweeping anime bangs + cheek-framing side locks!
    for sgn in (-1, 1):
        side_lock = [
            (cx + sgn * 124 * sc, cy - 115 * sc),
            (cx + sgn * 168 * sc, cy - 45 * sc),
            (cx + sgn * 160 * sc + sgn * hair_sway * 0.4, cy + 165 * sc),
            (cx + sgn * 128 * sc, cy + 215 * sc),
            (cx + sgn * 122 * sc, cy + 52 * sc),
        ]
        _poly(img, side_lock, C_RHEA_HAIR, C_INK, 4)
    bangs = [
        (cx - 168 * sc, cy - 52 * sc), (cx - 148 * sc, cy - 178 * sc),
        (cx, cy - 208 * sc), (cx + 148 * sc, cy - 178 * sc),
        (cx + 168 * sc, cy - 52 * sc), (cx + 114 * sc, cy - 82 * sc),
        (cx + 96 * sc, cy - 12 * sc), (cx + 52 * sc, cy - 84 * sc),
        (cx + 12 * sc, cy - 14 * sc), (cx - 24 * sc, cy - 88 * sc),
        (cx - 64 * sc, cy - 18 * sc), (cx - 108 * sc, cy - 86 * sc),
    ]
    _poly(img, bangs, C_RHEA_HAIR, C_INK, 5)
    # Glossy hair halo band
    cv2.line(img, (int(cx - 98 * sc), int(cy - 128 * sc)), (int(cx - 48 * sc), int(cy - 126 * sc)), (68, 96, 122), max(2, int(5 * sc)), cv2.LINE_AA)
    cv2.line(img, (int(cx + 22 * sc), int(cy - 126 * sc)), (int(cx + 82 * sc), int(cy - 128 * sc)), (68, 96, 122), max(2, int(5 * sc)), cv2.LINE_AA)

    # Talking mouth synced directly to Rhea's audio envelope!
    my = int(cy + 118 * sc)
    if mouth_open > 0.08:
        mh = max(6, int(30 * sc * mouth_open))
        mw = int(30 * sc + 14 * sc * mouth_open)
        cv2.ellipse(img, (cx, my), (mw, mh), 0.0, 0, 360, (124, 38, 52), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, my + int(mh * 0.42)), (int(mw * 0.65), max(3, int(mh * 0.42))), 0.0, 0, 360, (226, 98, 114), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, my), (mw, mh), 0.0, 0, 360, C_INK, 4, cv2.LINE_AA)
    else:
        cv2.line(img, (int(cx - 24 * sc), my), (int(cx + 24 * sc), my - int(4 * sc)), C_INK, max(3, int(5 * sc)), cv2.LINE_AA)

    # Cold night breath puff when speaking!
    if mouth_open > 0.15:
        add_glow(img, int(cx + 58 * sc + math.sin(t_s * 6.0) * 16), int(my + 8 * sc), int(75 * sc), (210, 232, 245), 0.22 * mouth_open)


def draw_dev_closeup(img: np.ndarray, cx: int, cy: int, *, scale: float = 1.0, glow: float = 1.0, t_s: float = 0.0) -> None:
    """Refined masked bust portrait of Dev with sculpted kintsugi fox-mask, inner crimson ears & amber eyes."""
    sc = scale
    # High trench collar + shoulders
    _poly(img, [(cx - 330 * sc, cy + 440 * sc), (cx - 190 * sc, cy + 165 * sc), (cx + 190 * sc, cy + 165 * sc), (cx + 330 * sc, cy + 440 * sc)], C_DEV_CLOAK, C_INK, 6)
    _poly(img, [(cx - 180 * sc, cy + 185 * sc), (cx - 150 * sc, cy + 92 * sc), (cx + 150 * sc, cy + 92 * sc), (cx + 180 * sc, cy + 185 * sc)], (18, 22, 34), C_INK, 5)
    # Amber collar piping
    cv2.line(img, (int(cx - 152 * sc), int(cy + 94 * sc)), (int(cx - 180 * sc), int(cy + 185 * sc)), C_AMBER, 4, cv2.LINE_AA)
    cv2.line(img, (int(cx + 152 * sc), int(cy + 94 * sc)), (int(cx + 180 * sc), int(cy + 185 * sc)), C_AMBER, 4, cv2.LINE_AA)
    # Sweeping dark hair silhouette
    _poly(img, [
        (cx - 185 * sc, cy - 30 * sc), (cx - 175 * sc, cy - 135 * sc),
        (cx - 110 * sc, cy - 225 * sc), (cx, cy - 245 * sc),
        (cx + 115 * sc, cy - 220 * sc), (cx + 182 * sc, cy - 125 * sc),
        (cx + 185 * sc, cy - 20 * sc), (cx + 148 * sc, cy + 180 * sc),
        (cx - 148 * sc, cy + 180 * sc),
    ], (14, 18, 28), C_INK, 6)
    # Fox/oni ears with inner crimson lacquer!
    for sgn in (-1, 1):
        ear = [(cx + sgn * 48 * sc, cy - 120 * sc), (cx + sgn * 116 * sc, cy - 262 * sc), (cx + sgn * 138 * sc, cy - 105 * sc)]
        _poly(img, ear, C_SILVER, C_INK, 5)
        inner = [(cx + sgn * 66 * sc, cy - 124 * sc), (cx + sgn * 108 * sc, cy - 222 * sc), (cx + sgn * 118 * sc, cy - 118 * sc)]
        _poly(img, inner, C_CRIMSON, None, 0)
    # Sculpted curved porcelain mask plate
    mpts = [
        (cx - 142 * sc, cy - 68 * sc), (cx - 60 * sc, cy - 108 * sc),
        (cx + 60 * sc, cy - 108 * sc), (cx + 142 * sc, cy - 68 * sc),
        (cx + 132 * sc, cy + 44 * sc), (cx + 90 * sc, cy + 132 * sc),
        (cx, cy + 196 * sc),
        (cx - 90 * sc, cy + 132 * sc), (cx - 132 * sc, cy + 44 * sc),
    ]
    _poly(img, mpts, C_SILVER, C_INK, 6)
    # Subtle side shading on mask cheeks
    _poly(img, [(cx + 88 * sc, cy - 72 * sc), (cx + 138 * sc, cy - 62 * sc), (cx + 128 * sc, cy + 44 * sc), (cx + 86 * sc, cy + 128 * sc)], (188, 198, 212), None, 0)
    # Branching glowing gold kintsugi crack!
    crack = [(cx - 42 * sc, cy - 98 * sc), (cx - 10 * sc, cy - 12 * sc), (cx + 26 * sc, cy + 68 * sc), (cx + 4 * sc, cy + 188 * sc)]
    cv2.polylines(img, [np.array(crack, dtype=np.int32)], False, C_AMBER, max(4, int(9 * sc)), cv2.LINE_AA)
    cv2.line(img, (int(cx + 12 * sc), int(cy + 36 * sc)), (int(cx + 64 * sc), int(cy + 88 * sc)), C_AMBER, max(2, int(5 * sc)), cv2.LINE_AA)
    # Sharp glowing amber fox-slit eyes
    for sgn in (-1, 1):
        ex, ey = int(cx + sgn * 66 * sc), int(cy + 8 * sc)
        add_glow(img, ex, ey, int(85 * sc), C_AMBER, 0.42 * glow)
        cv2.ellipse(img, (ex, ey), (int(38 * sc), int(14 * sc)), sgn * -14.0, 0, 360, C_INK, -1, cv2.LINE_AA)
        cv2.ellipse(img, (ex, ey), (int(26 * sc), int(6 * sc)), sgn * -14.0, 0, 360, C_AMBER, -1, cv2.LINE_AA)
        cv2.circle(img, (ex, ey), max(2, int(4 * sc)), (255, 250, 225), -1, cv2.LINE_AA)


def draw_speed_lines(img: np.ndarray, cx: int, cy: int, t_s: float, color: RGB = (235, 245, 255), count: int = 34, alpha: float = 0.55) -> None:
    ov = img.copy()
    rng = np.random.default_rng(int(t_s * 12) + 99)
    for _ in range(count):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(220, 420))
        r1 = float(rng.uniform(760, 1250))
        p0 = (int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0))
        p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
        cv2.line(ov, p0, p1, color, int(rng.integers(2, 7)), cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, img)


def draw_rain_layer(img: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray, *, state: str = "pour", t_s: float = 0.0) -> None:
    """`pour` = falling rain · `freeze` = suspended glowing drops · `arrows` = horizontal dart burst!"""
    ov = img.copy()
    if state == "pour":
        for i in range(rx.size):
            x, y, z = int(rx[i]), int(ry[i]), float(rz[i])
            cv2.line(ov, (x, y), (x - int(12 * z), y + int(42 * z)), (185, 218, 242), 1 if z < 1.0 else 2, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.45, img, 0.55, 0.0, img)
    elif state == "freeze":
        for i in range(min(rx.size, 280)):
            x = int(rx[i] + math.sin(t_s * 4.0 + i) * 1.5)
            y = int(ry[i] + math.cos(t_s * 3.5 + i) * 1.5)
            col = C_JADE if i % 3 == 0 else (C_AMBER if i % 5 == 0 else (210, 238, 255))
            r = max(2, int(3.5 * float(rz[i])))
            cv2.circle(ov, (x, y), r + 3, col, 1, cv2.LINE_AA)
            cv2.circle(img, (x, y), r, (245, 252, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.60, img, 0.40, 0.0, img)
    else:  # arrows sideways!
        for i in range(rx.size):
            x, y, z = int(rx[i]), int(ry[i]), float(rz[i])
            col = C_CRIMSON if i % 4 == 0 else C_JADE
            cv2.line(ov, (x, y), (x + int(95 * z), y - int(14 * z)), col, 2 if z < 1.0 else 3, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.65, img, 0.35, 0.0, img)

"""SF-02: Reusable time-of-day Lighting Rigs, color grading, sky gradients & directional contact shadows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class LightRig:
    preset_id: str
    display_name: str
    sky_top: RGB
    sky_mid: RGB
    sky_horizon: RGB
    ambient_mul: Tuple[float, float, float]  # RGB multiplier on mid/ground layers
    ambient_add: Tuple[float, float, float]  # subtle atmospheric haze lift
    sun_dir_x: float  # -1 (left sun -> shadow right) .. +1 (right sun -> shadow left)
    sun_elevation: float  # 0.1 (long dramatic shadow) .. 0.95 (short noon shadow)
    rim_rgb: RGB
    fog_rgb: RGB
    fog_strength: float  # 0.0 .. 0.65
    shadow_alpha: float  # 0.18 .. 0.62
    practical_glow: float  # 0.0 (off) .. 1.0 (lamps/neon bright)
    sun_pos_norm: Tuple[float, float] = (0.72, 0.28)
    show_sun_disc: bool = True


LIGHTING_PRESETS: Dict[str, LightRig] = {
    "dawn": LightRig(
        "dawn", "Dawn",
        sky_top=(46, 62, 118), sky_mid=(146, 108, 148), sky_horizon=(248, 188, 146),
        ambient_mul=(0.92, 0.86, 0.94), ambient_add=(14, 8, 16),
        sun_dir_x=-0.82, sun_elevation=0.22, rim_rgb=(255, 206, 166), fog_rgb=(218, 178, 186),
        fog_strength=0.28, shadow_alpha=0.38, practical_glow=0.35, sun_pos_norm=(0.20, 0.36),
    ),
    "day": LightRig(
        "day", "Daylight",
        sky_top=(62, 134, 212), sky_mid=(126, 186, 236), sky_horizon=(212, 234, 248),
        ambient_mul=(1.02, 1.02, 1.00), ambient_add=(6, 8, 10),
        sun_dir_x=-0.25, sun_elevation=0.82, rim_rgb=(255, 250, 232), fog_rgb=(208, 226, 240),
        fog_strength=0.14, shadow_alpha=0.32, practical_glow=0.05, sun_pos_norm=(0.35, 0.14),
    ),
    "golden_hour": LightRig(
        "golden_hour", "Golden Hour",
        sky_top=(44, 54, 98), sky_mid=(166, 98, 92), sky_horizon=(255, 186, 112),
        ambient_mul=(1.06, 0.92, 0.78), ambient_add=(16, 6, 0),
        sun_dir_x=0.78, sun_elevation=0.26, rim_rgb=(255, 198, 120), fog_rgb=(235, 154, 108),
        fog_strength=0.22, shadow_alpha=0.45, practical_glow=0.42, sun_pos_norm=(0.78, 0.34),
    ),
    "dusk": LightRig(
        "dusk", "Dusk",
        sky_top=(24, 30, 68), sky_mid=(78, 54, 98), sky_horizon=(212, 118, 112),
        ambient_mul=(0.76, 0.70, 0.88), ambient_add=(6, 6, 18),
        sun_dir_x=0.88, sun_elevation=0.16, rim_rgb=(220, 148, 196), fog_rgb=(110, 86, 132),
        fog_strength=0.32, shadow_alpha=0.48, practical_glow=0.72, sun_pos_norm=(0.86, 0.42),
    ),
    "night": LightRig(
        "night", "Night",
        sky_top=(10, 16, 32), sky_mid=(18, 28, 52), sky_horizon=(36, 54, 84),
        ambient_mul=(0.50, 0.58, 0.78), ambient_add=(0, 4, 14),
        sun_dir_x=-0.55, sun_elevation=0.58, rim_rgb=(122, 196, 255), fog_rgb=(32, 48, 76),
        fog_strength=0.26, shadow_alpha=0.56, practical_glow=1.00, sun_pos_norm=(0.24, 0.18),
    ),
    "storm": LightRig(
        "storm", "Storm",
        sky_top=(18, 24, 34), sky_mid=(34, 44, 58), sky_horizon=(64, 78, 92),
        ambient_mul=(0.58, 0.64, 0.72), ambient_add=(2, 6, 10),
        sun_dir_x=-0.35, sun_elevation=0.45, rim_rgb=(148, 210, 232), fog_rgb=(74, 88, 102),
        fog_strength=0.42, shadow_alpha=0.50, practical_glow=0.95, sun_pos_norm=(0.50, 0.20),
        show_sun_disc=False,
    ),
    "lab_cool": LightRig(
        "lab_cool", "Lab Cool",
        sky_top=(16, 28, 40), sky_mid=(24, 42, 58), sky_horizon=(46, 78, 98),
        ambient_mul=(0.90, 0.98, 1.04), ambient_add=(2, 8, 12),
        sun_dir_x=0.45, sun_elevation=0.68, rim_rgb=(71, 216, 220), fog_rgb=(38, 66, 84),
        fog_strength=0.16, shadow_alpha=0.40, practical_glow=0.88, sun_pos_norm=(0.66, 0.18),
        show_sun_disc=False,
    ),
}


def build_sky_gradient(w: int, h: int, rig: LightRig, *, horizon_y: int) -> np.ndarray:
    """Fast vectorized 3-stop sky gradient + optional soft sun/moon disc."""
    yy = np.arange(h, dtype=np.float32)
    hy = max(1.0, float(horizon_y))
    u = np.clip(yy / hy, 0.0, 1.0)[:, None, None]
    top = np.asarray(rig.sky_top, dtype=np.float32)
    mid = np.asarray(rig.sky_mid, dtype=np.float32)
    hor = np.asarray(rig.sky_horizon, dtype=np.float32)
    grad = np.where(u < 0.55, top + (mid - top) * (u / 0.55), mid + (hor - mid) * ((u - 0.55) / 0.45))
    img = np.broadcast_to(grad, (h, w, 3)).astype(np.uint8).copy()
    if rig.show_sun_disc:
        sx = int(round(rig.sun_pos_norm[0] * w))
        sy = int(round(rig.sun_pos_norm[1] * hy))
        rad = 150 if rig.preset_id != "night" else 90
        y0, y1 = max(0, sy - rad), min(h, sy + rad)
        x0, x1 = max(0, sx - rad), min(w, sx + rad)
        if y1 > y0 and x1 > x0:
            gy, gx = np.ogrid[y0:y1, x0:x1]
            dist = np.sqrt((gx - sx) ** 2 + (gy - sy) ** 2) / float(rad)
            glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
            disc = np.clip((0.28 - dist) * 18.0, 0.0, 1.0)
            col = np.asarray(rig.rim_rgb, dtype=np.float32)
            patch = img[y0:y1, x0:x1].astype(np.float32)
            patch = patch + col * (0.45 * glow[..., None]) + np.array([255, 250, 240], dtype=np.float32) * (0.85 * disc[..., None])
            img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)
    return img


def apply_lighting_grade(img_rgb: np.ndarray, rig: LightRig, *, lightning_flash: float = 0.0) -> np.ndarray:
    """Apply consistent RGB multiply/add grade + atmospheric horizon lift + optional lightning pulse."""
    arr = img_rgb.astype(np.float32)
    mul = np.asarray(rig.ambient_mul, dtype=np.float32)
    add = np.asarray(rig.ambient_add, dtype=np.float32)
    arr = arr * mul + add
    if lightning_flash > 0.01:
        arr = arr + float(lightning_flash) * np.array([150.0, 185.0, 235.0], dtype=np.float32)
    return np.clip(arr, 0, 255).astype(np.uint8)


def compute_shadow_offset(rig: LightRig, subject_height_px: float) -> Tuple[float, float]:
    """Compute horizontal shadow throw `(dx, rx_scale)` directly from LightRig sun direction & elevation."""
    length_factor = max(0.25, min(1.85, (1.0 - rig.sun_elevation) * 1.9))
    # Sun on right (+x) throws shadow LEFT (-dx); sun on left (-x) throws shadow RIGHT (+dx)
    dx = -rig.sun_dir_x * subject_height_px * 0.14 * length_factor
    rx_scale = 1.0 + 0.45 * abs(rig.sun_dir_x) * length_factor
    return round(dx, 2), round(rx_scale, 3)


def draw_contact_shadow(
    img_rgb: np.ndarray,
    foot_x: float,
    ground_y: float,
    rig: LightRig,
    *,
    base_rx: float = 68.0,
    base_ry: float = 16.0,
    height_above_ground: float = 0.0,
    subject_height_px: float = 540.0,
) -> None:
    """Draw a soft directional contact shadow locked to the active LightRig (groundedness cue!)."""
    import cv2

    dx, rx_sc = compute_shadow_offset(rig, subject_height_px)
    h_fade = math.exp(-max(0.0, height_above_ground) / 280.0)
    rx = max(12, int(round(base_rx * rx_sc * (0.65 + 0.35 * h_fade))))
    ry = max(5, int(round(base_ry * (0.70 + 0.30 * h_fade))))
    cx = int(round(foot_x + dx * 0.45))
    cy = int(round(ground_y + 2))
    alpha = max(0.06, min(0.65, rig.shadow_alpha * h_fade))
    ov = img_rgb.copy()
    cv2.ellipse(ov, (cx, cy), (rx, ry), 0.0, 0, 360, (12, 16, 26), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img_rgb, 1.0 - alpha, 0.0, img_rgb)
    # Tight dark ambient-occlusion core directly under shoes when grounded
    if height_above_ground < 16.0:
        ov2 = img_rgb.copy()
        cv2.ellipse(ov2, (int(round(foot_x)), cy), (max(10, int(base_rx * 0.56)), max(4, int(base_ry * 0.48))), 0.0, 0, 360, (6, 8, 14), -1, cv2.LINE_AA)
        cv2.addWeighted(ov2, min(0.70, alpha * 1.15), img_rgb, 1.0 - min(0.70, alpha * 1.15), 0.0, img_rgb)

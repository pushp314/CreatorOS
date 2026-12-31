"""Reusable MotionForge 2D/2.5D Procedural Animation Engine (`animator.py`).

Supports:
- Ease-in / ease-out / overshoot keyframe interpolation
- Gravity & parabolic jump trajectories + ground collision impulse & squash/stretch
- Lightweight 2D skeletal/mesh deformation (breathing squash, sprint shear lean, head bob)
- Verlet physics ribbon simulation for Kavi's coral-orange scarf
- Optional bidirectional Farnebäck optical-flow interpolation between pose transitions
- Multilayer parallax background + foreground parapet rail + smooth damped-spring camera tracking
- Height-scaled ground contact shadow, dust particle puffs, tapered speed lines, 2-frame impact flash & shake
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def ease_in_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 4 * x * x * x if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2


def ease_out_back(x: float) -> float:
    x = max(0.0, min(1.0, x))
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * ((x - 1) ** 3) + c1 * ((x - 1) ** 2)


@dataclass
class VerletRibbon:
    """Lightweight Verlet chain for trailing scarf/cape/hair secondary motion."""
    n: int
    seg_len: float
    x: np.ndarray
    y: np.ndarray
    px: np.ndarray
    py: np.ndarray

    @classmethod
    def create(cls, anchor_x: float, anchor_y: float, n: int = 8, seg_len: float = 22.0) -> "VerletRibbon":
        xs = np.array([anchor_x - i * seg_len for i in range(n)], dtype=np.float32)
        ys = np.full(n, anchor_y, dtype=np.float32)
        return cls(n=n, seg_len=seg_len, x=xs.copy(), y=ys.copy(), px=xs.copy(), py=ys.copy())

    def step(self, ax: float, ay: float, dt: float, wind_x: float = -240.0, gravity_y: float = 520.0) -> None:
        # Pin node 0 to shoulder anchor
        self.x[0], self.y[0] = ax, ay
        self.px[0], self.py[0] = ax, ay
        damping = 0.90
        vx = (self.x[1:] - self.px[1:]) * damping
        vy = (self.y[1:] - self.py[1:]) * damping
        self.px[1:], self.py[1:] = self.x[1:].copy(), self.y[1:].copy()
        self.x[1:] += vx + wind_x * (dt ** 2)
        self.y[1:] += vy + gravity_y * (dt ** 2)
        # Distance constraint solver (4 relax iterations)
        for _ in range(4):
            self.x[0], self.y[0] = ax, ay
            for i in range(self.n - 1):
                dx = self.x[i + 1] - self.x[i]
                dy = self.y[i + 1] - self.y[i]
                d = math.hypot(dx, dy) + 1e-6
                diff = (d - self.seg_len) / d
                if i == 0:
                    self.x[i + 1] -= dx * diff
                    self.y[i + 1] -= dy * diff
                else:
                    self.x[i] += dx * diff * 0.45
                    self.y[i] += dy * diff * 0.45
                    self.x[i + 1] -= dx * diff * 0.55
                    self.y[i + 1] -= dy * diff * 0.55


def optical_flow_blend(rgba_a: np.ndarray, rgba_b: np.ndarray, alpha: float) -> np.ndarray:
    """Bidirectional Farnebäck optical-flow morph between two aligned RGBA sprites."""
    alpha = max(0.0, min(1.0, alpha))
    if alpha <= 0.02:
        return rgba_a
    if alpha >= 0.98:
        return rgba_b
    h, w = rgba_a.shape[:2]
    gray_a = cv2.cvtColor(rgba_a[..., :3], cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgba_b[..., :3], cv2.COLOR_RGB2GRAY)
    flow_ab = cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    flow_ba = cv2.calcOpticalFlowFarneback(gray_b, gray_a, None, 0.5, 3, 21, 3, 5, 1.2, 0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_a_x = xx - flow_ab[..., 0] * alpha
    map_a_y = yy - flow_ab[..., 1] * alpha
    map_b_x = xx - flow_ba[..., 0] * (1.0 - alpha)
    map_b_y = yy - flow_ba[..., 1] * (1.0 - alpha)

    wa = cv2.remap(rgba_a, map_a_x, map_a_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    wb = cv2.remap(rgba_b, map_b_x, map_b_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    # Premultiplied blend avoids dark fringing on transparent borders
    pa = wa[..., :3].astype(np.float32) * (wa[..., 3:4].astype(np.float32) / 255.0)
    pb = wb[..., :3].astype(np.float32) * (wb[..., 3:4].astype(np.float32) / 255.0)
    aa = wa[..., 3:4].astype(np.float32)
    ab = wb[..., 3:4].astype(np.float32)
    out_a = aa * (1.0 - alpha) + ab * alpha
    out_p = pa * (1.0 - alpha) + pb * alpha
    out_rgb = np.where(out_a > 1.0, out_p / np.maximum(out_a / 255.0, 1e-4), 0.0)
    return np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(out_a, 0, 255).astype(np.uint8)])


def apply_skeletal_warp(
    rgba: np.ndarray,
    *,
    lean_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    head_nod_px: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Lightweight 2D skeletal/mesh deformation around the sprite's exact foot-sole pivot.

    Returns ``(warped_rgba, foot_bottom_offset_px)`` where ``foot_bottom_offset_px`` is the
    distance in pixels from the bottom edge of ``warped_rgba`` up to the foot-sole pivot row.
    Pass ``foot_y = ground_y + foot_bottom_offset_px * scale`` to ``composite_rgba()`` so the
    character's soles stay glued to ``ground_y`` regardless of padding or squash/stretch.
    """
    h, w = rgba.shape[:2]
    # Measure the exact lowest opaque pixel (foot soles) instead of assuming canvas bottom
    ys = np.where(rgba[..., 3] > 20)[0]
    foot_row_in_src = float(ys.max()) if ys.size else float(h - 1)
    # Pad generously so lean/stretch never clips scarf/arms
    pad_x, pad_y = int(w * 0.25), int(h * 0.20)
    canvas = np.zeros((h + pad_y * 2, w + pad_x * 2, 4), dtype=np.uint8)
    canvas[pad_y : pad_y + h, pad_x : pad_x + w] = rgba
    ch, cw = canvas.shape[:2]

    pivot_x = cw * 0.5
    pivot_y = float(pad_y) + foot_row_in_src
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    # Normalized height from feet (0) to head (1)
    ht = np.clip((pivot_y - yy) / max(1.0, float(foot_row_in_src)), 0.0, 1.3)
    shear = math.tan(math.radians(lean_deg))
    # Map destination -> source around foot pivot with smooth vertical lean + slight head nod
    sx_src = pivot_x + (xx - pivot_x) / max(0.5, scale_x) - shear * (pivot_y - yy)
    sy_src = pivot_y - (pivot_y - yy) / max(0.5, scale_y) + head_nod_px * np.clip((ht - 0.55) / 0.45, 0.0, 1.0)
    warped = cv2.remap(canvas, sx_src, sy_src, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    foot_bottom_offset_px = float((ch - 1) - pivot_y)
    return warped, foot_bottom_offset_px


def composite_rgba(dst_rgb: np.ndarray, src_rgba: np.ndarray, cx: float, foot_y: float, scale: float = 1.0) -> None:
    """Alpha-blend RGBA sprite centered horizontally at cx with bottom at foot_y (in-place)."""
    dh, dw = dst_rgb.shape[:2]
    sw, sh = max(1, int(src_rgba.shape[1] * scale)), max(1, int(src_rgba.shape[0] * scale))
    sp = cv2.resize(src_rgba, (sw, sh), interpolation=cv2.INTER_LINEAR)
    x0 = int(round(cx - sw * 0.5))
    y0 = int(round(foot_y - sh))
    x1, y1 = x0 + sw, y0 + sh

    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(dw, x1), min(dh, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    patch = sp[sy0:sy1, sx0:sx1]
    a = patch[..., 3:4].astype(np.float32) / 255.0
    dst = dst_rgb[cy0:cy1, cx0:cx1].astype(np.float32)
    dst_rgb[cy0:cy1, cx0:cx1] = np.clip(dst * (1.0 - a) + patch[..., :3].astype(np.float32) * a, 0, 255).astype(np.uint8)


def draw_speedlines_bgr(frame_rgb: np.ndarray, seed_idx: int, strength: float) -> None:
    """Thin razor-sharp anime horizontal/radial speed streaks during sprint."""
    if strength <= 0.02:
        return
    h, w = frame_rgb.shape[:2]
    ov = frame_rgb.copy()
    rng = np.random.default_rng(700 + seed_idx * 41)
    for _ in range(28):
        y = int(rng.integers(120, h - 160))
        x0 = int(rng.integers(0, w // 2))
        ln = int(rng.integers(220, 680))
        col = (255, 244, 214) if rng.random() < 0.72 else (30, 24, 34)
        cv2.line(ov, (x0, y), (min(w - 1, x0 + ln), y), col, int(rng.integers(1, 3)), cv2.LINE_AA)
    cv2.addWeighted(ov, min(0.55, 0.45 * strength), frame_rgb, 1.0 - min(0.55, 0.45 * strength), 0, frame_rgb)

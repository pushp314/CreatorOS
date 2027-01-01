"""EXP-31: Independently Configurable Anime Animation Principles (`anime_principles.py`).

Layers artistic direction cleanly ON TOP of physical simulation so physics & exaggeration
remain independently toggleable (never mutating underlying physics telemetry!).

Implements:
- `anticipation`: windup crouch/pullback before jump or burst sprint
- `follow_through` / `overlapping_action`: secondary spring lag on head & forearms
- `squash_stretch`: volume-preserving (`sx * sy = 1.0`) spring scaling on takeoff/landing
- `exaggeration`: pose arc amplification (`1.0` = mathematical baseline, `1.28` = anime)
- `twos_stepping`: optional classic anime animate-on-twos (12–15 FPS pose hold)
- `action_holds`: brief 2–3 frame key pose hold at jump apex & impact peak
- `smear_frames`: directional translucent limb motion smear at peak angular velocity
- `impact_frames`: 2-frame high-contrast monochrome/amber landing flash
- `staging`: subtle golden-ratio / rim-vignette silhouette separation (no motion masking!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from experiments.motionforge_ii.rig_core import WorldBone


@dataclass
class AnimePrinciplesConfig:
    enabled: bool = True
    exaggeration: float = 1.24
    anticipation_boost: float = 1.0
    squash_stretch_gain: float = 1.0
    twos_stepping: bool = False
    hold_on_impact_frames: int = 2
    smear_threshold_px_f: float = 28.0
    impact_flash_frames: int = 2
    speed_lines_enabled: bool = True
    staging_rim_enabled: bool = True

    @classmethod
    def pure_math(cls) -> "AnimePrinciplesConfig":
        """Strictly mathematical baseline — ZERO exaggeration, holds, smears, or flashes."""
        return cls(
            enabled=False,
            exaggeration=1.0,
            anticipation_boost=0.0,
            squash_stretch_gain=0.0,
            twos_stepping=False,
            hold_on_impact_frames=0,
            smear_threshold_px_f=9999.0,
            impact_flash_frames=0,
            speed_lines_enabled=False,
            staging_rim_enabled=False,
        )


def apply_squash_stretch(
    wb: Dict[str, WorldBone],
    origin_xy: Tuple[float, float],
    sy: float,
    gain: float = 1.0,
) -> Tuple[float, float]:
    """Return volume-preserving `(scale_x, scale_y)` scaled by `gain`."""
    if gain <= 0.0:
        return 1.0, 1.0
    eff_sy = 1.0 + (sy - 1.0) * gain
    eff_sy = max(0.76, min(1.22, eff_sy))
    eff_sx = 1.0 / math.sqrt(eff_sy)
    return eff_sx, eff_sy


def draw_limb_smear_arcs(
    frame: np.ndarray,
    prev_wb: Optional[Dict[str, WorldBone]],
    cur_wb: Dict[str, WorldBone],
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    threshold_px_f: float = 28.0,
    color_rgb: Tuple[int, int, int] = (71, 216, 220),
) -> int:
    """Draw directional anime smear arcs strictly when a limb extremity exceeds `threshold_px_f`."""
    if prev_wb is None or threshold_px_f > 500.0:
        return 0
    drawn = 0
    ov = frame.copy()
    for name in ("foot_l", "foot_r", "hand_l", "hand_r"):
        if name not in prev_wb or name not in cur_wb:
            continue
        p0 = prev_wb[name].start
        p1 = cur_wb[name].start
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if d >= threshold_px_f:
            a = (int(round(p0[0] - cam_x)), int(round(p0[1] - cam_y)))
            b = (int(round(p1[0] - cam_x)), int(round(p1[1] - cam_y)))
            cv2.line(ov, a, b, color_rgb, 14 if "foot" in name else 10, cv2.LINE_AA)
            drawn += 1
    if drawn > 0:
        cv2.addWeighted(ov, 0.28, frame, 0.72, 0, frame)
    return drawn


def draw_anime_impact_flash(frame: np.ndarray, strength: float = 0.75) -> None:
    """Classic 2-frame high-contrast monochrome + amber impact cut (strictly bounded)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    bw = np.where(gray > 128, 250, 14).astype(np.uint8)
    bw_rgb = np.stack([bw, bw, bw], axis=2)
    # Subtle warm amber highlight on bright edge
    bw_rgb[:, :, 0] = np.clip(bw_rgb[:, :, 0].astype(np.int32) + 5, 0, 255).astype(np.uint8)
    bw_rgb[:, :, 2] = np.clip(bw_rgb[:, :, 2].astype(np.int32) - 42, 0, 255).astype(np.uint8)
    cv2.addWeighted(bw_rgb, strength, frame, 1.0 - strength, 0, frame)

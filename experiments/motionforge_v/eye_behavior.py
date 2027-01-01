"""EXP-45: Natural Eye Movement, Blinking, Head-Eye Coordination & Microexpressions (`eye_behavior.py`).

All microexpressions are **designed character performance cues**, NOT psychological claims.
Features:
- Fast ballistic saccades (2-3 frames) & calm micro-fixation drift
- Smooth pursuit, speaker lock, object attention, thinking gaze aversion
- Natural seeded asymmetric blinks (2.6-5.0s intervals) + surprise blink suppression + gaze-shift blink coupling
- Eye-leads-head coordination (~120-260 ms head follow)
- Subtle microexpression overlay pulses (`brow_flash`, `eye_widen`, `mouth_tension`, `smile_suppress`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.motionforge_v.facial_rig import FacialController

def _cl(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass
class MicroExpressionCue:
    start_s: float
    duration_s: float
    kind: str  # "brow_flash" | "eye_widen" | "mouth_tension" | "smile_suppress" | "hesitation"
    strength: float = 0.55


class EyeGazeController:
    """Deterministic gaze, saccade, head-follow, asymmetric blink, and microexpression engine."""

    def __init__(self, *, seed: int = 2027, blink_min_s: float = 2.6, blink_max_s: float = 4.9) -> None:
        self.rng = np.random.default_rng(seed)
        self.blink_min_s = blink_min_s
        self.blink_max_s = blink_max_s
        self.pupil_x = 0.0
        self.pupil_y = 0.0
        self.target_x = 0.0
        self.target_y = 0.0
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.next_blink_s = float(self.rng.uniform(1.1, 2.3))
        self.blink_timer = -1.0
        self.blink_count = 0
        self.gaze_errors: List[float] = []
        self.mode = "fixation"

    def set_gaze_target(self, tx: float, ty: float, *, mode: str = "fixation", trigger_blink_on_big_shift: bool = True) -> None:
        """Set normalized gaze goal in `[-1, 1]`. Big jumps optionally couple a natural blink!"""
        ntx, nty = _cl(tx, -1.0, 1.0), _cl(ty, -1.0, 1.0)
        shift = math.hypot(ntx - self.target_x, nty - self.target_y)
        self.target_x, self.target_y = ntx, nty
        self.mode = mode
        if trigger_blink_on_big_shift and shift > 0.72 and self.blink_timer < 0.0:
            self.blink_timer = 0.0
            self.blink_count += 1

    def trigger_blink(self) -> None:
        if self.blink_timer < 0.0:
            self.blink_timer = 0.0
            self.blink_count += 1

    def step(
        self,
        dt: float,
        t_s: float,
        *,
        suppress_blink: bool = False,
        thinking_aversion: bool = False,
    ) -> dict:
        gx_t, gy_t = self.target_x, self.target_y
        if thinking_aversion:
            # Subtle brief cognitive look up-and-away while recalling/pondering!
            gx_t = _cl(gx_t - 0.55)
            gy_t = _cl(gy_t - 0.42)
        else:
            # Tiny non-distracting organic fixation micro-drift
            gx_t = _cl(gx_t + math.sin(t_s * 1.9) * 0.035)
            gy_t = _cl(gy_t + math.cos(t_s * 1.3) * 0.025)

        # Ballistic saccade (fast ~2-3 frame eye jump!) vs smooth pursuit
        eye_rate = 18.0 if self.mode in ("saccade", "speaker_lock") else 6.5
        ke = 1.0 - math.exp(-eye_rate * dt)
        self.pupil_x += (gx_t - self.pupil_x) * ke
        self.pupil_y += (gy_t - self.pupil_y) * ke

        # Head follows eyes with ~120-260 ms natural lag!
        kh = 1.0 - math.exp(-3.6 * dt)
        self.head_yaw += (gx_t * 10.0 - self.head_yaw) * kh
        self.head_pitch += (gy_t * 6.0 - self.head_pitch) * kh

        self.gaze_errors.append(round(math.hypot(self.pupil_x - gx_t, self.pupil_y - gy_t), 4))

        # Natural seeded asymmetric blinking (suppress during peak shock/surprise!)
        if not suppress_blink and self.blink_timer < 0.0 and t_s >= self.next_blink_s:
            self.blink_timer = 0.0
            self.blink_count += 1
            self.next_blink_s = t_s + float(self.rng.uniform(self.blink_min_s, self.blink_max_s))

        lid_l = lid_r = 0.0
        if self.blink_timer >= 0.0:
            self.blink_timer += dt
            dur = 0.165
            if self.blink_timer >= dur:
                self.blink_timer = -1.0
            else:
                u = self.blink_timer / dur
                # Fast close (0..0.38), brief hold, soft reopen (0.50..1.0)
                if u < 0.38:
                    v = u / 0.38
                elif u < 0.50:
                    v = 1.0
                else:
                    v = max(0.0, 1.0 - (u - 0.50) / 0.50)
                # Subtle 0.05-frame asymmetry looks far less robotic than identical lids!
                lid_l = _cl(v, 0.0, 1.0)
                lid_r = _cl(v * 0.96 + (0.04 if v > 0.1 else 0.0), 0.0, 1.0)

        return {
            "pupil_x": round(self.pupil_x, 3),
            "pupil_y": round(self.pupil_y, 3),
            "lid_upper_l": round(lid_l, 3),
            "lid_upper_r": round(lid_r, 3),
            "head_yaw_deg": round(self.head_yaw, 2),
            "head_pitch_deg": round(self.head_pitch, 2),
        }

    def apply_microexpressions(self, ctrl: FacialController, t_s: float, cues: List[MicroExpressionCue]) -> FacialController:
        """Overlay brief 0.15-0.35s designed performance micro-beats cleanly."""
        for cue in cues:
            if cue.start_s <= t_s <= cue.start_s + cue.duration_s:
                u = (t_s - cue.start_s) / max(1e-4, cue.duration_s)
                env = math.sin(u * math.pi) * cue.strength
                if cue.kind == "brow_flash":
                    ctrl.brow_l_y -= 0.48 * env
                    ctrl.brow_r_y -= 0.42 * env
                elif cue.kind == "eye_widen":
                    ctrl.eye_open_l += 0.18 * env
                    ctrl.eye_open_r += 0.18 * env
                elif cue.kind == "mouth_tension":
                    ctrl.mouth_width -= 0.16 * env
                    ctrl.mouth_curve -= 0.22 * env
                elif cue.kind == "smile_suppress":
                    ctrl.mouth_curve *= (1.0 - 0.72 * env)
                elif cue.kind == "hesitation":
                    ctrl.brow_l_tilt -= 10.0 * env
                    ctrl.brow_r_tilt += 10.0 * env
                    ctrl.pupil_x -= 0.35 * env
        return ctrl.clamped()

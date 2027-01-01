"""EXP-42: 15-Preset Reusable Expression & Blendshape Mixer (`expressions.py`).

Supports:
- 15 distinct presets tuned for subtle believable acting (avoiding exaggerated cartoon spam!)
- Adjustable intensity (`0.0..1.0`: low `0.30`, medium `0.65`, high `1.00`)
- Layered mixed expressions (e.g. `0.65 * happy + 0.35 * embarrassed`)
- Smooth transition curves (`ease_in_out_cubic`, `spring_settle`, `snap_attack`)
- Interruption blending (zero popping when switching mid-transition!)
- Per-frame max controller jump telemetry
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from experiments.motionforge_v.facial_rig import FacialController, lerp_controller

EXPRESSION_NAMES: Tuple[str, ...] = (
    "neutral", "happy", "sad", "angry", "fearful",
    "surprised", "confused", "curious", "disgusted", "excited",
    "embarrassed", "worried", "determined", "tired", "amused",
)

# Full-intensity (1.0) offsets around neutral baseline — carefully tuned for subtle anime realism!
_PRESET_DELTAS: Dict[str, dict] = {
    "neutral":     {},
    "happy":       {"brow_l_y": -0.25, "brow_r_y": -0.25, "brow_l_tilt": -4, "brow_r_tilt": 4, "lid_lower_l": 0.22, "lid_lower_r": 0.22, "eye_open_l": 0.96, "eye_open_r": 0.96, "mouth_curve": 0.88, "mouth_width": 1.08, "cheek_lift": 0.32, "cheek_blush": 0.24, "head_pitch_deg": -2.5},
    "sad":         {"brow_l_y": 0.20, "brow_r_y": 0.20, "brow_l_tilt": -18, "brow_r_tilt": 18, "lid_upper_l": 0.30, "lid_upper_r": 0.30, "pupil_y": 0.30, "mouth_curve": -0.78, "mouth_width": 0.88, "head_pitch_deg": 6.5, "head_roll_deg": -3.5},
    "angry":       {"brow_l_y": 0.58, "brow_r_y": 0.58, "brow_l_tilt": 20, "brow_r_tilt": -20, "lid_upper_l": 0.24, "lid_upper_r": 0.24, "eye_open_l": 0.86, "eye_open_r": 0.86, "mouth_curve": -0.68, "mouth_width": 0.92, "head_pitch_deg": 3.5},
    "fearful":     {"brow_l_y": -0.70, "brow_r_y": -0.70, "brow_l_tilt": -16, "brow_r_tilt": 16, "eye_open_l": 1.24, "eye_open_r": 1.24, "mouth_curve": -0.55, "mouth_open": 0.35, "mouth_width": 0.94, "jaw_drop": 0.28, "head_pitch_deg": -3.0},
    "surprised":   {"brow_l_y": -0.92, "brow_r_y": -0.92, "eye_open_l": 1.30, "eye_open_r": 1.30, "mouth_open": 0.56, "mouth_width": 0.62, "jaw_drop": 0.45, "viseme": "OH", "head_pitch_deg": -4.0},
    "confused":    {"brow_l_y": -0.62, "brow_r_y": 0.32, "brow_l_tilt": -10, "brow_r_tilt": -12, "lid_upper_r": 0.20, "pupil_x": 0.25, "pupil_y": -0.20, "mouth_curve": -0.28, "mouth_width": 0.82, "head_roll_deg": 8.5},
    "curious":     {"brow_l_y": -0.58, "brow_r_y": 0.14, "brow_l_tilt": -12, "brow_r_tilt": 4, "eye_open_l": 1.12, "eye_open_r": 1.06, "pupil_x": 0.12, "mouth_curve": 0.22, "mouth_width": 0.90, "head_roll_deg": -6.0, "head_pitch_deg": -2.0},
    "disgusted":   {"brow_l_y": 0.42, "brow_r_y": 0.42, "brow_l_tilt": 14, "brow_r_tilt": -10, "lid_upper_l": 0.34, "lid_upper_r": 0.28, "lid_lower_l": 0.38, "lid_lower_r": 0.38, "mouth_curve": -0.65, "mouth_width": 0.78, "head_roll_deg": -4.5, "head_yaw_deg": -5.0},
    "excited":     {"brow_l_y": -0.62, "brow_r_y": -0.62, "brow_l_tilt": -6, "brow_r_tilt": 6, "eye_open_l": 1.16, "eye_open_r": 1.16, "mouth_curve": 0.88, "mouth_open": 0.34, "mouth_width": 1.05, "cheek_blush": 0.34, "cheek_lift": 0.36, "jaw_drop": 0.20, "viseme": "AA"},
    "embarrassed": {"brow_l_y": -0.25, "brow_r_y": -0.25, "brow_l_tilt": -15, "brow_r_tilt": 15, "lid_upper_l": 0.22, "lid_upper_r": 0.22, "pupil_x": -0.45, "pupil_y": 0.20, "mouth_curve": 0.34, "mouth_width": 0.78, "cheek_blush": 0.88, "head_roll_deg": 5.5, "head_yaw_deg": -6.0},
    "worried":     {"brow_l_y": -0.42, "brow_r_y": -0.42, "brow_l_tilt": -19, "brow_r_tilt": 19, "lid_upper_l": 0.16, "lid_upper_r": 0.16, "mouth_curve": -0.52, "mouth_width": 0.86, "head_pitch_deg": 3.0, "pupil_x": 0.18},
    "determined":  {"brow_l_y": 0.38, "brow_r_y": 0.38, "brow_l_tilt": 14, "brow_r_tilt": -14, "lid_upper_l": 0.18, "lid_upper_r": 0.18, "eye_open_l": 0.90, "eye_open_r": 0.90, "mouth_curve": 0.08, "mouth_width": 0.95, "head_pitch_deg": 2.5},
    "tired":       {"brow_l_y": 0.24, "brow_r_y": 0.24, "brow_l_tilt": -8, "brow_r_tilt": 8, "lid_upper_l": 0.56, "lid_upper_r": 0.56, "eye_open_l": 0.82, "eye_open_r": 0.82, "mouth_curve": -0.25, "mouth_width": 0.85, "head_pitch_deg": 7.5, "head_roll_deg": -5.0},
    "amused":      {"brow_l_y": -0.35, "brow_r_y": 0.10, "brow_l_tilt": -8, "brow_r_tilt": 2, "lid_lower_l": 0.18, "lid_lower_r": 0.18, "lid_upper_l": 0.10, "lid_upper_r": 0.10, "mouth_curve": 0.68, "mouth_width": 1.02, "cheek_lift": 0.24, "cheek_blush": 0.20, "head_roll_deg": 4.0},
}


def build_expression(name: str, intensity: float = 0.70) -> FacialController:
    """Create a bounded `FacialController` for any of the 15 presets scaled by `intensity`."""
    if name not in _PRESET_DELTAS:
        raise ValueError(f"Unknown expression preset: {name!r} (valid: {EXPRESSION_NAMES})")
    k = max(0.0, min(1.0, float(intensity)))
    d = _PRESET_DELTAS[name]
    base = FacialController(expression_label=name)
    for field_name, target_val in d.items():
        if field_name == "viseme":
            if k >= 0.45:
                base.viseme = str(target_val)
            continue
        cur = float(getattr(base, field_name))
        setattr(base, field_name, cur + (float(target_val) - cur) * k)
    return base.clamped()


def compose_expressions(layers: Dict[str, float]) -> FacialController:
    """Blend multiple weighted expressions (e.g. `{'happy': 0.65, 'embarrassed': 0.35}`)."""
    if not layers:
        return FacialController(expression_label="neutral")
    total_w = sum(max(0.0, w) for w in layers.values())
    if total_w <= 1e-6:
        return FacialController(expression_label="neutral")
    acc = FacialController()
    top_name = max(layers.items(), key=lambda kv: kv[1])[0]
    first = True
    cum = 0.0
    for name, w in layers.items():
        ww = max(0.0, float(w))
        if ww <= 1e-6:
            continue
        ex = build_expression(name, min(1.0, ww))
        if first:
            acc = ex
            cum = ww
            first = False
        else:
            acc = lerp_controller(acc, ex, ww / (cum + ww))
            cum += ww
    acc.expression_label = top_name if len(layers) == 1 else f"mix:{top_name}"
    return acc.clamped()


def _eval_curve(u: float, curve: str) -> float:
    u = max(0.0, min(1.0, u))
    if curve == "snap_attack":
        return 1.0 - (1.0 - u) ** 3
    if curve == "spring_settle":
        if u >= 1.0:
            return 1.0
        return 1.0 - math.exp(-5.2 * u) * math.cos(u * math.pi * 2.2)
    # ease_in_out_cubic default
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


class ExpressionMixer:
    """Smooth stateful transition controller with zero popping on mid-blend interruptions!"""

    def __init__(self, initial: str = "neutral", intensity: float = 0.7) -> None:
        self.current = build_expression(initial, intensity)
        self.src = self.current
        self.target = self.current
        self.elapsed = 1.0
        self.duration = 0.28
        self.curve = "ease_in_out_cubic"
        self.max_frame_jump = 0.0
        self.prev = self.current

    def transition_to(self, preset_or_ctrl: str | FacialController, *, intensity: float = 0.75, duration_s: float = 0.30, curve: str = "ease_in_out_cubic") -> None:
        self.src = self.current
        self.target = build_expression(preset_or_ctrl, intensity) if isinstance(preset_or_ctrl, str) else preset_or_ctrl.clamped()
        self.elapsed = 0.0
        self.duration = max(0.05, float(duration_s))
        self.curve = curve

    def step(self, dt: float) -> FacialController:
        self.prev = self.current
        self.elapsed += dt
        u = _eval_curve(self.elapsed / self.duration, self.curve)
        self.current = lerp_controller(self.src, self.target, u)
        self.max_frame_jump = max(self.max_frame_jump, self.current.max_diff(self.prev))
        return self.current

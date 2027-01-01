"""EXP-44: Continuous 6D Emotional State & Performance Controller (`emotion_engine.py`).

Important framing: `(valence, arousal, confidence, tension, attention, engagement)` are
**controllable animation design parameters**, NOT objective psychological measurements.

Provides:
- Smooth persistence & exponential decay toward calm neutral
- Mixed emotional states (e.g. happy + slightly nervous!)
- Mapping from 6D state -> facial controller offsets + posture/gesture parameters
- Deterministic multi-stage transition scenarios
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from experiments.motionforge_v.facial_rig import FacialController

def _c(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass
class EmotionState:
    valence: float = 0.0     # -1 (negative) .. +1 (positive)
    arousal: float = 0.15    # 0 (calm/sleepy) .. +1 (energized/shocked)
    confidence: float = 0.50 # 0 (hesitant) .. +1 (assured)
    tension: float = 0.10    # 0 (relaxed) .. +1 (tense/angry/worried)
    attention: float = 0.55  # 0 (distracted) .. +1 (locked focus)
    engagement: float = 0.50 # 0 (detached) .. +1 (expressive/involved)

    def to_tuple(self) -> Tuple[float, ...]:
        return (self.valence, self.arousal, self.confidence, self.tension, self.attention, self.engagement)


EMOTION_TARGETS: Dict[str, EmotionState] = {
    "neutral":      EmotionState(0.05, 0.16, 0.55, 0.08, 0.55, 0.45),
    "curious":      EmotionState(0.30, 0.48, 0.58, 0.18, 0.92, 0.80),
    "surprised":    EmotionState(0.15, 0.92, 0.40, 0.45, 0.98, 0.88),
    "happy":        EmotionState(0.84, 0.62, 0.78, 0.05, 0.72, 0.85),
    "embarrassed":  EmotionState(0.28, 0.58, 0.18, 0.55, 0.42, 0.62),
    "worried":      EmotionState(-0.56, 0.52, 0.22, 0.78, 0.76, 0.68),
    "relieved":     EmotionState(0.62, 0.26, 0.72, 0.04, 0.60, 0.68),
    "disappointed": EmotionState(-0.62, 0.18, 0.30, 0.25, 0.40, 0.30),
    "angry":        EmotionState(-0.78, 0.82, 0.75, 0.95, 0.88, 0.75),
    "calm":         EmotionState(0.25, 0.10, 0.72, 0.02, 0.55, 0.50),
    "nervous_happy":EmotionState(0.55, 0.65, 0.28, 0.58, 0.72, 0.78),
}


class EmotionalStateController:
    """Critically smoothed 6D emotion dynamics with persistence & subtle neutral recovery."""

    def __init__(self, initial: str = "neutral", *, decay_rate: float = 0.08, response_speed: float = 4.2) -> None:
        self.state = EmotionState(*EMOTION_TARGETS[initial].to_tuple())
        self.target = EmotionState(*EMOTION_TARGETS[initial].to_tuple())
        self.neutral = EMOTION_TARGETS["neutral"]
        self.decay_rate = float(decay_rate)
        self.response_speed = float(response_speed)
        self.label = initial
        self.history: list = []

    def set_emotion(self, name_or_state: str | EmotionState, *, mix_with: str | None = None, mix_ratio: float = 0.0) -> None:
        base = EMOTION_TARGETS[name_or_state] if isinstance(name_or_state, str) else name_or_state
        if mix_with is not None and mix_ratio > 0.0:
            sec = EMOTION_TARGETS[mix_with]
            r = _c(mix_ratio, 0.0, 1.0)
            self.target = EmotionState(
                valence=base.valence * (1 - r) + sec.valence * r,
                arousal=base.arousal * (1 - r) + sec.arousal * r,
                confidence=base.confidence * (1 - r) + sec.confidence * r,
                tension=base.tension * (1 - r) + sec.tension * r,
                attention=base.attention * (1 - r) + sec.attention * r,
                engagement=base.engagement * (1 - r) + sec.engagement * r,
            )
            self.label = f"{name_or_state}+{mix_with}"
        else:
            self.target = EmotionState(*base.to_tuple())
            self.label = name_or_state if isinstance(name_or_state, str) else "custom"

    def step(self, dt: float, *, allow_decay: bool = False) -> EmotionState:
        if allow_decay:
            kd = 1.0 - math.exp(-self.decay_rate * dt)
            self.target = EmotionState(
                *[t + (n - t) * kd for t, n in zip(self.target.to_tuple(), self.neutral.to_tuple())]
            )
        k = 1.0 - math.exp(-self.response_speed * dt)
        self.state = EmotionState(
            *[c + (t - c) * k for c, t in zip(self.state.to_tuple(), self.target.to_tuple())]
        )
        self.history.append((round(self.state.valence, 3), round(self.state.arousal, 3), round(self.state.tension, 3)))
        return self.state

    def to_facial_controller(self) -> FacialController:
        """Map continuous 6D animation variables -> subtle, organic facial parameters!"""
        s = self.state
        brow_y = -0.58 * s.arousal * (1.0 - 0.55 * s.tension) + 0.36 * s.tension * (0.4 - s.valence)
        brow_tilt = 14.0 * s.tension * (-s.valence) - 5.0 * s.valence * (1.0 - s.tension)
        asym = 0.25 * max(0.0, s.attention - 0.65) * (1.0 - s.tension)
        smile = _c(s.valence * (0.55 + 0.45 * s.engagement), -0.85, 0.92)
        eye_open = _c(0.88 + 0.30 * s.arousal - 0.14 * (1.0 - s.attention), 0.78, 1.28)
        blush = _c(0.75 * s.tension * max(0.0, 0.55 - s.confidence), 0.0, 0.85)
        lid_lo = _c(0.38 * max(0.0, s.valence), 0.0, 0.50)
        return FacialController(
            brow_l_y=brow_y - asym, brow_r_y=brow_y + asym * 0.4,
            brow_l_tilt=brow_tilt, brow_r_tilt=-brow_tilt * (0.6 if asym > 0.05 else 1.0),
            lid_lower_l=lid_lo, lid_lower_r=lid_lo,
            eye_open_l=eye_open, eye_open_r=eye_open,
            mouth_curve=smile, mouth_width=0.92 + 0.20 * max(0.0, smile),
            cheek_blush=blush, cheek_lift=max(0.0, s.valence * 0.5),
            head_pitch_deg=-3.5 * s.arousal + 5.0 * (1.0 - s.confidence),
            head_roll_deg=6.0 * asym * 2.0,
            expression_label=self.label,
        ).clamped()

    def to_body_posture(self) -> dict:
        s = self.state
        return {
            "lean_deg": round(3.5 * (s.attention - 0.4) - 4.0 * (1.0 - s.confidence), 2),
            "shoulder_tension": round(s.tension, 3),
            "gesture_amp": round(0.4 + 0.85 * s.arousal * s.engagement, 3),
        }

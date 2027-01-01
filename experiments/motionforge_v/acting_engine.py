"""EXP-46 & EXP-50: Natural Acting Patterns, Gesture Coordination & Priority Timeline (`acting_engine.py`).

Unifies face, head gestures (nods/shakes/tilts), posture lean, shoulder tension, and lip sync
using a deterministic **priority-resolved PerformanceTimeline** so concurrent animation commands
NEVER conflict:
  1. `base_emotion` (6D continuous state)
  2. `listening_reaction` (delayed conversational response)
  3. `acting_pattern` (curious, confident, nervous, happy, disappointed)
  4. `dialogue_expression` (scripted beat override)
  5. `microexpression` (brief glint)
  6. `viseme_mouth` (phoneme + silence-gated lip sync — mouth channels ONLY!)
  7. `blink_override` (upper eyelid closure — never blocks mouth/brows!)

Character-agnostic & JSON-exportable for VoiceForge / SceneForge / StoryForge / DirectorForge.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from experiments.motionforge_v.emotion_engine import EmotionalStateController
from experiments.motionforge_v.expressions import ExpressionMixer, build_expression
from experiments.motionforge_v.eye_behavior import EyeGazeController, MicroExpressionCue
from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, lerp_controller

# Editable animation design patterns (NOT rigid universal human psychology rules!)
ACTING_PATTERNS: Dict[str, dict] = {
    "neutral":      {"head_roll": 0.0, "head_pitch": 0.0, "nod_amp": 0.0, "shake_amp": 0.0, "lean_deg": 0.0, "gesture_amp": 0.30, "expression": "neutral", "intensity": 0.35},
    "curious":      {"head_roll": -7.5, "head_pitch": -2.0, "nod_amp": 1.8, "shake_amp": 0.0, "lean_deg": 4.2, "gesture_amp": 0.55, "expression": "curious", "intensity": 0.68},
    "confident":    {"head_roll": 0.0, "head_pitch": -1.5, "nod_amp": 2.2, "shake_amp": 0.0, "lean_deg": 1.5, "gesture_amp": 0.72, "expression": "determined", "intensity": 0.52},
    "nervous":      {"head_roll": 5.0, "head_pitch": 3.5, "nod_amp": 0.0, "shake_amp": 2.4, "lean_deg": -2.8, "gesture_amp": 0.38, "expression": "worried", "intensity": 0.58},
    "happy":        {"head_roll": 3.5, "head_pitch": -2.2, "nod_amp": 3.2, "shake_amp": 0.0, "lean_deg": 2.5, "gesture_amp": 0.85, "expression": "happy", "intensity": 0.76},
    "disappointed": {"head_roll": -4.5, "head_pitch": 7.0, "nod_amp": 0.0, "shake_amp": 1.5, "lean_deg": -3.5, "gesture_amp": 0.22, "expression": "sad", "intensity": 0.62},
}


@dataclass
class CharacterPerformanceProfile:
    character_id: str
    facial_rig_config_path: str
    voice_provider: str
    voice_id: str
    voice_speed: float = 1.0
    default_emotion: str = "neutral"
    blink_interval_s: Tuple[float, float] = (2.6, 4.9)
    reaction_delay_s: float = 0.26
    extension_hooks: Dict[str, str] = field(default_factory=lambda: {
        "voiceforge": "swap audio synthesis provider via voice_provider/voice_id",
        "sceneforge": "attach PerformanceTimeline to InteractiveScene entity",
        "storyforge": "author DialogueTurn + emotion beats declaratively in JSON",
        "directorforge": "drive wide/OTS/close-up cuts from active speaker turns",
    })

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path


class PerformanceTimeline:
    """Priority-resolved single-character performance engine (decoupled from rendering!)."""

    def __init__(self, rig_cfg: FacialRigConfig, *, seed: int = 2027, initial_emotion: str = "neutral") -> None:
        self.rig_cfg = rig_cfg
        self.emotion = EmotionalStateController(initial_emotion)
        self.expr = ExpressionMixer(initial_emotion, 0.5)
        self.eyes = EyeGazeController(seed=seed)
        self.micro_cues: List[MicroExpressionCue] = []
        self.pattern_name = "neutral"
        self.nod_trigger_s = -10.0
        self.shake_trigger_s = -10.0
        self.conflict_events = 0

    def trigger_nod(self, t_s: float) -> None:
        self.nod_trigger_s = t_s

    def trigger_shake(self, t_s: float) -> None:
        self.shake_trigger_s = t_s

    def set_acting_pattern(self, name: str, *, duration_s: float = 0.35) -> None:
        if name not in ACTING_PATTERNS:
            raise ValueError(f"Unknown acting pattern: {name}")
        self.pattern_name = name
        pat = ACTING_PATTERNS[name]
        self.expr.transition_to(pat["expression"], intensity=pat["intensity"], duration_s=duration_s)

    def evaluate_frame(
        self,
        dt: float,
        t_s: float,
        *,
        viseme: str = "X",
        mouth_open: float = 0.0,
        mouth_width_override: Optional[float] = None,
        jaw_drop_override: Optional[float] = None,
        is_speaking: bool = False,
        thinking_aversion: bool = False,
        suppress_blink: bool = False,
        expression_override: Optional[FacialController] = None,
    ) -> Tuple[FacialController, dict]:
        # Layer 1: Continuous 6D Emotion baseline
        self.emotion.step(dt)
        ctrl = self.emotion.to_facial_controller()
        posture = self.emotion.to_body_posture()

        # Layer 2/3/4: ExpressionMixer / acting pattern / scripted dialogue expression
        ex_ctrl = expression_override if expression_override is not None else self.expr.step(dt)
        ctrl = lerp_controller(ctrl, ex_ctrl, 0.72)

        pat = ACTING_PATTERNS[self.pattern_name]
        ctrl.head_roll_deg += pat["head_roll"] * 0.45
        ctrl.head_pitch_deg += pat["head_pitch"] * 0.45
        # Discrete nod / shake impulse envelopes!
        if 0.0 <= t_s - self.nod_trigger_s <= 0.65:
            u = (t_s - self.nod_trigger_s) / 0.65
            ctrl.head_pitch_deg += math.sin(u * math.pi * 2.0) * 8.5 * (1.0 - u)
        if 0.0 <= t_s - self.shake_trigger_s <= 0.75:
            u = (t_s - self.shake_trigger_s) / 0.75
            ctrl.head_yaw_deg += math.sin(u * math.pi * 3.0) * 11.0 * (1.0 - u)

        # Layer 5: Microexpression pulses
        ctrl = self.eyes.apply_microexpressions(ctrl, t_s, self.micro_cues)

        # Layer 6: Viseme mouth (ONLY overrides mouth/jaw when character is actively speaking!)
        if is_speaking and mouth_open > 0.03:
            ctrl.viseme = viseme
            ctrl.mouth_open = mouth_open
            if mouth_width_override is not None:
                ctrl.mouth_width = mouth_width_override
            ctrl.jaw_drop = jaw_drop_override if jaw_drop_override is not None else mouth_open * 0.65
        elif not is_speaking:
            # Strict listener mouth lock: keep mouth closed on expression curve unless surprised!
            if ctrl.expression_label not in ("surprised", "excited", "fearful"):
                ctrl.viseme = "X"
                ctrl.mouth_open = 0.0
                ctrl.jaw_drop = 0.0

        # Layer 7: Eye gaze + asymmetric blink override (never clobbers mouth/brows!)
        eye = self.eyes.step(dt, t_s, suppress_blink=suppress_blink, thinking_aversion=thinking_aversion)
        ctrl.pupil_x = eye["pupil_x"]
        ctrl.pupil_y = eye["pupil_y"]
        ctrl.lid_upper_l = max(ctrl.lid_upper_l, eye["lid_upper_l"])
        ctrl.lid_upper_r = max(ctrl.lid_upper_r, eye["lid_upper_r"])
        ctrl.head_yaw_deg += eye["head_yaw_deg"] * 0.45
        ctrl.head_pitch_deg += eye["head_pitch_deg"] * 0.35

        body_meta = {
            "lean_deg": round(posture["lean_deg"] + pat["lean_deg"] * 0.5, 2),
            "shoulder_tension": posture["shoulder_tension"],
            "gesture_amp": round((posture["gesture_amp"] + pat["gesture_amp"]) * 0.5, 3),
            "pattern": self.pattern_name,
        }
        return ctrl.clamped(), body_meta

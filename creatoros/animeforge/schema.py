"""AnimeForge Schemas — 10-skill foundational curriculum, WalkSkillParams & SkillArtifact."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Phase AF-04 foundational 10-skill curriculum (in exact prompt order)
FOUNDATIONAL_CURRICULUM_10: List[Dict[str, str]] = [
    {"index": "1", "skill_id": "idle_breathing", "category": "locomotion", "status": "existing_reusable", "notes": "Verified breathing curve in MF2/MF3; formal skill extraction queued."},
    {"index": "2", "skill_id": "blinking", "category": "facial", "status": "existing_reusable", "notes": "Verified asymmetric blink controller in MF5 eye_behavior.py."},
    {"index": "3", "skill_id": "head_turning", "category": "facial", "status": "existing_partial", "notes": "2D yaw/pitch tilt exists; multi-view head parts pending."},
    {"index": "4", "skill_id": "walking", "category": "locomotion", "status": "active_genesis", "notes": "First controlled AnimeForge Genesis learning cycle (AF-WALK-00..10)."},
    {"index": "5", "skill_id": "running", "category": "locomotion", "status": "planned", "notes": "Next locomotion curriculum skill after walking review."},
    {"index": "6", "skill_id": "stopping_naturally", "category": "locomotion", "status": "active_coupled", "notes": "Deceleration & planted-foot stop validated inside AF-WALK-08 & transfer T4."},
    {"index": "7", "skill_id": "jumping_landing", "category": "locomotion", "status": "existing_reusable", "notes": "Gravity arc + landing crouch exist in MF2/MF3; formal optimization queued."},
    {"index": "8", "skill_id": "arm_reaching", "category": "interaction", "status": "existing_reusable", "notes": "2-bone arm IK verified in MF4 interaction.py; reused in AF-06 scene."},
    {"index": "9", "skill_id": "emotional_expression_transition", "category": "facial", "status": "existing_reusable", "notes": "15 expressions + cubic/spring ExpressionMixer verified in MF5."},
    {"index": "10", "skill_id": "drawing_sword", "category": "combat", "status": "planned", "notes": "Requires prop-socket sheath attachment + anticipation/smear poses (CombatForge)."},
]


@dataclass
class WalkSkillParams:
    """14 explicit, measurable, proportion-independent walking parameters.

    All distances are normalized by leg length (`L_leg = thigh + shin`) or `scale`, so the
    exact same skill JSON transfers cleanly across characters of different heights and rigs!
    """

    use_ik: bool = False
    use_world_lock: bool = False
    pelvis_drop_enabled: bool = False
    stride_leg_ratio: float = 0.44       # total stride = ratio * L_leg (at cruise walk)
    duty_factor: float = 0.50            # fraction of cycle foot spends planted (human walk ~0.58-0.62)
    lift_leg_ratio: float = 0.13         # peak swing clearance = ratio * L_leg
    heel_strike_deg: float = 0.0         # negative = toe up on landing
    toe_off_deg: float = 0.0             # positive = heel up on push-off
    sole_pivot_comp: bool = False        # lift ankle during heel/toe roll so sole never penetrates floor
    hip_bob_ratio: float = 0.0           # peak vertical weight-transfer amplitude / L_leg
    torso_lean_deg: float = 2.0          # average forward pitch
    torso_bob_deg: float = 0.0           # double-frequency torso counter-bob amplitude
    pelvis_tilt_deg: float = 0.0         # hip pitch rock per stride
    head_lag_phase: float = 0.0          # phase lag (0..0.25) stabilizing head during walk
    arm_swing_deg: float = 12.0          # opposing upper-arm swing amplitude
    arm_phase_lag: float = 0.0           # natural delay of arm peak behind opposite leg (0..0.15)
    elbow_flex_deg: float = 16.0         # base elbow bend + swing whip
    stop_decel_s: float = 0.0            # 0 = hard snap stop; >0 = smooth decel ramp to planted halt

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WalkSkillParams":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def with_updates(self, **kwargs: Any) -> "WalkSkillParams":
        d = self.to_dict()
        d.update(kwargs)
        return WalkSkillParams.from_dict(d)


@dataclass
class SkillArtifact:
    """Versioned, reusable, validated animation skill artifact persisted in `skill_library/`."""

    skill_id: str
    category: str
    version: str
    status: str  # "CANDIDATE" | "VALIDATED_SKILL" | "REJECTED"
    params: Dict[str, Any]
    source_experiment_id: str
    baseline_experiment_id: str
    git_commit: str
    auto_score: float
    baseline_auto_score: float
    human_score: Optional[float] = None
    transfer_checks: Dict[str, Any] = field(default_factory=dict)
    known_limitations: List[str] = field(default_factory=list)
    notes: str = ""
    mechanism: str = "controlled_parameter_optimization_and_code_fix"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillArtifact":
        return cls(**d)

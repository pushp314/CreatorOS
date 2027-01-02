"""SF-05: Spatial Continuity & Shot-Sequence Validator (ground lock, bounds, props, light consistency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from creatoros.sceneforge.lighting import LIGHTING_PRESETS
from creatoros.sceneforge.schema import SceneSpec


@dataclass(frozen=True)
class ContinuityIssue:
    severity: str  # "error" | "warn"
    code: str
    message: str


def validate_scene_continuity(
    scene: SceneSpec,
    *,
    lighting_id: str | None = None,
    characters: List[Tuple[str, float, float]] | None = None,  # (cid, foot_x, foot_y)
    cam_x: float = 0.0,
) -> List[ContinuityIssue]:
    """Validate single-scene spatial invariants: bounds, ground-plane lock, and prop overlaps."""
    issues: List[ContinuityIssue] = []
    lid = lighting_id or scene.default_lighting
    if lid not in LIGHTING_PRESETS:
        issues.append(ContinuityIssue("error", "unknown_lighting", f"Lighting preset '{lid}' does not exist"))

    if cam_x < -40.0 or cam_x > max(0.0, scene.world_width_px - scene.canvas_width_px) + 40.0:
        issues.append(ContinuityIssue("warn", "cam_out_of_bounds", f"cam_x={cam_x:.1f} exceeds world width {scene.world_width_px}"))

    gy = float(scene.ground.ground_y_px)
    for cid, fx, fy in (characters or []):
        if abs(fy - gy) > 2.5:
            issues.append(ContinuityIssue("error", "ground_drift", f"Character '{cid}' foot_y={fy:.1f} != ground_y={gy:.1f}"))
        if fx < scene.ground.left_bound_px or fx > scene.ground.right_bound_px:
            issues.append(ContinuityIssue("warn", "char_out_of_bounds", f"Character '{cid}' x={fx:.1f} outside ground bounds"))

    # Check overlapping ground-level solid props on the same layer
    ground_props = [p for p in scene.props if not p.emissive and abs(p.y_px - gy) <= 4.0 and p.kind not in ("monitor", "neon_sign")]
    for i in range(len(ground_props)):
        for j in range(i + 1, len(ground_props)):
            a, b = ground_props[i], ground_props[j]
            if a.layer != b.layer:
                continue
            dx = abs(a.x_px - b.x_px)
            min_sep = 0.5 * (a.width_px + b.width_px) * 0.85
            if dx < min_sep:
                issues.append(ContinuityIssue("warn", "prop_overlap", f"Props '{a.prop_id}' and '{b.prop_id}' overlap (dx={dx:.1f} < {min_sep:.1f})"))
    return issues


def validate_shot_sequence_continuity(shots: List[Dict[str, str]]) -> List[ContinuityIssue]:
    """Detect sudden unmotivated lighting flips between consecutive shots inside the same scene."""
    issues: List[ContinuityIssue] = []
    for i in range(1, len(shots)):
        prev, cur = shots[i - 1], shots[i]
        if prev.get("scene_id") != cur.get("scene_id"):
            continue
        p_rig = LIGHTING_PRESETS.get(prev.get("lighting", ""))
        c_rig = LIGHTING_PRESETS.get(cur.get("lighting", ""))
        if not p_rig or not c_rig:
            continue
        if p_rig.sun_dir_x * c_rig.sun_dir_x < -0.25 and not cur.get("allow_light_flip"):
            issues.append(ContinuityIssue(
                "warn",
                "light_flip",
                f"Shot {i-1}->{i} in '{cur['scene_id']}' flipped sun direction ({p_rig.preset_id} -> {c_rig.preset_id})",
            ))
    return issues

"""Modular 2D Hierarchical Skeletal Rig & Multi-Solver IK Library (`rig_core.py`).

Pure NumPy/stdlib, zero external dependencies, deterministic, MIT-clean.
Supports:
- Parent-child bone hierarchy with local & world-space 2D transforms
- Configurable bone lengths & strict joint rotation limits (clamped in local space)
- Three IK solvers for direct benchmarking:
  1. Analytical Two-Bone IK (law of cosines, exact & O(1))
  2. FABRIK (Forward And Backward Reaching IK, Aristidou & Lasenby 2011) with angle limits
  3. CCD (Cyclic Coordinate Descent) with per-joint limit clamping
- Shortest-angle keyframe interpolation & multi-pose weighted blending
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Vec2 = Tuple[float, float]


def wrap_deg(angle: float) -> float:
    """Wrap angle to [-180, 180)."""
    return ((angle + 180.0) % 360.0) - 180.0


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_angle_deg(a: float, b: float, t: float) -> float:
    diff = wrap_deg(b - a)
    return a + diff * t


def ease_in_out_cubic(x: float) -> float:
    x = clamp(x, 0.0, 1.0)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_cubic(x: float) -> float:
    x = clamp(x, 0.0, 1.0)
    return 1.0 - ((1.0 - x) ** 3)


def ease_in_cubic(x: float) -> float:
    x = clamp(x, 0.0, 1.0)
    return x * x * x


@dataclass(frozen=True)
class BoneDef:
    """Static definition of one bone in a 2D skeletal hierarchy."""
    name: str
    parent: Optional[str]
    length: float
    # Offset in parent's local frame (relative to parent joint origin, before bone rotation)
    local_offset: Vec2 = (0.0, 0.0)
    rest_local_deg: float = 0.0
    min_local_deg: float = -180.0
    max_local_deg: float = 180.0
    z_order: int = 0
    sprite_key: Optional[str] = None
    # Visual joint orientation offset (sprite pixels drawn downward = +90 deg in screen Y-down coords)
    sprite_offset_deg: float = 0.0


@dataclass
class WorldBone:
    """Evaluated world-space transform of a single bone (screen space: +X right, +Y down)."""
    name: str
    start: Vec2
    end: Vec2
    world_deg: float
    local_deg: float
    length: float
    z_order: int
    sprite_key: Optional[str]


@dataclass
class Pose:
    """Animatable pose: root offset + per-bone local rotation deltas (degrees relative to rest)."""
    root_pos: Vec2 = (0.0, 0.0)
    angles_deg: Dict[str, float] = field(default_factory=dict)
    scale_x: float = 1.0
    scale_y: float = 1.0

    def copy(self) -> "Pose":
        return Pose(
            root_pos=(self.root_pos[0], self.root_pos[1]),
            angles_deg=dict(self.angles_deg),
            scale_x=self.scale_x,
            scale_y=self.scale_y,
        )


def blend_poses(a: Pose, b: Pose, t: float) -> Pose:
    """Shortest-angle blend between two poses (t in [0, 1])."""
    t = clamp(t, 0.0, 1.0)
    keys = set(a.angles_deg.keys()) | set(b.angles_deg.keys())
    out_angles = {
        k: lerp_angle_deg(a.angles_deg.get(k, 0.0), b.angles_deg.get(k, 0.0), t)
        for k in keys
    }
    return Pose(
        root_pos=(lerp(a.root_pos[0], b.root_pos[0], t), lerp(a.root_pos[1], b.root_pos[1], t)),
        angles_deg=out_angles,
        scale_x=lerp(a.scale_x, b.scale_x, t),
        scale_y=lerp(a.scale_y, b.scale_y, t),
    )


def solve_two_bone_ik(
    root: Vec2,
    target: Vec2,
    len1: float,
    len2: float,
    *,
    bend_sign: int = -1,
    min_elbow_deg: float = 4.0,
    max_elbow_deg: float = 155.0,
) -> Tuple[float, float, Vec2, float]:
    """Analytical law-of-cosines 2-bone IK in screen coords (+X right, +Y down).

    For a right-facing human leg: thigh hangs downward (+90 deg), knee bends backward
    (shin angle > thigh angle -> positive bend_sign=+1 for leg knee; negative -1 for elbow!).
    Returns ``(upper_world_deg, lower_local_deg, mid_joint_xy, end_error_px)``.
    """
    dx = target[0] - root[0]
    dy = target[1] - root[1]
    dist_raw = math.hypot(dx, dy)
    min_reach = max(1e-3, abs(len1 - len2) + 0.5)
    max_reach = max(min_reach + 0.1, len1 + len2 - 0.5)
    dist = clamp(dist_raw, min_reach, max_reach)

    base_angle = math.atan2(dy, dx)
    # Law of cosines for interior angle at root (alpha) and knee/elbow exterior bend (beta)
    cos_a = clamp((len1 * len1 + dist * dist - len2 * len2) / (2.0 * len1 * dist), -1.0, 1.0)
    alpha = math.acos(cos_a)
    cos_b = clamp((len1 * len1 + len2 * len2 - dist * dist) / (2.0 * len1 * len2), -1.0, 1.0)
    interior_knee = math.acos(cos_b)
    flex_deg = clamp(180.0 - math.degrees(interior_knee), min_elbow_deg, max_elbow_deg)
    signed_flex = flex_deg * (1.0 if bend_sign >= 0 else -1.0)

    upper_rad = base_angle - math.copysign(alpha, bend_sign if bend_sign != 0 else 1)
    upper_deg = math.degrees(upper_rad)
    mid_x = root[0] + math.cos(upper_rad) * len1
    mid_y = root[1] + math.sin(upper_rad) * len1
    lower_rad = math.radians(upper_deg + signed_flex)
    end_x = mid_x + math.cos(lower_rad) * len2
    end_y = mid_y + math.sin(lower_rad) * len2
    err = math.hypot(end_x - target[0], end_y - target[1])
    return upper_deg, signed_flex, (mid_x, mid_y), err


def solve_fabrik(
    root: Vec2,
    target: Vec2,
    lengths: List[float],
    *,
    bend_sign: int = 1,
    iterations: int = 8,
    tol: float = 0.25,
) -> Tuple[List[float], List[Vec2], float]:
    """Iterative FABRIK solver for arbitrary N-bone planar chains (screen Y-down coords).

    Returns ``(world_angles_deg, joint_positions, end_error_px)``.
    """
    n = len(lengths)
    # Initialize slightly bent toward bend_sign so straight singularities break cleanly
    pts: List[List[float]] = [[root[0], root[1]]]
    cur_ang = math.pi * 0.5
    for i, ln in enumerate(lengths):
        offset = 0.08 * bend_sign if i == 0 else -0.08 * bend_sign
        a = cur_ang + offset
        pts.append([pts[-1][0] + math.cos(a) * ln, pts[-1][1] + math.sin(a) * ln])

    total_len = sum(lengths)
    dist_rt = math.hypot(target[0] - root[0], target[1] - root[1])
    if dist_rt >= total_len - 1e-3:
        ang = math.atan2(target[1] - root[1], target[0] - root[0])
        pts = [[root[0], root[1]]]
        for ln in lengths:
            pts.append([pts[-1][0] + math.cos(ang) * ln, pts[-1][1] + math.sin(ang) * ln])
    else:
        for _ in range(iterations):
            # Forward reaching (end -> root)
            pts[n] = [target[0], target[1]]
            for i in range(n - 1, -1, -1):
                dx = pts[i][0] - pts[i + 1][0]
                dy = pts[i][1] - pts[i + 1][1]
                d = math.hypot(dx, dy) + 1e-8
                lam = lengths[i] / d
                pts[i] = [pts[i + 1][0] + dx * lam, pts[i + 1][1] + dy * lam]
            # Backward reaching (root -> end)
            pts[0] = [root[0], root[1]]
            for i in range(n):
                dx = pts[i + 1][0] - pts[i][0]
                dy = pts[i + 1][1] - pts[i][1]
                d = math.hypot(dx, dy) + 1e-8
                lam = lengths[i] / d
                pts[i + 1] = [pts[i][0] + dx * lam, pts[i][1] + dy * lam]
            # Gentle hinge enforcement on 2-bone chain so knee bends consistently
            if n == 2:
                a0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
                a1 = math.atan2(pts[2][1] - pts[1][1], pts[2][0] - pts[1][0])
                rel = wrap_deg(math.degrees(a1 - a0))
                if (bend_sign > 0 and rel < 0) or (bend_sign < 0 and rel > 0):
                    # Mirror mid joint across root->end chord
                    ex, ey = pts[2][0] - pts[0][0], pts[2][1] - pts[0][1]
                    el = math.hypot(ex, ey) + 1e-8
                    ux, uy = ex / el, ey / el
                    mx, my = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
                    proj = mx * ux + my * uy
                    px, py = pts[0][0] + ux * proj, pts[0][1] + uy * proj
                    pts[1] = [2 * px - pts[1][0], 2 * py - pts[1][1]]
            if math.hypot(pts[n][0] - target[0], pts[n][1] - target[1]) <= tol:
                break

    world_angles = [math.degrees(math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])) for i in range(n)]
    err = math.hypot(pts[n][0] - target[0], pts[n][1] - target[1])
    return world_angles, [(p[0], p[1]) for p in pts], err


def solve_ccd(
    root: Vec2,
    target: Vec2,
    lengths: List[float],
    limits_deg: List[Tuple[float, float]],
    *,
    init_local_deg: Optional[List[float]] = None,
    iterations: int = 12,
    tol: float = 0.25,
) -> Tuple[List[float], List[Vec2], float]:
    """Cyclic Coordinate Descent (CCD) planar IK with strict per-joint local angle limits."""
    n = len(lengths)
    local_deg = list(init_local_deg) if init_local_deg else [90.0 if i == 0 else 15.0 for i in range(n)]

    def _fk(angles: List[float]) -> List[Vec2]:
        pts: List[Vec2] = [root]
        w_ang = 0.0
        for i in range(n):
            w_ang += angles[i]
            rad = math.radians(w_ang)
            pts.append((pts[-1][0] + math.cos(rad) * lengths[i], pts[-1][1] + math.sin(rad) * lengths[i]))
        return pts

    for _ in range(iterations):
        pts = _fk(local_deg)
        if math.hypot(pts[n][0] - target[0], pts[n][1] - target[1]) <= tol:
            break
        for i in range(n - 1, -1, -1):
            pts = _fk(local_deg)
            cur_end = pts[n]
            jpos = pts[i]
            a_cur = math.atan2(cur_end[1] - jpos[1], cur_end[0] - jpos[0])
            a_tgt = math.atan2(target[1] - jpos[1], target[0] - jpos[0])
            delta = wrap_deg(math.degrees(a_tgt - a_cur))
            lo, hi = limits_deg[i]
            local_deg[i] = clamp(local_deg[i] + delta, lo, hi)

    pts = _fk(local_deg)
    world_angles = [math.degrees(math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])) for i in range(n)]
    err = math.hypot(pts[n][0] - target[0], pts[n][1] - target[1])
    return world_angles, pts, err


class Skeleton2D:
    """Hierarchical 2D skeleton with local clamping, FK evaluation, and world-space queries."""

    def __init__(self, bones: List[BoneDef]) -> None:
        self.bones: List[BoneDef] = list(bones)
        self.by_name: Dict[str, BoneDef] = {b.name: b for b in bones}
        if len(self.by_name) != len(self.bones):
            raise ValueError("Duplicate bone names in skeleton definition")
        # Validate parent-before-child topological ordering
        seen = set()
        for b in self.bones:
            if b.parent is not None and b.parent not in seen:
                raise ValueError(f"Bone {b.name!r} appears before parent {b.parent!r}")
            seen.add(b.name)

    def evaluate_fk(self, pose: Pose, *, origin: Vec2 = (0.0, 0.0), facing: int = 1) -> Dict[str, WorldBone]:
        """Evaluate hierarchical world-space transforms for all bones with strict clamping."""
        out: Dict[str, WorldBone] = {}
        sx = pose.scale_x * (1.0 if facing >= 0 else -1.0)
        sy = pose.scale_y
        for b in self.bones:
            raw_local = b.rest_local_deg + pose.angles_deg.get(b.name, 0.0)
            clamped_local = clamp(raw_local, b.min_local_deg, b.max_local_deg)
            if b.parent is None:
                start = (origin[0] + pose.root_pos[0] * sx, origin[1] + pose.root_pos[1] * sy)
                world_deg = clamped_local
            else:
                pb = out[b.parent]
                p_rad = math.radians(pb.world_deg)
                # Keep child joint welded exactly to parent end (scale local_offset identically to bone length)
                ox, oy = b.local_offset[0], b.local_offset[1]
                c, s = math.cos(p_rad), math.sin(p_rad)
                start = (pb.start[0] + ox * c - oy * s, pb.start[1] + ox * s + oy * c)
                world_deg = pb.world_deg + clamped_local
            w_rad = math.radians(world_deg)
            eff_len = b.length
            end = (start[0] + math.cos(w_rad) * eff_len, start[1] + math.sin(w_rad) * eff_len)
            out[b.name] = WorldBone(
                name=b.name,
                start=start,
                end=end,
                world_deg=world_deg,
                local_deg=clamped_local,
                length=eff_len,
                z_order=b.z_order,
                sprite_key=b.sprite_key,
            )
        return out

    def max_joint_disconnect_px(self, evaluated: Dict[str, WorldBone]) -> float:
        """Verify parent-child bone connectivity: child start must match parent end when offset=(0, parent.len)."""
        worst = 0.0
        for b in self.bones:
            if b.parent is None:
                continue
            pb_def = self.by_name[b.parent]
            # Direct chain links specify local_offset=(pb_def.length, 0) along parent's X axis
            if abs(b.local_offset[1]) < 1e-3 and abs(b.local_offset[0] - pb_def.length) < 1e-3:
                pb = evaluated[b.parent]
                cb = evaluated[b.name]
                d = math.hypot(cb.start[0] - pb.end[0], cb.start[1] - pb.end[1])
                if d > worst:
                    worst = d
        return worst


def build_kavi_skeleton(scale: float = 0.86) -> Skeleton2D:
    """Create Kavi's 17-bone anatomical 2D skeleton (screen Y-down, right-facing rest pose).

    Bone lengths match `pose_neutral.png` (342x859) scaled uniformly by `scale`.
    Chain convention: parent's local +X runs from joint start -> joint end.
    - Pelvis rests at -90 deg (points upward to torso)
    - Limbs rest near +90 deg (hang downward toward floor)
    """
    s = scale
    # Measured anatomical lengths from pose_neutral.png (342x859)
    torso_len = 248.0 * s      # pelvis (442) -> neck base (145)
    neck_len = 28.0 * s        # neck base -> head base
    head_len = 112.0 * s       # chin -> hair crown
    upper_arm_len = 114.0 * s  # shoulder -> elbow
    lower_arm_len = 94.0 * s   # elbow -> wrist
    hand_len = 66.0 * s        # wrist -> fingertips
    thigh_len = 158.0 * s      # hip -> knee
    shin_len = 166.0 * s       # knee -> ankle
    foot_len = 86.0 * s        # ankle -> toe

    bones = [
        # Root -> Pelvis (origin at hip center in world space)
        BoneDef("root", None, 0.0, (0.0, 0.0), 0.0, -45.0, 45.0, z_order=0, sprite_key=None),
        BoneDef("pelvis", "root", 0.0, (0.0, 0.0), -90.0, -130.0, -50.0, z_order=20, sprite_key=None),
        # Torso extends UP along pelvis (-90 deg)
        BoneDef("torso", "pelvis", torso_len, (0.0, 0.0), 0.0, -35.0, 45.0, z_order=22, sprite_key="torso"),
        # Neck & Head extend UP from torso end (shoulder line ~ 212*s along torso)
        BoneDef("neck", "torso", neck_len, (torso_len * 0.96, 0.0), 0.0, -25.0, 25.0, z_order=24, sprite_key=None),
        BoneDef("head", "neck", head_len, (neck_len, 0.0), 0.0, -32.0, 32.0, z_order=26, sprite_key="head"),

        # Left Arm (far / back arm, lower z_order) — offset slightly back on shoulder line
        BoneDef("upper_arm_l", "torso", upper_arm_len, (torso_len * 0.80, -8.0 * s), 180.0, 55.0, 305.0, z_order=5, sprite_key="upper_arm_l"),
        BoneDef("lower_arm_l", "upper_arm_l", lower_arm_len, (upper_arm_len, 0.0), 0.0, -145.0, -2.0, z_order=6, sprite_key="lower_arm_l"),
        BoneDef("hand_l", "lower_arm_l", hand_len, (lower_arm_len, 0.0), 0.0, -45.0, 45.0, z_order=7, sprite_key="hand_l"),

        # Left Leg (far / back leg, lower z_order)
        BoneDef("upper_leg_l", "root", thigh_len, (-14.0 * s, 0.0), 90.0, -25.0, 175.0, z_order=10, sprite_key="upper_leg_l"),
        BoneDef("lower_leg_l", "upper_leg_l", shin_len, (thigh_len, 0.0), 0.0, 2.0, 152.0, z_order=11, sprite_key="lower_leg_l"),
        BoneDef("foot_l", "lower_leg_l", foot_len, (shin_len, 0.0), -90.0, -135.0, -42.0, z_order=12, sprite_key="foot_l"),

        # Right Leg (near / front leg, higher z_order)
        BoneDef("upper_leg_r", "root", thigh_len, (14.0 * s, 0.0), 90.0, -25.0, 175.0, z_order=30, sprite_key="upper_leg_r"),
        BoneDef("lower_leg_r", "upper_leg_r", shin_len, (thigh_len, 0.0), 0.0, 2.0, 152.0, z_order=31, sprite_key="lower_leg_r"),
        BoneDef("foot_r", "lower_leg_r", foot_len, (shin_len, 0.0), -90.0, -135.0, -42.0, z_order=32, sprite_key="foot_r"),

        # Right Arm (near / front arm, highest z_order)
        BoneDef("upper_arm_r", "torso", upper_arm_len, (torso_len * 0.80, 8.0 * s), 180.0, 55.0, 305.0, z_order=40, sprite_key="upper_arm_r"),
        BoneDef("lower_arm_r", "upper_arm_r", lower_arm_len, (upper_arm_len, 0.0), 0.0, -145.0, -2.0, z_order=41, sprite_key="lower_arm_r"),
        BoneDef("hand_r", "lower_arm_r", hand_len, (lower_arm_len, 0.0), 0.0, -45.0, 45.0, z_order=42, sprite_key="hand_r"),
    ]
    return Skeleton2D(bones)

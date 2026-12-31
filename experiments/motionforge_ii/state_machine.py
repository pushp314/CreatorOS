"""8-State Animation State Machine, Motion Blending & Ground-Locked Foot IK (`state_machine.py`).

States:
    idle, walk, run, jump_prep, takeoff, airborne, landing, recovery

Features:
- Validated transition graph & timed pose blending (zero popping!)
- Stride phase driven directly by world displacement `dx` so grounded feet stay locked to the
  rooftop (vastly reducing foot sliding compared to pure open-loop time-based cycling).
- Supports toggling `use_foot_ik=False` (FK baseline) vs `use_foot_ik=True` (Analytical 2-Bone IK)
  on identical motion trajectories for controlled MF2-B comparison!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from experiments.motionforge_ii.rig_core import (
    Pose,
    Skeleton2D,
    Vec2,
    blend_poses,
    clamp,
    ease_in_out_cubic,
    solve_two_bone_ik,
)

ALL_STATES = (
    "idle",
    "walk",
    "run",
    "jump_prep",
    "takeoff",
    "airborne",
    "landing",
    "recovery",
)

# Valid FSM transitions (prevents teleporting from e.g. airborne -> walk without landing)
ALLOWED_TRANSITIONS = {
    "idle": {"idle", "walk", "run", "jump_prep"},
    "walk": {"walk", "idle", "run", "jump_prep"},
    "run": {"run", "walk", "idle", "jump_prep"},
    "jump_prep": {"jump_prep", "takeoff", "idle"},
    "takeoff": {"takeoff", "airborne"},
    "airborne": {"airborne", "landing"},
    "landing": {"landing", "recovery", "walk", "run"},
    "recovery": {"recovery", "idle", "walk", "run", "jump_prep"},
}


@dataclass
class FrameRigResult:
    state: str
    prev_state: str
    blend_weight: float
    pose: Pose
    hip_world: Vec2
    foot_l_world: Vec2
    foot_r_world: Vec2
    foot_l_grounded: bool
    foot_r_grounded: bool
    joint_disconnect_px: float
    ik_error_px: float


def _fk_leg_angles_from_ik(
    hip_xy: Vec2,
    target_xy: Vec2,
    thigh_len: float,
    shin_len: float,
    *,
    knee_forward: bool = True,
) -> Tuple[float, float, float]:
    """Solve 2-bone analytical leg IK relative to Skeleton2D rest (+90 deg hanging down).

    In screen coords (+X right, +Y down), a right-facing knee bends FORWARD (+X), meaning
    shin angle > thigh angle (positive local knee flexion): ``bend_sign = +1``!
    """
    upper_w, lower_loc, _, err = solve_two_bone_ik(
        hip_xy,
        target_xy,
        thigh_len,
        shin_len,
        bend_sign=1 if knee_forward else -1,
        min_elbow_deg=4.0,
        max_elbow_deg=142.0,
    )
    # Rest thigh angle is +90 deg -> local delta = upper_w - 90
    thigh_delta = upper_w - 90.0
    knee_delta = lower_loc
    return clamp(thigh_delta, -98.0, 72.0), clamp(knee_delta, 4.0, 142.0), err


def _stance_swing_foot(phase: float, stride_len: float, lift_h: float, ground_y: float, center_x: float) -> Tuple[Vec2, bool]:
    """One foot cycle over phase in [0, 1):
    - [0.0, 0.5): STANCE — planted on ground sliding rearward relative to moving hip
    - [0.5, 1.0): SWING  — lifted smoothly in a parabolic arc moving forward
    """
    p = phase % 1.0
    if p < 0.5:
        u = p / 0.5
        # Linear rearward plant matches constant world speed -> ZERO foot sliding!
        fx = center_x + stride_len * 0.5 - stride_len * u
        return (fx, ground_y), True
    u = (p - 0.5) / 0.5
    fx = center_x - stride_len * 0.5 + stride_len * ease_in_out_cubic(u)
    fy = ground_y - lift_h * math.sin(math.pi * u)
    return (fx, fy), False


class AnimationStateMachine:
    """Deterministic 8-state character FSM with cross-fade pose blending."""

    def __init__(self, skel: Skeleton2D, *, ground_y: float = 1507.0, scale: float = 0.86) -> None:
        self.skel = skel
        self.ground_y = ground_y
        self.scale = scale
        self.thigh_len = skel.by_name["upper_leg_l"].length
        self.shin_len = skel.by_name["lower_leg_l"].length
        self.ankle_to_sole = 82.0 * scale
        self.stand_hip_h = (self.thigh_len + self.shin_len) * 0.94 + self.ankle_to_sole

        self.state = "idle"
        self.prev_state = "idle"
        self.state_time = 0.0
        self.blend_dur = 0.16
        self.blend_t = 1.0
        self.last_pose = self._build_state_pose("idle", 0.0, 0.0, 340.0, ground_y, 0.0, True)[0]
        self.stride_phase = 0.0
        self._last_step_half = -1

    def request_state(self, new_state: str, *, blend_s: float = 0.16, force: bool = False) -> bool:
        if new_state not in ALL_STATES:
            raise ValueError(f"Unknown FSM state: {new_state!r}")
        if new_state == self.state:
            return False
        if not force and new_state not in ALLOWED_TRANSITIONS[self.state]:
            return False
        self.prev_state = self.state
        self.state = new_state
        self.state_time = 0.0
        self.blend_dur = max(0.01, blend_s)
        self.blend_t = 0.0
        return True

    def _build_state_pose(
        self,
        state: str,
        t: float,
        phase: float,
        world_x: float,
        phys_y: float,
        vy: float,
        use_foot_ik: bool,
    ) -> Tuple[Pose, Vec2, bool, bool, float]:
        """Compute target rig Pose + hip position + ground contacts for a single FSM state."""
        s = self.scale
        p = Pose()
        foot_l_g = True
        foot_r_g = True
        ik_err = 0.0
        hip_x = world_x
        hip_y = phys_y - self.stand_hip_h

        if state == "idle":
            breath = math.sin(t * 2.6)
            p.scale_y = 1.0 + 0.015 * breath
            p.scale_x = 1.0 / math.sqrt(p.scale_y)
            hip_y = phys_y - self.stand_hip_h + 4.0 * breath
            p.angles_deg = {
                "pelvis": 0.0,
                "torso": 2.0 + 1.5 * breath,
                "neck": 0.0,
                "head": -2.0 + 2.5 * math.sin(t * 2.6 - 0.5),
                "upper_arm_l": 10.0 + 3.0 * breath,
                "lower_arm_l": -14.0,
                "hand_l": 0.0,
                "upper_arm_r": -8.0 - 3.0 * breath,
                "lower_arm_r": -16.0,
                "hand_r": 0.0,
                "upper_leg_l": -4.0,
                "lower_leg_l": 8.0,
                "foot_l": -4.0,
                "upper_leg_r": 4.0,
                "lower_leg_r": 8.0,
                "foot_r": -12.0,
            }
            if use_foot_ik:
                tl, kl, el = _fk_leg_angles_from_ik((hip_x - 14.0 * s, hip_y), (world_x - 36.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
                tr, kr, er = _fk_leg_angles_from_ik((hip_x + 14.0 * s, hip_y), (world_x + 36.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
                p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
                ik_err = max(el, er)

        elif state in ("walk", "run"):
            is_run = state == "run"
            stride = (210.0 if is_run else 132.0) * s
            lift = (74.0 if is_run else 42.0) * s
            bob_amp = (22.0 if is_run else 10.0) * s
            # Hip drops on stride pass extremes & lifts mid-stance
            bob = -abs(math.cos(phase * math.tau)) * bob_amp + (14.0 * s if is_run else 6.0 * s)
            hip_y = phys_y - self.stand_hip_h + bob

            arm_amp = 48.0 if is_run else 26.0
            swing = math.sin(phase * math.tau)
            p.angles_deg = {
                "pelvis": 4.0 if is_run else 1.0,
                "torso": (15.0 if is_run else 5.0) + 2.5 * math.sin(phase * math.tau * 2.0),
                "neck": -4.0 if is_run else 0.0,
                "head": (-10.0 if is_run else -3.0) + 2.0 * math.cos(phase * math.tau * 2.0),
                "upper_arm_l": -swing * arm_amp,
                "lower_arm_l": -72.0 if is_run else -28.0,
                "hand_l": 0.0,
                "upper_arm_r": swing * arm_amp,
                "lower_arm_r": -76.0 if is_run else -30.0,
                "hand_r": 0.0,
            }

            if use_foot_ik:
                fl_xy, foot_l_g = _stance_swing_foot(phase, stride, lift, phys_y - self.ankle_to_sole, world_x)
                fr_xy, foot_r_g = _stance_swing_foot(phase + 0.5, stride, lift, phys_y - self.ankle_to_sole, world_x)
                tl, kl, el = _fk_leg_angles_from_ik((hip_x - 14.0 * s, hip_y), fl_xy, self.thigh_len, self.shin_len)
                tr, kr, er = _fk_leg_angles_from_ik((hip_x + 14.0 * s, hip_y), fr_xy, self.thigh_len, self.shin_len)
                # Keep grounded feet level with ground (world angle ~ 0 -> local foot = -(thigh + knee))
                foot_l_ang = -(tl + kl) if foot_l_g else -(tl + kl) + 18.0 * math.sin((phase % 1.0 - 0.5) * math.pi)
                foot_r_ang = -(tr + kr) if foot_r_g else -(tr + kr) + 18.0 * math.sin(((phase + 0.5) % 1.0 - 0.5) * math.pi)
                p.angles_deg.update({
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": foot_l_ang,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": foot_r_ang,
                })
                ik_err = max(el, er)
            else:
                # Baseline FK (deliberately no ground-lock IK for MF2-B comparison!)
                leg_amp = 42.0 if is_run else 26.0
                tl = swing * leg_amp
                tr = -swing * leg_amp
                kl = max(6.0, (1.0 - swing) * (46.0 if is_run else 24.0))
                kr = max(6.0, (1.0 + swing) * (46.0 if is_run else 24.0))
                p.angles_deg.update({
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -tl * 0.4,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -tr * 0.4,
                })
                foot_l_g = (phase % 1.0) < 0.5
                foot_r_g = not foot_l_g

        elif state == "jump_prep":
            c = ease_in_out_cubic(clamp(t / 0.28, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + 72.0 * s * c
            p.scale_y = 1.0 - 0.08 * c
            p.scale_x = 1.0 / math.sqrt(p.scale_y)
            p.angles_deg = {
                "pelvis": 4.0 * c,
                "torso": 22.0 * c,
                "neck": -8.0 * c,
                "head": -14.0 * c,
                "upper_arm_l": 44.0 * c,
                "lower_arm_l": -22.0,
                "hand_l": 0.0,
                "upper_arm_r": 38.0 * c,
                "lower_arm_r": -24.0,
                "hand_r": 0.0,
            }
            tl, kl, el = _fk_leg_angles_from_ik((hip_x - 14.0 * s, hip_y), (world_x - 32.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            tr, kr, er = _fk_leg_angles_from_ik((hip_x + 14.0 * s, hip_y), (world_x + 34.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        elif state == "takeoff":
            p.scale_y = 1.10
            p.scale_x = 1.0 / math.sqrt(p.scale_y)
            hip_y = phys_y - self.stand_hip_h - 14.0 * s
            foot_l_g = False
            foot_r_g = False
            p.angles_deg = {
                "pelvis": -4.0,
                "torso": 12.0,
                "neck": -6.0,
                "head": -8.0,
                "upper_arm_l": -52.0,
                "lower_arm_l": -34.0,
                "hand_l": 0.0,
                "upper_arm_r": -68.0,
                "lower_arm_r": -40.0,
                "hand_r": 0.0,
                "upper_leg_l": 24.0,
                "lower_leg_l": 12.0,
                "foot_l": 32.0,
                "upper_leg_r": -48.0,
                "lower_leg_r": 84.0,
                "foot_r": 12.0,
            }

        elif state == "airborne":
            foot_l_g = False
            foot_r_g = False
            apex_u = clamp(-vy / 950.0, -1.0, 1.0)  # +1 rising, 0 apex, -1 falling
            hip_y = phys_y - self.stand_hip_h
            p.angles_deg = {
                "pelvis": -3.0 * apex_u,
                "torso": 10.0 - 8.0 * apex_u,
                "neck": -4.0,
                "head": -6.0 + 5.0 * apex_u,
                "upper_arm_l": -44.0 - 16.0 * apex_u,
                "lower_arm_l": -42.0,
                "hand_l": 0.0,
                "upper_arm_r": -58.0 + 18.0 * apex_u,
                "lower_arm_r": -38.0,
                "hand_r": 0.0,
                "upper_leg_l": 22.0 if apex_u > 0 else -18.0,
                "lower_leg_l": 68.0 if apex_u > 0 else 44.0,
                "foot_l": 16.0,
                "upper_leg_r": -54.0 if apex_u > 0 else -32.0,
                "lower_leg_r": 96.0 if apex_u > 0 else 58.0,
                "foot_r": 12.0,
            }

        elif state == "landing":
            c = ease_in_out_cubic(clamp(t / 0.14, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + 104.0 * s * c
            p.scale_y = max(0.84, 1.0 - 0.14 * c)
            p.scale_x = 1.0 / math.sqrt(p.scale_y)
            p.angles_deg = {
                "pelvis": 8.0,
                "torso": 28.0,
                "neck": -10.0,
                "head": -16.0,
                "upper_arm_l": 52.0,
                "lower_arm_l": -24.0,
                "hand_l": 0.0,
                "upper_arm_r": -30.0,
                "lower_arm_r": -18.0,
                "hand_r": 0.0,
            }
            tl, kl, el = _fk_leg_angles_from_ik((hip_x - 14.0 * s, hip_y), (world_x - 42.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            tr, kr, er = _fk_leg_angles_from_ik((hip_x + 14.0 * s, hip_y), (world_x + 48.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        else:  # recovery
            c = ease_in_out_cubic(clamp(t / 0.42, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + (1.0 - c) * 78.0 * s
            p.angles_deg = {
                "pelvis": (1.0 - c) * 6.0,
                "torso": (1.0 - c) * 20.0 + 2.0,
                "neck": -(1.0 - c) * 6.0,
                "head": -(1.0 - c) * 10.0,
                "upper_arm_l": (1.0 - c) * 30.0 + 6.0,
                "lower_arm_l": -18.0,
                "hand_l": 0.0,
                "upper_arm_r": -(1.0 - c) * 20.0 - 6.0,
                "lower_arm_r": -18.0,
                "hand_r": 0.0,
            }
            tl, kl, el = _fk_leg_angles_from_ik((hip_x - 14.0 * s, hip_y), (world_x - 36.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            tr, kr, er = _fk_leg_angles_from_ik((hip_x + 14.0 * s, hip_y), (world_x + 36.0 * s, phys_y - self.ankle_to_sole), self.thigh_len, self.shin_len)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        return p, (hip_x, hip_y), foot_l_g, foot_r_g, ik_err

    def step(
        self,
        dt: float,
        *,
        dx: float,
        world_x: float,
        phys_y: float,
        vy: float,
        squash_y: float = 1.0,
        use_foot_ik: bool = True,
        enable_blending: bool = True,
    ) -> Tuple[FrameRigResult, bool]:
        """Advance FSM & stride phase. Returns ``(FrameRigResult, footstep_event)``."""
        self.state_time += dt
        if enable_blending:
            self.blend_t = min(1.0, self.blend_t + dt / self.blend_dur)
        else:
            self.blend_t = 1.0

        # Distance-coupled stride phase keeps stance foot matched to world movement dx
        step_event = False
        if self.state in ("walk", "run"):
            stride = (210.0 if self.state == "run" else 132.0) * self.scale
            # Each full cycle (1.0) covers 2 * stride distance
            d_phase = abs(dx) / max(1.0, stride * 2.0)
            self.stride_phase = (self.stride_phase + d_phase) % 1.0
            half_idx = int(self.stride_phase * 2.0)
            if half_idx != self._last_step_half and abs(dx) > 0.25:
                step_event = True
                self._last_step_half = half_idx

        target_pose, hip_xy, fl_g, fr_g, ik_err = self._build_state_pose(
            self.state, self.state_time, self.stride_phase, world_x, phys_y, vy, use_foot_ik
        )
        if enable_blending and self.blend_t < 1.0:
            pose = blend_poses(self.last_pose, target_pose, ease_in_out_cubic(self.blend_t))
        else:
            pose = target_pose
        self.last_pose = pose.copy()

        # Apply physics squash & stretch multiplicatively around hip height
        eff_sy = clamp(pose.scale_y * squash_y, 0.74, 1.18)
        eff_sx = clamp(1.0 / math.sqrt(eff_sy), 0.85, 1.22)
        pose.scale_y = eff_sy
        pose.scale_x = eff_sx

        wb = self.skel.evaluate_fk(pose, origin=hip_xy)
        disconnect = self.skel.max_joint_disconnect_px(wb)
        return FrameRigResult(
            state=self.state,
            prev_state=self.prev_state,
            blend_weight=self.blend_t,
            pose=pose,
            hip_world=hip_xy,
            foot_l_world=wb["foot_l"].end,
            foot_r_world=wb["foot_r"].end,
            foot_l_grounded=fl_g,
            foot_r_grounded=fr_g,
            joint_disconnect_px=disconnect,
            ik_error_px=ik_err,
        ), step_event

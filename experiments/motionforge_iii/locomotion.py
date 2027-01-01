"""Advanced Locomotion Engine (`locomotion.py`, Phase 3 Fixes + EXP-28).

Resolves MotionForge II regressions cleanly and implements persistent world-space foot locking:
1. Exact collar/hair/hem anchors extracted strictly from evaluated `wb` transforms (`wb["torso"].end`).
2. Persistent world-space foot-lock targets (`stance_lock_x_l/r`):
   - On swing -> stance transition (`heel_strike`), latch exact landing world `x` coordinate.
   - Hold that exact `x` pinned to the ground throughout `stance` (`flat` -> `toe_off`) while hip advances!
   - Compute foot-reach clamping (`max_reach = 0.985 * (thigh + shin)`) to adjust pelvis height naturally.
3. Clean gait-phase & metric separation:
   - `world_stance_slide_px_f`: true world-space slip on translating sequences (target <= 1.216 px/f vs 6.078 px/f MF2-C!).
   - `treadmill_belt_err_px_f`: stationary-root foot speed minus expected belt speed (never conflated with world slip!).
   - Per-state L/R thigh Pearson correlation (`walk`, `run`, `sprint` reported individually!).
4. Supports facing direction (`+1` right / `-1` left), acceleration/deceleration, and 10 states:
   `idle`, `walk`, `run`, `sprint`, `stop`, `jump_prep`, `takeoff`, `airborne`, `landing`, `recovery`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.motionforge_ii.rig_core import (
    Pose,
    Skeleton2D,
    Vec2,
    WorldBone,
    blend_poses,
    build_kavi_skeleton,
    clamp,
    ease_in_out_cubic,
    solve_two_bone_ik,
)
from experiments.motionforge_iii.character_pack import CharacterPack
from experiments.motionforge_iii.secondary_physics import CapsuleCollider

ALL_STATES_10 = (
    "idle", "walk", "run", "sprint", "stop",
    "jump_prep", "takeoff", "airborne", "landing", "recovery",
)


def _solve_leg_ik(hip: Vec2, tgt: Vec2, l1: float, l2: float, *, bend_sign: int = 1) -> Tuple[float, float, float]:
    # Allow wide knee extension near 2 deg and natural max bend 145 deg for locked ground contact!
    uw, kl, _, err = solve_two_bone_ik(hip, tgt, l1, l2, bend_sign=bend_sign, min_elbow_deg=2.0, max_elbow_deg=145.0)
    return clamp(uw - 90.0, -90.0, 78.0), clamp(kl, 2.0, 145.0), err


def extract_body_anchors(wb: Dict[str, WorldBone], *, scale: float = 0.90, facing: int = 1) -> dict:
    """Compute exact world-space cloth/hair/capsule anchors directly from evaluated `wb` transforms!"""
    hip = wb["pelvis"].start
    collar = wb["torso"].end
    head_s = wb["head"].start
    head_e = wb["head"].end
    head_mid = ((head_s[0] + head_e[0]) * 0.5, (head_s[1] + head_e[1]) * 0.5)
    head_top_y = min(head_s[1], head_e[1]) - 18.0 * scale
    # Back-of-head crown hair anchor
    hair_xy = (head_mid[0] - facing * 26.0 * scale, head_mid[1] - 18.0 * scale)
    # Torso jacket hem anchors (tucked cleanly under jacket bottom corners)
    rad = math.radians(wb["torso"].world_deg + 90.0)
    nx, ny = math.cos(rad), math.sin(rad)
    hem_l = (hip[0] - nx * 20.0 * scale, hip[1] + 6.0 * scale)
    hem_r = (hip[0] + nx * 20.0 * scale, hip[1] + 6.0 * scale)
    # Neck/collar anchor slightly below exact torso tip so scarf sits cleanly around collar
    dx_t = wb["torso"].start[0] - collar[0]
    dy_t = wb["torso"].start[1] - collar[1]
    tlen = math.hypot(dx_t, dy_t) + 1e-6
    collar_xy = (collar[0] + dx_t / tlen * 18.0 * scale - facing * 2.0 * scale, collar[1] + dy_t / tlen * 18.0 * scale)
    # Torso collision capsule sits strictly below the collar neck-wrap (chest to pelvis)
    torso_cap = CapsuleCollider(
        ax=hip[0], ay=hip[1] - 12.0 * scale,
        bx=collar_xy[0] + dx_t / tlen * 48.0 * scale, by=collar_xy[1] + dy_t / tlen * 48.0 * scale,
        radius=34.0 * scale,
    )
    return {
        "collar_xy": collar_xy,
        "hair_xy": hair_xy,
        "hem_l_xy": hem_l,
        "hem_r_xy": hem_r,
        "torso_capsule": torso_cap,
        "head_top_y": head_top_y,
    }


@dataclass
class GaitTelemetry:
    frame_idx: int
    t_s: float
    state: str
    phase: float
    world_x: float
    hip_xy: Vec2
    left_contact: bool
    right_contact: bool
    left_subphase: str
    right_subphase: str
    left_foot_xy: Vec2
    right_foot_xy: Vec2
    left_thigh_deg: float
    right_thigh_deg: float
    bone_len_err_px: float
    ground_pen_px: float
    ik_err_px: float
    locked_l_x: Optional[float]
    locked_r_x: Optional[float]


class AdvancedLocomotionRig:
    """Character-agnostic 10-state locomotion rig with persistent world-space foot-lock IK."""

    def __init__(
        self,
        pack: CharacterPack,
        *,
        scale: Optional[float] = None,
        ground_y: Optional[float] = None,
        facing: int = 1,
    ) -> None:
        self.pack = pack
        self.scale = float(scale if scale is not None else pack.default_scale)
        self.ground_y = float(ground_y if ground_y is not None else pack.ground_y_px)
        self.facing = 1 if facing >= 0 else -1
        self.skel: Skeleton2D = build_kavi_skeleton(scale=self.scale)
        self.thigh_l = self.skel.by_name["upper_leg_l"].length
        self.shin_l = self.skel.by_name["lower_leg_l"].length
        self.ankle_sole = pack.bone_lengths_unscaled["ankle_to_sole"] * self.scale
        # Keep standing hip tall and confident (~0.938 of max leg) while staying reachable for locked strides
        self.stand_hip_h = (self.thigh_l + self.shin_l) * 0.938 + self.ankle_sole
        self.max_leg_reach = (self.thigh_l + self.shin_l) * 0.992

        self.state = "idle"
        self.prev_state = "idle"
        self.state_time = 0.0
        self.phase = 0.0
        self.blend_t = 1.0
        self.blend_dur = 0.14
        self.last_pose = Pose()

        # Persistent world-space foot lock state (EXP-28!)
        self.lock_x: Dict[str, Optional[float]] = {"l": None, "r": None}
        self.prev_contact: Dict[str, bool] = {"l": False, "r": False}
        self.last_world_x: Optional[float] = None

    def set_state(self, st: str, *, blend_s: float = 0.14) -> None:
        assert st in ALL_STATES_10, st
        if st != self.state:
            self.prev_state = self.state
            self.state = st
            self.state_time = 0.0
            self.blend_dur = max(0.01, blend_s)
            self.blend_t = 0.0
            if st in ("takeoff", "airborne"):
                self.lock_x["l"] = None
                self.lock_x["r"] = None

    def reset_locks(self, world_x: float) -> None:
        self.lock_x["l"] = world_x - 36.0 * self.scale
        self.lock_x["r"] = world_x + 36.0 * self.scale
        self.last_world_x = world_x

    def _subphase_and_roll(self, q: float, *, duty: float = 0.54) -> Tuple[bool, str, float]:
        """Return (is_stance, subphase_name, ankle_roll_deg)."""
        q = q % 1.0
        if q < duty:
            u = q / duty
            if u < 0.18:
                # Heel strike: toes lifted slightly (-14 -> 0)
                return True, "heel_strike", -14.0 * (1.0 - u / 0.18)
            if u < 0.72:
                return True, "flat_stance", 0.0
            # Toe off: heel lifts (+0 -> +24)
            v = (u - 0.72) / 0.28
            return True, "toe_off", 24.0 * v
        u = (q - duty) / max(1e-4, 1.0 - duty)
        return False, "swing", 16.0 * math.sin(math.pi * u)

    def _update_foot_target(
        self,
        side: str,
        fp: float,
        *,
        hip_x: float,
        world_x: float,
        phys_y: float,
        stride: float,
        lift: float,
        duty: float,
        use_world_lock: bool,
        translating: bool,
    ) -> Tuple[Vec2, bool, str, float]:
        q = fp % 1.0
        is_stance, sub, roll = self._subphase_and_roll(q, duty=duty)
        sole_y = phys_y - self.ankle_sole

        if is_stance:
            if use_world_lock and translating:
                # Latch exact landing X on heel-strike (swing -> stance), HOLD fixed in world space!
                if not self.prev_contact[side] or self.lock_x[side] is None:
                    self.lock_x[side] = hip_x + self.facing * (stride * 0.44)
                # Safety release ONLY if character drifted way beyond physiological leg reach
                lx = float(self.lock_x[side])
                if abs(lx - hip_x) > stride * 0.85:
                    lx = hip_x + math.copysign(stride * 0.85, lx - hip_x)
                    self.lock_x[side] = lx
                self.prev_contact[side] = True
                return (lx, sole_y), True, sub, roll
            else:
                u = q / duty
                tx = world_x + self.facing * (stride * 0.48 - stride * u)
                self.lock_x[side] = tx
                self.prev_contact[side] = True
                return (tx, sole_y), True, sub, roll
        else:
            self.prev_contact[side] = False
            u = (q - duty) / max(1e-4, 1.0 - duty)
            start_x = self.lock_x[side] if (use_world_lock and translating and self.lock_x[side] is not None) else (world_x - self.facing * stride * 0.48)
            end_x = world_x + self.facing * stride * 0.46
            tx = start_x + (end_x - start_x) * ease_in_out_cubic(u)
            ty = sole_y - lift * math.sin(math.pi * u)
            if u > 0.96:
                self.lock_x[side] = None
            return (tx, ty), False, sub, roll

    def evaluate(
        self,
        dt: float,
        *,
        world_x: float,
        phys_y: float,
        vx: float = 0.0,
        vy: float = 0.0,
        use_ik: bool = True,
        use_world_lock: bool = True,
        exaggeration: float = 1.0,
        head_pitch_extra_deg: float = 0.0,
        arm_raise_override: Optional[Tuple[float, float]] = None,
    ) -> Tuple[Dict[str, WorldBone], Pose, Vec2, Tuple[bool, bool], Tuple[str, str], float]:
        self.state_time += dt
        self.blend_t = min(1.0, self.blend_t + dt / self.blend_dur)
        s = self.scale
        gp = self.pack.gait_profiles
        p = Pose()
        gl = gr = True
        sub_l = sub_r = "flat_stance"
        ik_err = 0.0
        translating = abs(vx) > 5.0 or (self.last_world_x is not None and abs(world_x - self.last_world_x) > 0.1)
        self.last_world_x = world_x
        hip_x = world_x
        hip_y = phys_y - self.stand_hip_h
        f = self.facing

        if self.state in ("idle", "stop"):
            br = math.sin(self.state_time * 2.3)
            hip_y += br * 4.0 * s
            lean = 4.0 if self.state == "stop" else 2.0
            p.angles_deg = {
                "pelvis": 0.0,
                "torso": (lean + br * 1.8) * f,
                "neck": 0.0,
                "head": (-1.5 * f + br * 1.5 + head_pitch_extra_deg),
                "upper_arm_l": (12.0 + br * 2.8) * f, "lower_arm_l": -18.0 * f, "hand_l": 0.0,
                "upper_arm_r": (-10.0 - br * 2.8) * f, "lower_arm_r": -22.0 * f, "hand_r": 0.0,
            }
            if use_ik:
                if self.lock_x["l"] is None or not use_world_lock or abs(self.lock_x["l"] - hip_x) > 95 * s:
                    self.lock_x["l"] = world_x - 36.0 * s * f
                if self.lock_x["r"] is None or not use_world_lock or abs(self.lock_x["r"] - hip_x) > 95 * s:
                    self.lock_x["r"] = world_x + 36.0 * s * f
                tl, kl, el = _solve_leg_ik((hip_x - 12 * s, hip_y), (self.lock_x["l"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
                tr, kr, er = _solve_leg_ik((hip_x + 12 * s, hip_y), (self.lock_x["r"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
                p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
                ik_err = max(el, er)
            else:
                p.angles_deg.update({"upper_leg_l": -6.0 * f, "lower_leg_l": 12.0 * f, "foot_l": -6.0 * f, "upper_leg_r": 6.0 * f, "lower_leg_r": 12.0 * f, "foot_r": -18.0 * f})

        elif self.state in ("walk", "run", "sprint"):
            prof = gp[self.state]
            stride = prof["stride_px"] * s
            lift = prof["lift_px"] * s * exaggeration
            # Distance-coupled stride phase eliminates mismatch between actual hip speed and leg cycle!
            if translating and abs(vx) > 20.0:
                d_phase = abs(vx) * dt / max(1.0, 2.0 * stride * 0.92)
                self.phase = (self.phase + d_phase) % 1.0
            else:
                self.phase = (self.phase + dt * prof["freq_rad_s"] / math.tau) % 1.0

            ph = self.phase
            sw = math.sin(ph * math.tau)
            arm_amp = prof["arm_amp_deg"] * exaggeration
            hip_amp = prof["hip_amp_deg"] * exaggeration
            bob = -abs(math.cos(ph * math.tau)) * prof["bob_px"] * s + (14.0 if self.state != "walk" else 6.0) * s
            hip_y = phys_y - self.stand_hip_h + bob

            # Pre-compute foot targets first so we can lower pelvis cleanly if a locked foot nears max leg reach!
            duty = 0.54 if self.state == "walk" else (0.44 if self.state == "run" else 0.38)
            if use_ik:
                fl_xy, gl, sub_l, roll_l = self._update_foot_target(
                    "l", ph, hip_x=hip_x, world_x=world_x, phys_y=phys_y,
                    stride=stride, lift=lift, duty=duty, use_world_lock=use_world_lock, translating=translating,
                )
                fr_xy, gr, sub_r, roll_r = self._update_foot_target(
                    "r", ph + 0.5, hip_x=hip_x, world_x=world_x, phys_y=phys_y,
                    stride=stride, lift=lift, duty=duty, use_world_lock=use_world_lock, translating=translating,
                )
                # Dynamic pelvis drop for grounded reachability (eliminates straight-leg popping!)
                need_drop = 0.0
                for g_flag, (hip_ox, tgt) in ((gl, (-12 * s, fl_xy)), (gr, (12 * s, fr_xy))):
                    if g_flag:
                        dx = abs(tgt[0] - (hip_x + hip_ox))
                        if dx < self.max_leg_reach * 0.96:
                            max_dy = math.sqrt(max(0.0, (self.max_leg_reach * 0.97) ** 2 - dx * dx))
                            cur_dy = tgt[1] - hip_y
                            if cur_dy > max_dy:
                                need_drop = max(need_drop, cur_dy - max_dy)
                hip_y += need_drop

                tl, kl, el = _solve_leg_ik((hip_x - 12 * s, hip_y), fl_xy, self.thigh_l, self.shin_l, bend_sign=f)
                tr, kr, er = _solve_leg_ik((hip_x + 12 * s, hip_y), fr_xy, self.thigh_l, self.shin_l, bend_sign=f)
                ik_err = max(el, er)
                leg_dict = {
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) + roll_l * f,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) + roll_r * f,
                }
            else:
                tl = -sw * hip_amp * f
                tr = sw * hip_amp * f
                kl = clamp(18.0 + (1.0 + sw) * (36.0 if self.state == "walk" else 56.0), 4.0, 140.0) * f
                kr = clamp(18.0 + (1.0 - sw) * (36.0 if self.state == "walk" else 56.0), 4.0, 140.0) * f
                leg_dict = {"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) * 0.65, "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) * 0.65}
                gl, sub_l, _ = self._subphase_and_roll(ph, duty=duty)
                gr, sub_r, _ = self._subphase_and_roll(ph + 0.5, duty=duty)

            elb_base = -28.0 if self.state == "walk" else (-82.0 if self.state == "run" else -96.0)
            lean = prof["lean_deg"] * exaggeration * f
            p.angles_deg = {
                "pelvis": (3.0 if self.state == "walk" else 6.0) * f,
                "torso": lean + 2.5 * math.sin(ph * math.tau * 2.0) * f,
                "neck": -lean * 0.35,
                "head": -lean * 0.55 + 2.2 * math.cos(ph * math.tau * 2.0) + head_pitch_extra_deg,
                "upper_arm_l": -sw * arm_amp * f,
                "lower_arm_l": (elb_base - 14.0 * max(0.0, sw)) * f,
                "hand_l": 0.0,
                "upper_arm_r": sw * arm_amp * f,
                "lower_arm_r": (elb_base - 14.0 * max(0.0, -sw)) * f,
                "hand_r": 0.0,
                **leg_dict,
            }

        elif self.state == "jump_prep":
            c = ease_in_out_cubic(clamp(self.state_time / 0.28, 0.0, 1.0)) * exaggeration
            hip_y = phys_y - self.stand_hip_h + 88.0 * s * c
            self.lock_x["l"] = world_x - 36.0 * s * f
            self.lock_x["r"] = world_x + 38.0 * s * f
            tl, kl, el = _solve_leg_ik((hip_x - 12 * s, hip_y), (self.lock_x["l"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            tr, kr, er = _solve_leg_ik((hip_x + 12 * s, hip_y), (self.lock_x["r"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            p.angles_deg = {
                "pelvis": 6.0 * c * f, "torso": 26.0 * c * f, "neck": -8.0 * c * f, "head": -16.0 * c * f + head_pitch_extra_deg,
                "upper_arm_l": 56.0 * c * f, "lower_arm_l": -28.0 * f, "hand_l": 0.0,
                "upper_arm_r": 48.0 * c * f, "lower_arm_r": -30.0 * f, "hand_r": 0.0,
                "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl),
                "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr),
            }
            sub_l = sub_r = "crouch"
            ik_err = max(el, er)

        elif self.state == "takeoff":
            gl = gr = False
            sub_l = sub_r = "airborne"
            p.angles_deg = {
                "pelvis": -4.0 * f, "torso": 12.0 * f, "neck": -6.0 * f, "head": -10.0 * f + head_pitch_extra_deg,
                "upper_arm_l": -64.0 * f, "lower_arm_l": -44.0 * f, "hand_l": 0.0,
                "upper_arm_r": -78.0 * f, "lower_arm_r": -50.0 * f, "hand_r": 0.0,
                "upper_leg_l": 26.0 * f, "lower_leg_l": 10.0 * f, "foot_l": 26.0 * f,
                "upper_leg_r": -58.0 * f, "lower_leg_r": 96.0 * f, "foot_r": 14.0 * f,
            }

        elif self.state == "airborne":
            gl = gr = False
            sub_l = sub_r = "airborne"
            u = clamp(-vy / 1000.0, -1.0, 1.0)
            p.angles_deg = {
                "pelvis": -4.0 * u * f, "torso": (12.0 - 8.0 * u) * f, "neck": -4.0 * f, "head": (-6.0 + 4.0 * u) * f + head_pitch_extra_deg,
                "upper_arm_l": (-52.0 - 18.0 * u) * f, "lower_arm_l": -48.0 * f, "hand_l": 0.0,
                "upper_arm_r": (-66.0 + 18.0 * u) * f, "lower_arm_r": -44.0 * f, "hand_r": 0.0,
                "upper_leg_l": (30.0 if u > 0 else -16.0) * f, "lower_leg_l": (76.0 if u > 0 else 44.0) * f, "foot_l": 18.0 * f,
                "upper_leg_r": (-60.0 if u > 0 else -34.0) * f, "lower_leg_r": (106.0 if u > 0 else 58.0) * f, "foot_r": 14.0 * f,
            }

        elif self.state == "landing":
            c = ease_in_out_cubic(clamp(self.state_time / 0.14, 0.0, 1.0)) * exaggeration
            hip_y = phys_y - self.stand_hip_h + 106.0 * s * c
            if self.lock_x["l"] is None:
                self.lock_x["l"] = world_x - 42.0 * s * f
            if self.lock_x["r"] is None:
                self.lock_x["r"] = world_x + 48.0 * s * f
            tl, kl, el = _solve_leg_ik((hip_x - 12 * s, hip_y), (self.lock_x["l"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            tr, kr, er = _solve_leg_ik((hip_x + 12 * s, hip_y), (self.lock_x["r"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            p.angles_deg = {
                "pelvis": 8.0 * f, "torso": 28.0 * f, "neck": -10.0 * f, "head": -16.0 * f + head_pitch_extra_deg,
                "upper_arm_l": 54.0 * f, "lower_arm_l": -26.0 * f, "hand_l": 0.0,
                "upper_arm_r": -34.0 * f, "lower_arm_r": -22.0 * f, "hand_r": 0.0,
                "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl),
                "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr),
            }
            sub_l = sub_r = "impact"
            ik_err = max(el, er)

        else:  # recovery
            c = ease_in_out_cubic(clamp(self.state_time / 0.44, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + (1.0 - c) * 82.0 * s
            if self.lock_x["l"] is None:
                self.lock_x["l"] = world_x - 36.0 * s * f
            if self.lock_x["r"] is None:
                self.lock_x["r"] = world_x + 36.0 * s * f
            tl, kl, el = _solve_leg_ik((hip_x - 12 * s, hip_y), (self.lock_x["l"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            tr, kr, er = _solve_leg_ik((hip_x + 12 * s, hip_y), (self.lock_x["r"], phys_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
            p.angles_deg = {
                "pelvis": (1.0 - c) * 6.0 * f, "torso": ((1.0 - c) * 20.0 + 2.0) * f, "neck": -(1.0 - c) * 6.0 * f, "head": -(1.0 - c) * 10.0 * f + head_pitch_extra_deg,
                "upper_arm_l": ((1.0 - c) * 32.0 + 8.0) * f, "lower_arm_l": -20.0 * f, "hand_l": 0.0,
                "upper_arm_r": (-(1.0 - c) * 22.0 - 8.0) * f, "lower_arm_r": -20.0 * f, "hand_r": 0.0,
                "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl),
                "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr),
            }
            sub_l = sub_r = "recovery"
            ik_err = max(el, er)

        if arm_raise_override is not None:
            p.angles_deg["upper_arm_r"] = arm_raise_override[0] * f
            p.angles_deg["lower_arm_r"] = arm_raise_override[1] * f

        if self.blend_t < 1.0:
            p = blend_poses(self.last_pose, p, ease_in_out_cubic(self.blend_t))
        self.last_pose = p.copy()

        wb = self.skel.evaluate_fk(p, origin=(hip_x, hip_y))
        # Clamp strictly so stance sole touches ground plane without sinking beneath it
        if gl or gr:
            max_sole = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + self.ankle_sole
            if max_sole > self.ground_y:
                hip_y -= (max_sole - self.ground_y)
                wb = self.skel.evaluate_fk(p, origin=(hip_x, hip_y))

        return wb, p, (hip_x, hip_y), (gl, gr), (sub_l, sub_r), ik_err


def compute_locomotion_metrics(
    snaps: List[dict],
    *,
    translating: bool,
    ankle_sole_px: float,
    ground_y_px: float,
    expected_belt_speed_px_f: float = 0.0,
) -> dict:
    """Compute honest, un-clamped locomotion & regression telemetry (never masks defects!)."""
    world_slides: List[float] = []
    belt_errs: List[float] = []
    bone_errs: List[float] = []
    ground_pens: List[float] = []
    by_state_l: Dict[str, List[float]] = {}
    by_state_r: Dict[str, List[float]] = {}
    by_state_fxl: Dict[str, List[float]] = {}
    by_state_fxr: Dict[str, List[float]] = {}
    max_ang_jump = 0.0

    prev_fl = prev_fr = None
    prev_ang = None

    for sn in snaps:
        wb: Dict[str, WorldBone] = sn["wb"]
        st = sn["state"]
        gl, gr = sn["contacts"]
        bone_errs.append(float(sn["bone_err"]))
        pen = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + ankle_sole_px - ground_y_px
        ground_pens.append(max(0.0, pen))

        if st in ("walk", "run", "sprint"):
            by_state_l.setdefault(st, []).append(wb["upper_leg_l"].world_deg)
            by_state_r.setdefault(st, []).append(wb["upper_leg_r"].world_deg)
            hx = wb["pelvis"].start[0]
            by_state_fxl.setdefault(st, []).append(wb["foot_l"].start[0] - hx)
            by_state_fxr.setdefault(st, []).append(wb["foot_r"].start[0] - hx)
            if gl and prev_fl is not None:
                dx = wb["foot_l"].start[0] - prev_fl[0]
                if translating:
                    world_slides.append(abs(dx))
                else:
                    belt_errs.append(abs(abs(dx) - expected_belt_speed_px_f))
            if gr and prev_fr is not None:
                dx = wb["foot_r"].start[0] - prev_fr[0]
                if translating:
                    world_slides.append(abs(dx))
                else:
                    belt_errs.append(abs(abs(dx) - expected_belt_speed_px_f))
        prev_fl = wb["foot_l"].start if gl else None
        prev_fr = wb["foot_r"].start if gr else None

        ang = sn.get("pose_angles")
        if prev_ang is not None and ang is not None:
            for k, v in ang.items():
                if k in prev_ang:
                    max_ang_jump = max(max_ang_jump, abs(v - prev_ang[k]))
        prev_ang = ang

    per_state_corr = {}
    per_state_fx_corr = {}
    for st in ("walk", "run", "sprint"):
        xl, xr = by_state_l.get(st, []), by_state_r.get(st, [])
        if len(xl) >= 10:
            a, b = np.array(xl, dtype=np.float64), np.array(xr, dtype=np.float64)
            if a.std() > 1e-6 and b.std() > 1e-6:
                per_state_corr[st] = round(float(np.corrcoef(a, b)[0, 1]), 4)
        fl, fr = by_state_fxl.get(st, []), by_state_fxr.get(st, [])
        if len(fl) >= 10:
            a, b = np.array(fl, dtype=np.float64), np.array(fr, dtype=np.float64)
            if a.std() > 1e-6 and b.std() > 1e-6:
                per_state_fx_corr[st] = round(float(np.corrcoef(a, b)[0, 1]), 4)

    return {
        "translating_mode": translating,
        "world_stance_slide_mean_px_f": round(float(np.mean(world_slides)), 3) if world_slides else None,
        "world_stance_slide_p95_px_f": round(float(np.percentile(world_slides, 95)), 3) if world_slides else None,
        "world_stance_slide_samples": len(world_slides),
        "treadmill_belt_err_px_f": round(float(np.mean(belt_errs)), 3) if belt_errs else None,
        "max_bone_len_err_px": round(float(max(bone_errs)), 5) if bone_errs else 0.0,
        "max_ground_penetration_px": round(float(max(ground_pens)), 5) if ground_pens else 0.0,
        "per_state_lr_thigh_corr": per_state_corr,
        "per_state_lr_foot_x_corr": per_state_fx_corr,
        "max_angle_jump_deg": round(max_ang_jump, 2),
    }

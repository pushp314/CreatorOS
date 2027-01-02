"""Character-Agnostic Parameterized Walking & Action Engine (`walk_engine.py`).

Reuses `experiments.motionforge_ii.rig_core` (`Skeleton2D`, `BoneDef`, `Pose`,
`WorldBone`, `solve_two_bone_ik`, `ease_in_out_cubic`, `blend_poses`) and fixes the
hardcoded `build_kavi_skeleton()` limitation so validated skills transfer cleanly across
any character rig with arbitrary bone lengths and proportions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from creatoros.animeforge.schema import WalkSkillParams
from experiments.motionforge_ii.rig_core import (
    BoneDef,
    Pose,
    Skeleton2D,
    Vec2,
    WorldBone,
    blend_poses,
    clamp,
    ease_in_out_cubic,
    solve_two_bone_ik,
)

# Default Kavi proportions (mirrors `experiments/motionforge_ii/rig_core.py` exactly)
KAVI_BONES_UNSCALED: Dict[str, float] = {
    "torso": 248.0, "neck": 28.0, "head": 112.0,
    "upper_arm": 114.0, "lower_arm": 94.0, "hand": 66.0,
    "thigh": 158.0, "shin": 166.0, "foot": 86.0, "ankle_to_sole": 82.0,
}

# Distinct secondary transfer rig ("Taro", original CreatorOS R&D test rig — NOT Ash & Thunder!)
# Taller slender runner proportions (+18% legs, +12% torso, +14% arms) to test real proportion transfer!
TARO_BONES_UNSCALED: Dict[str, float] = {
    "torso": 278.0, "neck": 32.0, "head": 106.0,
    "upper_arm": 130.0, "lower_arm": 108.0, "hand": 68.0,
    "thigh": 186.0, "shin": 196.0, "foot": 96.0, "ankle_to_sole": 76.0,
}


@dataclass(frozen=True)
class RigSpec:
    rig_id: str
    display_name: str
    bone_lengths_unscaled: Dict[str, float]
    default_scale: float
    palette: Dict[str, Tuple[int, int, int]]
    hip_half_width: float = 14.0


KAVI_RIG_SPEC = RigSpec(
    rig_id="kavi",
    display_name="Kavi (14-part sprite rig)",
    bone_lengths_unscaled=KAVI_BONES_UNSCALED,
    default_scale=0.90,
    palette={
        "coat": (29, 115, 125),
        "pants": (79, 81, 87),
        "skin": (254, 231, 210),
        "accent": (244, 152, 128),
        "shoe": (31, 42, 59),
        "hair": (26, 30, 42),
    },
    hip_half_width=14.0,
)

TARO_RIG_SPEC = RigSpec(
    rig_id="taro",
    display_name="Taro (tall procedural transfer rig)",
    bone_lengths_unscaled=TARO_BONES_UNSCALED,
    default_scale=0.82,
    palette={
        "coat": (58, 68, 108),
        "pants": (38, 42, 54),
        "skin": (242, 208, 184),
        "accent": (255, 189, 89),
        "shoe": (24, 28, 38),
        "hair": (62, 42, 38),
    },
    hip_half_width=16.0,
)


def build_skeleton_from_bones(bone_lengths_unscaled: Dict[str, float], scale: float, *, hip_half_width: float = 14.0) -> Skeleton2D:
    """Build a 17-bone `Skeleton2D` directly from any character's bone lengths."""
    s = scale
    bl = bone_lengths_unscaled
    torso_len = float(bl["torso"]) * s
    neck_len = float(bl["neck"]) * s
    head_len = float(bl["head"]) * s
    ua = float(bl["upper_arm"]) * s
    la = float(bl["lower_arm"]) * s
    ha = float(bl["hand"]) * s
    th = float(bl["thigh"]) * s
    sh = float(bl["shin"]) * s
    ft = float(bl["foot"]) * s
    hw = hip_half_width * s

    bones = [
        BoneDef("root", None, 0.0, (0.0, 0.0), 0.0, -45.0, 45.0, z_order=0),
        BoneDef("pelvis", "root", 0.0, (0.0, 0.0), -90.0, -130.0, -50.0, z_order=20),
        BoneDef("torso", "pelvis", torso_len, (0.0, 0.0), 0.0, -35.0, 45.0, z_order=22, sprite_key="torso"),
        BoneDef("neck", "torso", neck_len, (torso_len * 0.96, 0.0), 0.0, -25.0, 25.0, z_order=24),
        BoneDef("head", "neck", head_len, (neck_len, 0.0), 0.0, -32.0, 32.0, z_order=26, sprite_key="head"),

        BoneDef("upper_arm_l", "torso", ua, (torso_len * 0.80, -8.0 * s), 180.0, 55.0, 305.0, z_order=5, sprite_key="upper_arm_l"),
        BoneDef("lower_arm_l", "upper_arm_l", la, (ua, 0.0), 0.0, -145.0, -2.0, z_order=6, sprite_key="lower_arm_l"),
        BoneDef("hand_l", "lower_arm_l", ha, (la, 0.0), 0.0, -45.0, 45.0, z_order=7, sprite_key="hand_l"),

        BoneDef("upper_leg_l", "root", th, (-hw, 0.0), 90.0, -30.0, 175.0, z_order=10, sprite_key="upper_leg_l"),
        BoneDef("lower_leg_l", "upper_leg_l", sh, (th, 0.0), 0.0, 2.0, 152.0, z_order=11, sprite_key="lower_leg_l"),
        BoneDef("foot_l", "lower_leg_l", ft, (sh, 0.0), -90.0, -135.0, -42.0, z_order=12, sprite_key="foot_l"),

        BoneDef("upper_leg_r", "root", th, (hw, 0.0), 90.0, -30.0, 175.0, z_order=30, sprite_key="upper_leg_r"),
        BoneDef("lower_leg_r", "upper_leg_r", sh, (th, 0.0), 0.0, 2.0, 152.0, z_order=31, sprite_key="lower_leg_r"),
        BoneDef("foot_r", "lower_leg_r", ft, (sh, 0.0), -90.0, -135.0, -42.0, z_order=32, sprite_key="foot_r"),

        BoneDef("upper_arm_r", "torso", ua, (torso_len * 0.80, 8.0 * s), 180.0, 55.0, 305.0, z_order=40, sprite_key="upper_arm_r"),
        BoneDef("lower_arm_r", "upper_arm_r", la, (ua, 0.0), 0.0, -145.0, -2.0, z_order=41, sprite_key="lower_arm_r"),
        BoneDef("hand_r", "lower_arm_r", ha, (la, 0.0), 0.0, -45.0, 45.0, z_order=42, sprite_key="hand_r"),
    ]
    return Skeleton2D(bones)


def _solve_leg_ik(hip: Vec2, tgt: Vec2, l1: float, l2: float, *, bend_sign: int = 1) -> Tuple[float, float, float]:
    uw, kl, _, err = solve_two_bone_ik(hip, tgt, l1, l2, bend_sign=bend_sign, min_elbow_deg=2.0, max_elbow_deg=145.0)
    return clamp(uw - 90.0, -90.0, 78.0), clamp(kl, 2.0, 145.0), err


class ParameterizedWalkRig:
    """Reusable skill-driven rig supporting `idle`, `walk`, `stop`, and `reach` across any `RigSpec`."""

    def __init__(self, spec: RigSpec, params: WalkSkillParams, *, scale: Optional[float] = None, ground_y: float = 1460.0, facing: int = 1) -> None:
        self.spec = spec
        self.params = params
        self.scale = float(scale if scale is not None else spec.default_scale)
        self.ground_y = float(ground_y)
        self.facing = 1 if facing >= 0 else -1
        self.skel = build_skeleton_from_bones(spec.bone_lengths_unscaled, self.scale, hip_half_width=spec.hip_half_width)
        self.thigh_l = self.skel.by_name["upper_leg_l"].length
        self.shin_l = self.skel.by_name["lower_leg_l"].length
        self.foot_len = self.skel.by_name["foot_l"].length
        self.leg_len = self.thigh_l + self.shin_l
        self.ankle_sole = float(spec.bone_lengths_unscaled["ankle_to_sole"]) * self.scale
        self.hw = spec.hip_half_width * self.scale
        # Base standing hip height leaves enough slack for stride reach & weight-transfer bob
        self.stand_hip_h = self.leg_len * 0.935 + self.ankle_sole
        self.max_leg_reach = self.leg_len * 0.992

        self.phase = 0.0
        self.state = "idle"
        self.state_time = 0.0
        self.blend_t = 1.0
        self.blend_dur = 0.16
        self.last_pose = Pose()
        self.lock_x: Dict[str, Optional[float]] = {"l": None, "r": None}
        self.prev_contact: Dict[str, bool] = {"l": False, "r": False}
        self.swing_start_x: Dict[str, Optional[float]] = {"l": None, "r": None}
        self.stop_start_amp = 1.0
        self.stop_foot_l_xy: Optional[Vec2] = None
        self.stop_foot_r_xy: Optional[Vec2] = None
        self.stop_hip_x: Optional[float] = None
        self.last_foot_xy: Dict[str, Vec2] = {"l": (0.0, 0.0), "r": (0.0, 0.0)}
        self.last_world_x: Optional[float] = None

    def set_state(self, st: str, *, blend_s: float = 0.16) -> None:
        if st == self.state:
            return
        if st == "stop":
            wx = self.last_world_x if self.last_world_x is not None else 0.0
            base_y = self.ground_y - self.ankle_sole
            fl = self.last_foot_xy["l"]
            fr = self.last_foot_xy["r"]
            self.stop_foot_l_xy = fl if fl[1] > 0.0 else (wx - 32.0 * self.scale * self.facing, base_y)
            self.stop_foot_r_xy = fr if fr[1] > 0.0 else (wx + 32.0 * self.scale * self.facing, base_y)
            self.stop_hip_x = wx
            self.stop_start_amp = 1.0
        self.state = st
        self.state_time = 0.0
        self.blend_dur = max(0.01, blend_s)
        self.blend_t = 0.0

    def reset(self, world_x: float) -> None:
        self.phase = 0.0
        self.state = "idle"
        self.state_time = 0.0
        self.blend_t = 1.0
        base_y = self.ground_y - self.ankle_sole
        lx, rx = world_x - 32.0 * self.scale * self.facing, world_x + 32.0 * self.scale * self.facing
        self.lock_x = {"l": lx, "r": rx}
        self.last_foot_xy = {"l": (lx, base_y), "r": (rx, base_y)}
        self.prev_contact = {"l": True, "r": True}
        self.swing_start_x = {"l": None, "r": None}
        self.last_world_x = world_x

    def _subphase_roll(self, q: float) -> Tuple[bool, str, float]:
        q = q % 1.0
        duty = clamp(self.params.duty_factor, 0.35, 0.72)
        if q < duty:
            u = q / duty
            if u < 0.22:
                return True, "heel_strike", self.params.heel_strike_deg * math.sin(math.pi * (u / 0.22))
            if u < 0.72:
                return True, "flat_stance", 0.0
            v = (u - 0.72) / 0.28
            return True, "toe_off", self.params.toe_off_deg * math.sin(math.pi * 0.5 * v)
        u = (q - duty) / max(1e-4, 1.0 - duty)
        return False, "swing", self.params.toe_off_deg * math.cos(math.pi * 0.5 * u) * 0.65

    def _foot_target(self, side: str, fp: float, *, hip_x: float, stride: float, lift: float) -> Tuple[Vec2, bool, str, float]:
        p = self.params
        q = fp % 1.0
        duty = clamp(p.duty_factor, 0.35, 0.72)
        is_stance, sub, roll = self._subphase_roll(q)
        base_sole_y = self.ground_y - self.ankle_sole
        pivot_lift = 0.0
        if p.sole_pivot_comp and abs(roll) > 0.1:
            pivot_lift = math.sin(math.radians(min(35.0, abs(roll)))) * (self.foot_len * 0.58)
        target_y = base_sole_y - pivot_lift

        if is_stance:
            if p.use_world_lock:
                if not self.prev_contact[side] or self.lock_x[side] is None:
                    self.lock_x[side] = self.last_foot_xy[side][0] if self.last_foot_xy[side][1] > 0.0 else (hip_x + self.facing * (stride * 0.45))
                lx = float(self.lock_x[side])
                max_span = stride * 0.88 + 24.0 * self.scale
                if abs(lx - hip_x) > max_span:
                    lx = hip_x + math.copysign(max_span, lx - hip_x)
                    self.lock_x[side] = lx
                self.prev_contact[side] = True
                return (lx, target_y), True, sub, roll
            u = q / duty
            tx = hip_x + self.facing * (stride * 0.32 - stride * 0.65 * u)
            self.lock_x[side] = tx
            self.prev_contact[side] = True
            return (tx, target_y), True, sub, roll
        else:
            if self.prev_contact[side] or self.swing_start_x[side] is None:
                self.swing_start_x[side] = self.lock_x[side] if self.lock_x[side] is not None else (hip_x - self.facing * stride * 0.42)
            self.prev_contact[side] = False
            u = (q - duty) / max(1e-4, 1.0 - duty)
            sx = float(self.swing_start_x[side])
            ex = hip_x + self.facing * (stride * 0.45)
            tx = sx + (ex - sx) * ease_in_out_cubic(u)
            ty = base_sole_y - lift * (math.sin(math.pi * u) ** 1.15)
            if u > 0.96:
                self.lock_x[side] = tx
            return (tx, ty), False, sub, roll

    def step(
        self,
        dt: float,
        *,
        world_x: float,
        vx: float,
        head_pitch_extra_deg: float = 0.0,
        arm_reach_target: Optional[Vec2] = None,
    ) -> dict:
        self.state_time += dt
        self.blend_t = min(1.0, self.blend_t + dt / self.blend_dur)
        p = self.params
        s = self.scale
        f = self.facing
        hip_x = world_x
        hip_y = self.ground_y - self.stand_hip_h
        gl = gr = True
        sub_l = sub_r = "flat_stance"
        ik_err = 0.0
        pose = Pose()
        self.last_world_x = world_x

        if self.state == "idle":
            br = math.sin(self.state_time * 2.2)
            hip_y += br * 3.8 * s
            pose.angles_deg = {
                "pelvis": 0.0,
                "torso": (1.8 + br * 1.6) * f,
                "neck": 0.0,
                "head": (-1.2 * f + br * 1.2 + head_pitch_extra_deg),
                "upper_arm_l": (11.0 + br * 2.2) * f, "lower_arm_l": -18.0 * f, "hand_l": 0.0,
                "upper_arm_r": (-9.0 - br * 2.2) * f, "lower_arm_r": -22.0 * f, "hand_r": 0.0,
            }
            if p.use_ik:
                lx = self.lock_x["l"] if self.lock_x["l"] is not None else world_x - 32 * s * f
                rx = self.lock_x["r"] if self.lock_x["r"] is not None else world_x + 32 * s * f
                tl, kl, el = _solve_leg_ik((hip_x - self.hw, hip_y), (lx, self.ground_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
                tr, kr, er = _solve_leg_ik((hip_x + self.hw, hip_y), (rx, self.ground_y - self.ankle_sole), self.thigh_l, self.shin_l, bend_sign=f)
                pose.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
                ik_err = max(el, er)
            else:
                pose.angles_deg.update({"upper_leg_l": -6 * f, "lower_leg_l": 12 * f, "foot_l": -6 * f, "upper_leg_r": 6 * f, "lower_leg_r": 12 * f, "foot_r": -18 * f})

        elif self.state == "stop":
            br = math.sin(self.state_time * 2.2)
            base_y = self.ground_y - self.ankle_sole
            if p.stop_decel_s > 0.01:
                u = clamp(self.state_time / p.stop_decel_s, 0.0, 1.0)
                e = ease_in_out_cubic(u)
                fl0 = self.stop_foot_l_xy if self.stop_foot_l_xy is not None else (world_x - 32.0 * s * f, base_y)
                fr0 = self.stop_foot_r_xy if self.stop_foot_r_xy is not None else (world_x + 32.0 * s * f, base_y)
                lx, ly = fl0[0], fl0[1] + (base_y - fl0[1]) * e
                rx, ry = fr0[0], fr0[1] + (base_y - fr0[1]) * e
                hip_y += (1.0 - e) * 10.0 * s + br * 2.5 * s
                lean = p.torso_lean_deg * (1.0 - e) + 1.8 * e
                sw = (1.0 - e) * math.cos((self.phase - p.arm_phase_lag) * math.tau)
                if p.pelvis_drop_enabled:
                    for hox, tx, ty in ((-self.hw, lx, ly), (self.hw, rx, ry)):
                        dx = abs(tx - (hip_x + hox))
                        if dx < self.max_leg_reach * 0.96:
                            max_dy = math.sqrt(max(0.0, (self.max_leg_reach * 0.965) ** 2 - dx * dx))
                            if ty - hip_y > max_dy:
                                hip_y = ty - max_dy
            else:
                # Hard snap baseline stop!
                lx, ly = world_x - 36.0 * s * f, base_y
                rx, ry = world_x + 36.0 * s * f, base_y
                lean = 2.0
                sw = 0.0
            self.lock_x["l"], self.lock_x["r"] = lx, rx
            pose.angles_deg = {
                "pelvis": 0.0, "torso": lean * f, "neck": -lean * 0.25 * f, "head": -lean * 0.3 * f + head_pitch_extra_deg,
                "upper_arm_l": sw * p.arm_swing_deg * f, "lower_arm_l": -18.0 * f, "hand_l": 0.0,
                "upper_arm_r": -sw * p.arm_swing_deg * f, "lower_arm_r": -22.0 * f, "hand_r": 0.0,
            }
            if p.use_ik:
                tl, kl, el = _solve_leg_ik((hip_x - self.hw, hip_y), (lx, ly), self.thigh_l, self.shin_l, bend_sign=f)
                tr, kr, er = _solve_leg_ik((hip_x + self.hw, hip_y), (rx, ry), self.thigh_l, self.shin_l, bend_sign=f)
                pose.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
                ik_err = max(el, er)
            else:
                pose.angles_deg.update({"upper_leg_l": -5 * f, "lower_leg_l": 10 * f, "foot_l": -5 * f, "upper_leg_r": 5 * f, "lower_leg_r": 10 * f, "foot_r": -15 * f})

        else:  # "walk"
            stride = p.stride_leg_ratio * self.leg_len
            lift = p.lift_leg_ratio * self.leg_len
            duty = clamp(p.duty_factor, 0.35, 0.72)
            # Couple gait frequency strictly to translation velocity so feet track ground!
            d_phase = abs(vx) * dt / max(1.0, 2.0 * stride * duty)
            self.phase = (self.phase + d_phase) % 1.0
            ph = self.phase

            # Double-frequency vertical weight transfer (lowest on contact recoil ~0.06/0.56, highest at passing ~0.30/0.80)
            bob_wave = math.cos((ph - 0.05) * math.tau * 2.0)  # +1 at contact (down), -1 at passing (up)
            bob_y = bob_wave * (p.hip_bob_ratio * self.leg_len)
            hip_y = self.ground_y - self.stand_hip_h + bob_y

            if p.use_ik:
                fl_xy, gl, sub_l, roll_l = self._foot_target("l", ph, hip_x=hip_x, stride=stride, lift=lift)
                fr_xy, gr, sub_r, roll_r = self._foot_target("r", ph + 0.5, hip_x=hip_x, stride=stride, lift=lift)

                if p.pelvis_drop_enabled:
                    need_drop = 0.0
                    for g_flag, (hox, tgt) in ((gl, (-self.hw, fl_xy)), (gr, (self.hw, fr_xy))):
                        if g_flag:
                            dx = abs(tgt[0] - (hip_x + hox))
                            if dx < self.max_leg_reach * 0.96:
                                max_dy = math.sqrt(max(0.0, (self.max_leg_reach * 0.965) ** 2 - dx * dx))
                                cur_dy = tgt[1] - hip_y
                                if cur_dy > max_dy:
                                    need_drop = max(need_drop, cur_dy - max_dy)
                    hip_y += need_drop

                tl, kl, el = _solve_leg_ik((hip_x - self.hw, hip_y), fl_xy, self.thigh_l, self.shin_l, bend_sign=f)
                tr, kr, er = _solve_leg_ik((hip_x + self.hw, hip_y), fr_xy, self.thigh_l, self.shin_l, bend_sign=f)
                ik_err = max(el, er)
                leg_dict = {
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) + roll_l * f,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) + roll_r * f,
                }
            else:
                # Open-loop FK walk (baseline — exhibits natural foot sliding & stiff knee!)
                sw_leg = math.sin(ph * math.tau)
                tl = -sw_leg * 28.0 * f
                tr = sw_leg * 28.0 * f
                kl = clamp(12.0 + (1.0 + sw_leg) * 26.0, 4.0, 120.0) * f
                kr = clamp(12.0 + (1.0 - sw_leg) * 26.0, 4.0, 120.0) * f
                leg_dict = {
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) * 0.72,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) * 0.72,
                }
                gl, sub_l, _ = self._subphase_roll(ph)
                gr, sub_r, _ = self._subphase_roll(ph + 0.5)

            # Opposing arm swing aligned with actual IK thigh wave (cos peaks at heel strike ph=0.0!)
            arm_sw = math.cos((ph - p.arm_phase_lag) * math.tau)
            elb_l = -p.elbow_flex_deg - 16.0 * max(0.0, arm_sw)
            elb_r = -p.elbow_flex_deg - 16.0 * max(0.0, -arm_sw)
            head_wave = math.cos((ph - 0.05 - p.head_lag_phase) * math.tau * 2.0)

            pose.angles_deg = {
                "pelvis": p.pelvis_tilt_deg * math.sin(ph * math.tau) * f,
                "torso": (p.torso_lean_deg + p.torso_bob_deg * bob_wave) * f,
                "neck": -p.torso_lean_deg * 0.35 * f,
                "head": (-p.torso_lean_deg * 0.5 * f + head_wave * 2.2 + head_pitch_extra_deg),
                "upper_arm_l": arm_sw * p.arm_swing_deg * f,
                "lower_arm_l": elb_l * f,
                "hand_l": 0.0,
                "upper_arm_r": -arm_sw * p.arm_swing_deg * f,
                "lower_arm_r": elb_r * f,
                "hand_r": 0.0,
                **leg_dict,
            }

        # Optional 2-bone arm reach override (reuses AF-04/MF4 reach logic for original anime scene!)
        if arm_reach_target is not None:
            wb_tmp = self.skel.evaluate_fk(pose, origin=(hip_x, hip_y))
            sh = wb_tmp["upper_arm_r"].start
            ua = self.skel.by_name["upper_arm_r"].length
            la = self.skel.by_name["lower_arm_r"].length
            u_w, l_loc, _, _ = solve_two_bone_ik(sh, arm_reach_target, ua, la, bend_sign=-f, min_elbow_deg=6.0, max_elbow_deg=135.0)
            pose.angles_deg["upper_arm_r"] = (u_w - wb_tmp["torso"].world_deg) - 180.0
            pose.angles_deg["lower_arm_r"] = l_loc

        if self.blend_t < 1.0:
            pose = blend_poses(self.last_pose, pose, ease_in_out_cubic(self.blend_t))
        self.last_pose = pose.copy()

        wb = self.skel.evaluate_fk(pose, origin=(hip_x, hip_y))
        # Clamp strictly only for bone/contact reporting? NO — keep un-clamped toe_dip measurement BEFORE clamp,
        # then clamp solely when `sole_pivot_comp` is active so baseline defects show honestly!
        raw_sole_y = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + self.ankle_sole
        toe_l_y = wb["foot_l"].end[1]
        toe_r_y = wb["foot_r"].end[1]
        raw_ground_pen = max(0.0, max(raw_sole_y, max(toe_l_y, toe_r_y) * 0.0 + raw_sole_y) - self.ground_y)
        toe_dip_px = max(0.0, max(toe_l_y, toe_r_y) - self.ground_y)

        if p.sole_pivot_comp and (gl or gr):
            pen = raw_sole_y - self.ground_y
            if pen > 0.0:
                hip_y -= pen
                wb = self.skel.evaluate_fk(pose, origin=(hip_x, hip_y))
            raw_sole_y = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + self.ankle_sole
            raw_ground_pen = max(0.0, raw_sole_y - self.ground_y)
            toe_dip_px = max(0.0, max(wb["foot_l"].end[1], wb["foot_r"].end[1]) - self.ground_y)

        bone_err = self.skel.max_joint_disconnect_px(wb)
        self.last_foot_xy = {"l": wb["foot_l"].start, "r": wb["foot_r"].start}
        return {
            "state": self.state,
            "phase": self.phase,
            "world_x": world_x,
            "hip_xy": (hip_x, hip_y),
            "wb": wb,
            "pose": pose,
            "contacts": (gl, gr),
            "subphases": (sub_l, sub_r),
            "lock_l": self.lock_x["l"],
            "lock_r": self.lock_x["r"],
            "ik_err_px": ik_err,
            "bone_err_px": bone_err,
            "ground_pen_px": raw_ground_pen,
            "toe_dip_px": toe_dip_px,
        }


def simulate_walk_sequence(
    spec: RigSpec,
    params: WalkSkillParams,
    *,
    fps: int = 30,
    duration_s: float = 4.5,
    speed_px_s: float = 155.0,
    start_x: float = 220.0,
    ground_y: float = 1460.0,
    include_stop_at_s: Optional[float] = 3.2,
    include_idle_until_s: float = 0.0,
) -> List[dict]:
    """Deterministic simulation of `idle -> walk -> stop` returning full per-frame snaps."""
    rig = ParameterizedWalkRig(spec, params, ground_y=ground_y)
    rig.reset(start_x)
    dt = 1.0 / float(fps)
    n_frames = int(round(duration_s * fps))
    wx = start_x
    snaps: List[dict] = []

    for i in range(n_frames):
        t = i * dt
        if t < include_idle_until_s:
            rig.set_state("idle", blend_s=0.14)
            vx = 0.0
        elif include_stop_at_s is not None and t >= include_stop_at_s:
            rig.set_state("stop", blend_s=0.14 if params.stop_decel_s > 0.01 else 0.02)
            if params.stop_decel_s > 0.01:
                u = clamp((t - include_stop_at_s) / params.stop_decel_s, 0.0, 1.0)
                vx = speed_px_s * ((1.0 - ease_in_out_cubic(u)) * 0.25)
            else:
                vx = 0.0
        else:
            rig.set_state("walk", blend_s=0.16)
            # Short natural ease-in acceleration when coming out of idle
            if include_idle_until_s > 0.0:
                u = clamp((t - include_idle_until_s) / 0.35, 0.0, 1.0)
                vx = speed_px_s * ease_in_out_cubic(u)
            else:
                vx = speed_px_s
        wx += vx * dt
        sn = rig.step(dt, world_x=wx, vx=vx)
        sn["frame_idx"] = i
        sn["t_s"] = round(t, 4)
        sn["vx"] = round(vx, 3)
        snaps.append(sn)
    return snaps


def draw_procedural_rig(
    img: np.ndarray,
    wb: Dict[str, WorldBone],
    spec: RigSpec,
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    scale: Optional[float] = None,
    ankle_sole: Optional[float] = None,
    show_skeleton: bool = False,
    show_pins: bool = False,
    contacts: Tuple[bool, bool] = (False, False),
    ground_y: float = 1460.0,
) -> None:
    """Clean cel-shaded procedural character renderer for ANY `RigSpec` (used for previews & Taro!)."""
    sc = scale if scale is not None else spec.default_scale
    pal = spec.palette
    ink = (18, 22, 30)
    a_sole = ankle_sole if ankle_sole is not None else float(spec.bone_lengths_unscaled["ankle_to_sole"]) * sc

    def pt(v: Vec2) -> Tuple[int, int]:
        return (int(round(v[0] - cam_x)), int(round(v[1] - cam_y)))

    def seg(bname: str, col: Tuple[int, int, int], w: int) -> None:
        b = wb[bname]
        cv2.line(img, pt(b.start), pt(b.end), ink, w + 8, cv2.LINE_AA)
        cv2.line(img, pt(b.start), pt(b.end), col, w, cv2.LINE_AA)

    # Ground contact shadow
    hx = wb["pelvis"].start[0] - cam_x
    cv2.ellipse(img, (int(round(hx)), int(round(ground_y - cam_y + 4))), (int(56 * sc), int(12 * sc)), 0.0, 0, 360, (10, 14, 20), -1, cv2.LINE_AA)

    def _shoe(side: str, col: Tuple[int, int, int]) -> None:
        b = wb[side]
        rad = math.radians(b.world_deg)
        c, s = math.cos(rad), math.sin(rad)
        nx, ny = -s, c
        pts = np.array([
            (b.start[0] - c * 14 * sc - cam_x, b.start[1] - s * 14 * sc - cam_y),
            (b.end[0] * 0.65 + b.start[0] * 0.35 - cam_x, b.end[1] * 0.65 + b.start[1] * 0.35 - cam_y),
            (b.end[0] * 0.65 + b.start[0] * 0.35 + nx * (a_sole * 0.45) - cam_x, b.end[1] * 0.65 + b.start[1] * 0.35 + ny * (a_sole * 0.45) - cam_y),
            (b.start[0] - c * 16 * sc + nx * (a_sole * 0.48) - cam_x, b.start[1] - s * 16 * sc + ny * (a_sole * 0.48) - cam_y),
        ], dtype=np.int32)
        cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, ink, 4, cv2.LINE_AA)

    dark_pants = tuple(max(0, int(c * 0.78)) for c in pal["pants"])
    dark_coat = tuple(max(0, int(c * 0.78)) for c in pal["coat"])

    # Back limbs
    seg("upper_leg_l", dark_pants, int(24 * sc))
    seg("lower_leg_l", dark_pants, int(20 * sc))
    _shoe("foot_l", pal["shoe"])
    seg("upper_arm_l", dark_coat, int(19 * sc))
    seg("lower_arm_l", dark_coat, int(16 * sc))
    cv2.circle(img, pt(wb["hand_l"].start), max(4, int(11 * sc)), pal["skin"], -1, cv2.LINE_AA)

    # Torso polygon with crisp accent collar
    ts, te = wb["torso"].start, wb["torso"].end
    rad = math.radians(wb["torso"].world_deg)
    nx, ny = -math.sin(rad), math.cos(rad)
    body = np.array([
        (ts[0] + nx * 32 * sc - cam_x, ts[1] + ny * 32 * sc - cam_y),
        (ts[0] - nx * 32 * sc - cam_x, ts[1] - ny * 32 * sc - cam_y),
        (te[0] - nx * 38 * sc - cam_x, te[1] - ny * 38 * sc - cam_y),
        (te[0] + nx * 38 * sc - cam_x, te[1] + ny * 38 * sc - cam_y),
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, body, pal["coat"], cv2.LINE_AA)
    cv2.polylines(img, [body], True, ink, 5, cv2.LINE_AA)
    cv2.line(img, pt((te[0] - nx * 28 * sc, te[1] - ny * 28 * sc)), pt((te[0] + nx * 28 * sc, te[1] + ny * 28 * sc)), pal["accent"], max(4, int(12 * sc)), cv2.LINE_AA)

    # Head + hair + eye
    hs, he = wb["head"].start, wb["head"].end
    hm = ((hs[0] + he[0]) * 0.5, (hs[1] + he[1]) * 0.5)
    hr = int(46 * sc)
    cv2.circle(img, pt(hm), hr, pal["skin"], -1, cv2.LINE_AA)
    cv2.circle(img, pt(hm), hr, ink, 5, cv2.LINE_AA)
    cv2.ellipse(img, (int(round(hm[0] - cam_x - 4 * sc)), int(round(hm[1] - cam_y - 18 * sc))), (hr + 4, int(hr * 0.72)), 0.0, 180, 360, pal["hair"], -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(hm[0] - cam_x + 18 * sc)), int(round(hm[1] - cam_y + 2 * sc))), max(3, int(6 * sc)), ink, -1, cv2.LINE_AA)

    # Front limbs
    seg("upper_leg_r", pal["pants"], int(25 * sc))
    seg("lower_leg_r", pal["pants"], int(21 * sc))
    _shoe("foot_r", pal["shoe"])
    seg("upper_arm_r", pal["coat"], int(20 * sc))
    seg("lower_arm_r", pal["coat"], int(17 * sc))
    cv2.circle(img, pt(wb["hand_r"].start), max(4, int(12 * sc)), pal["skin"], -1, cv2.LINE_AA)

    if show_skeleton:
        for b in wb.values():
            cv2.line(img, pt(b.start), pt(b.end), (71, 216, 220), 3, cv2.LINE_AA)
            cv2.circle(img, pt(b.start), 5, (255, 189, 89), -1, cv2.LINE_AA)
    if show_pins:
        for g, fname in ((contacts[0], "foot_l"), (contacts[1], "foot_r")):
            fx = int(round(wb[fname].start[0] - cam_x))
            gy = int(round(ground_y - cam_y))
            col = (112, 238, 156) if g else (255, 107, 107)
            cv2.circle(img, (fx, gy), 11, col, 3, cv2.LINE_AA)

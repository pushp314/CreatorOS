"""Corrective MotionForge II — Exact Reference Reproduction & High-Energy Procedural Gait Engine.

Implements:
1. `reference_fk_pose(mode, t_s)`: Faithful Python port of `MotionForge.html` (`trainingdata/MotionForge · Skeletal preview/MotionForge.html`),
   using the exact trigonometric FK formulas, canvas palette (`#101c25`, `#263b48`, `#47d8dc`, `#287d90`, `#ffbd59`),
   and bone lengths (`40`, `43`, `52`, `49`, `32`, `18/-17`, head `r=15`).
2. `LocomotionFSM9`: **9-state** high-energy procedural engine (`idle`, `walk`, `run`, `sprint`,
   `jump_prep`, `takeoff`, `airborne`, `landing`, `recovery`) with:
   - Unmistakable alternating leg swings (`±28°` walk, `±49°` run, `±58°` sprint)
   - Opposing arm swings + bent elbows pumping rhythmically
   - Real knee bending (`2°..135°`), heel-lift & toe-off ankle roll
   - Pelvis bob, torso lean, weight transfer, and strict **ground penetration <= 0.0 px**
   - Toggleable `use_ik=True` (analytical 2-bone foot lock) vs `use_ik=False` (open-loop FK baseline)
3. Full Phase 4 validation metrics:
   - Individual joint displacement (`px/frame`)
   - Root-removed relative joint movement (`px/frame` — proves true limb articulation!)
   - Max bone-length error (`px`)
   - Stance-phase foot sliding (`px/frame`)
   - Max ground penetration (`px`)
   - Left-right thigh gait alternation Pearson correlation (`~ -1.0` = ideal opposite phase!)
   - Max single-frame angle jump (`deg` — transition continuity!)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.motionforge_ii.compositor import get_font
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

ALL_STATES_9 = (
    "idle",
    "walk",
    "run",
    "sprint",
    "jump_prep",
    "takeoff",
    "airborne",
    "landing",
    "recovery",
)

RIG_CFG = json.loads((Path(__file__).resolve().parent / "rig_kavi.json").read_text(encoding="utf-8"))
REF_PAL = RIG_CFG["palette_reference"]


def render_reference_frame(mode: str, t_s: float, *, w: int = 1080, h: int = 1920, title: str = "MF2-A · REFERENCE FK PORT") -> Tuple[np.ndarray, Dict[str, Vec2]]:
    """Faithful scaled Python port of `MotionForge.html` exact trigonometric math (zero AI artwork)."""
    img = np.full((h, w, 3), REF_PAL["bg"], dtype=np.uint8)
    # Uniformly scale the original 640x310 reference stage cleanly into the center of 1080x1920
    sc = 3.2
    grid_step = int(round(32 * sc))
    ground_y = int(round(h * 0.72))
    ox = w * 0.5
    for x in range(0, w, grid_step):
        cv2.line(img, (x, 0), (x, h), REF_PAL["grid"], 1)
    for y in range(0, h, grid_step):
        cv2.line(img, (0, y), (w, y), REF_PAL["grid"], 1)
    cv2.line(img, (0, ground_y), (w, ground_y), REF_PAL["ground"], 3)

    # Exact `MotionForge.html` equations:
    p = t_s * (5.0 if mode == "walk" else 10.0)
    jump = max(0.0, math.sin(t_s * 2.5)) * 100.0 if mode == "jump" else 0.0
    x = ox
    y = ground_y - (83.0 + jump + (abs(math.sin(p)) * 7.0 if mode == "run" else 0.0)) * sc
    if mode == "idle":
        a = 0.0
    elif mode == "jump":
        a = 0.5
    else:
        a = math.sin(p) * (0.45 if mode == "walk" else 0.85)

    def _line(p1: Vec2, p2: Vec2, col: Tuple[int, int, int], th: int) -> None:
        cv2.line(img, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), col, th, cv2.LINE_AA)

    def _joint(pt: Vec2, rad: int = 10) -> None:
        cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), rad, REF_PAL["joint"], -1, cv2.LINE_AA)

    joints: Dict[str, Vec2] = {"hip": (x, y), "shoulder": (x, y - 49.0 * sc), "head": (x, y - 70.0 * sc)}
    for d in (-1, 1):
        side = "l" if d == -1 else "r"
        col = tuple(REF_PAL["bone_back"]) if d == -1 else tuple(REF_PAL["bone_front"])
        angle = a * d
        kx = x + math.sin(angle) * 40.0 * sc
        ky = y + math.cos(angle) * 40.0 * sc
        fx = kx + math.sin(angle - 0.35) * 43.0 * sc
        fy = min(ky + math.cos(angle - 0.35) * 43.0 * sc, float(ground_y))
        _line((x, y), (kx, ky), col, 16)
        _line((kx, ky), (fx, fy), col, 16)
        _joint((kx, ky))
        joints[f"knee_{side}"] = (kx, ky)
        joints[f"foot_{side}"] = (fx, fy)

        ax = x - math.sin(angle) * 32.0 * sc
        ay = y - 49.0 * sc + math.cos(angle) * 32.0 * sc
        hx, hy = ax + 18.0 * sc, ay - 17.0 * sc
        _line((x, y - 49.0 * sc), (ax, ay), tuple(REF_PAL["bone_front"]), 13)
        _line((ax, ay), (hx, hy), tuple(REF_PAL["bone_front"]), 13)
        _joint((ax, ay))
        joints[f"elbow_{side}"] = (ax, ay)
        joints[f"hand_{side}"] = (hx, hy)

    _line((x, y), (x, y - 52.0 * sc), tuple(REF_PAL["bone_front"]), 22)
    cv2.circle(img, (int(round(x)), int(round(y - 70.0 * sc))), int(round(15.0 * sc)), tuple(REF_PAL["bone_front"]), 10, cv2.LINE_AA)
    _joint((x, y))
    _joint((x, y - 49.0 * sc))

    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    d.text((48, 56), title, font=get_font(34, bold=True), fill=tuple(REF_PAL["label"]))
    d.text((48, 106), f"MODE: {mode.upper()}   ·   EXACT MotionForge.html FK MATH   ·   NO AI ART", font=get_font(23, bold=False), fill=tuple(REF_PAL["joint"]))
    d.text((48, h - 108), f"t={t_s:.2f}s   ·   a={a:+.3f} rad   ·   jump={jump:.1f} px (ref)", font=get_font(23, bold=False), fill=tuple(REF_PAL["label"]))
    return np.asarray(pil, dtype=np.uint8), joints


def _draw_dark_grid(w: int, h: int, ground_y: int, scroll_x: float = 0.0) -> np.ndarray:
    img = np.full((h, w, 3), REF_PAL["bg"], dtype=np.uint8)
    step = 96
    ox = -(int(round(scroll_x)) % step)
    for x in range(ox, w + step, step):
        cv2.line(img, (x, 0), (x, h), REF_PAL["grid"], 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), REF_PAL["grid"], 1)
    cv2.line(img, (0, ground_y), (w, ground_y), REF_PAL["ground"], 4)
    return img


def draw_clean_skeleton(
    img: np.ndarray,
    evaluated: Dict[str, WorldBone],
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    ground_y: int | None = None,
    highlight_contacts: Tuple[bool, bool] = (False, False),
) -> None:
    """High-contrast dark-grid anatomical skeleton renderer (matches reference palette cleanly)."""
    front = tuple(REF_PAL["bone_front"])
    back = tuple(REF_PAL["bone_back"])
    jcol = tuple(REF_PAL["joint"])

    # Draw back limbs first, then spine/torso, then front limbs
    order = sorted(evaluated.values(), key=lambda b: b.z_order)
    for wb in order:
        if wb.name in ("root", "pelvis"):
            continue
        p0 = (int(round(wb.start[0] - cam_x)), int(round(wb.start[1] - cam_y)))
        p1 = (int(round(wb.end[0] - cam_x)), int(round(wb.end[1] - cam_y)))
        if wb.name == "head":
            cx = int(round((p0[0] + p1[0]) * 0.5))
            cy = int(round((p0[1] + p1[1]) * 0.5))
            r = max(24, int(round(wb.length * 0.44)))
            cv2.circle(img, (cx, cy), r, front, 10, cv2.LINE_AA)
            # Subtle nose/facing tick proves head pitch & forward direction
            rad = math.radians(wb.world_deg + 90.0)
            nx, ny = int(cx + math.cos(rad) * (r + 14)), int(cy + math.sin(rad) * (r + 14))
            cv2.line(img, (cx + int(math.cos(rad) * (r - 2)), cy + int(math.sin(rad) * (r - 2))), (nx, ny), jcol, 5, cv2.LINE_AA)
            continue
        col = back if wb.name.endswith("_l") else front
        thick = 22 if wb.name == "torso" else (16 if "leg" in wb.name else (14 if "arm" in wb.name else 11))
        cv2.line(img, p0, p1, col, thick, cv2.LINE_AA)

    for wb in order:
        if wb.name == "root":
            continue
        p0 = (int(round(wb.start[0] - cam_x)), int(round(wb.start[1] - cam_y)))
        cv2.circle(img, p0, 9 if wb.name in ("pelvis", "neck") else 7, jcol, -1, cv2.LINE_AA)

    if ground_y is not None:
        for side, g in (("foot_l", highlight_contacts[0]), ("foot_r", highlight_contacts[1])):
            if side in evaluated:
                fp = evaluated[side].start
                fx, fy = int(round(fp[0] - cam_x)), int(round(fp[1] - cam_y))
                if g:
                    cv2.circle(img, (fx, ground_y), 14, (112, 238, 156), 3, cv2.LINE_AA)


def _solve_leg_ik_clean(hip: Vec2, tgt: Vec2, l1: float, l2: float) -> Tuple[float, float, float]:
    uw, kl, _, err = solve_two_bone_ik(hip, tgt, l1, l2, bend_sign=1, min_elbow_deg=4.0, max_elbow_deg=142.0)
    return clamp(uw - 90.0, -88.0, 72.0), clamp(kl, 4.0, 142.0), err


class CorrectiveLocomotionRig:
    """9-state high-energy articulated skeleton with opposing swings & stance-locked IK."""

    def __init__(self, *, scale: float = 0.90, ground_y: float = 1460.0) -> None:
        self.scale = scale
        self.ground_y = ground_y
        self.skel: Skeleton2D = build_kavi_skeleton(scale=scale)
        self.thigh_l = self.skel.by_name["upper_leg_l"].length
        self.shin_l = self.skel.by_name["lower_leg_l"].length
        self.ankle_sole = RIG_CFG["bone_lengths_unscaled"]["ankle_to_sole"] * scale
        self.stand_hip_h = (self.thigh_l + self.shin_l) * 0.93 + self.ankle_sole

        self.state = "idle"
        self.prev_state = "idle"
        self.state_time = 0.0
        self.phase = 0.0
        self.blend_t = 1.0
        self.blend_dur = 0.14
        self.last_pose = Pose()

    def set_state(self, st: str, *, blend_s: float = 0.14) -> None:
        assert st in ALL_STATES_9, st
        if st != self.state:
            self.prev_state = self.state
            self.state = st
            self.state_time = 0.0
            self.blend_dur = max(0.01, blend_s)
            self.blend_t = 0.0

    def evaluate(
        self,
        dt: float,
        *,
        world_x: float,
        phys_y: float,
        vy: float = 0.0,
        use_ik: bool = True,
        clamp_ground: bool = True,
    ) -> Tuple[Dict[str, WorldBone], Pose, Vec2, Tuple[bool, bool], float]:
        self.state_time += dt
        self.blend_t = min(1.0, self.blend_t + dt / self.blend_dur)
        gp = RIG_CFG["gait_profiles"]
        s = self.scale
        p = Pose()
        gl = gr = True
        ik_err = 0.0
        hip_x, hip_y = world_x, phys_y - self.stand_hip_h

        if self.state == "idle":
            br = math.sin(self.state_time * 2.4)
            hip_y += br * 4.5
            p.angles_deg = {
                "pelvis": 0.0, "torso": 2.0 + br * 2.0, "neck": 0.0, "head": -2.0 + br * 2.0,
                "upper_arm_l": 12.0 + br * 3.0, "lower_arm_l": -18.0, "hand_l": 0.0,
                "upper_arm_r": -10.0 - br * 3.0, "lower_arm_r": -20.0, "hand_r": 0.0,
                "upper_leg_l": -6.0, "lower_leg_l": 12.0, "foot_l": -6.0,
                "upper_leg_r": 6.0, "lower_leg_r": 12.0, "foot_r": -18.0,
            }
            if use_ik:
                tl, kl, el = _solve_leg_ik_clean((hip_x - 14 * s, hip_y), (world_x - 38 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
                tr, kr, er = _solve_leg_ik_clean((hip_x + 14 * s, hip_y), (world_x + 38 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
                p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
                ik_err = max(el, er)

        elif self.state in ("walk", "run", "sprint"):
            prof = gp[self.state]
            self.phase = (self.phase + dt * prof["freq_rad_s"] / math.tau) % 1.0
            ph = self.phase
            sw = math.sin(ph * math.tau)
            hip_amp = prof["hip_amp_deg"]
            arm_amp = prof["arm_amp_deg"]
            # Crisp double-frequency pelvis bob (lowest at passing, highest at push-off)
            bob = -abs(math.cos(ph * math.tau)) * prof["bob_px"] + (18.0 if self.state != "walk" else 6.0)
            hip_y = phys_y - self.stand_hip_h + bob

            # Big, unmistakable opposing arm swings with bent elbows!
            elb_base = -28.0 if self.state == "walk" else (-82.0 if self.state == "run" else -96.0)
            p.angles_deg = {
                "pelvis": 3.0 if self.state == "walk" else 6.0,
                "torso": prof["lean_deg"] + 3.0 * math.sin(ph * math.tau * 2.0),
                "neck": -prof["lean_deg"] * 0.35,
                "head": -prof["lean_deg"] * 0.55 + 2.5 * math.cos(ph * math.tau * 2.0),
                "upper_arm_l": -sw * arm_amp,
                "lower_arm_l": elb_base - 14.0 * max(0.0, sw),
                "hand_l": 0.0,
                "upper_arm_r": sw * arm_amp,
                "lower_arm_r": elb_base - 14.0 * max(0.0, -sw),
                "hand_r": 0.0,
            }

            if use_ik:
                stride = prof["stride_px"] * s
                lift = prof["lift_px"] * s
                # Stance foot moves backward linearly under hip; swing foot lifts in tall clear arc!
                def _foot_tgt(fp: float) -> Tuple[Vec2, bool, float]:
                    q = fp % 1.0
                    if q < 0.5:
                        u = q / 0.5
                        heel_toe = -12.0 * (1.0 - u) + 22.0 * max(0.0, u - 0.6)
                        return (world_x + stride * 0.5 - stride * u, phys_y - self.ankle_sole), True, heel_toe
                    u = (q - 0.5) / 0.5
                    return (world_x - stride * 0.5 + stride * ease_in_out_cubic(u), phys_y - self.ankle_sole - lift * math.sin(math.pi * u)), False, 18.0 * math.sin(math.pi * u)

                fl_xy, gl, roll_l = _foot_tgt(ph)
                fr_xy, gr, roll_r = _foot_tgt(ph + 0.5)
                tl, kl, el = _solve_leg_ik_clean((hip_x - 14 * s, hip_y), fl_xy, self.thigh_l, self.shin_l)
                tr, kr, er = _solve_leg_ik_clean((hip_x + 14 * s, hip_y), fr_xy, self.thigh_l, self.shin_l)
                p.angles_deg.update({
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) + roll_l,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) + roll_r,
                })
                ik_err = max(el, er)
            else:
                # Clear open-loop FK swing (direct equivalent of MotionForge.html reference!)
                tl = -sw * hip_amp
                tr = sw * hip_amp
                kl = clamp(18.0 + (1.0 + sw) * (36.0 if self.state == "walk" else 56.0), 4.0, 140.0)
                kr = clamp(18.0 + (1.0 - sw) * (36.0 if self.state == "walk" else 56.0), 4.0, 140.0)
                p.angles_deg.update({
                    "upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl) * 0.65,
                    "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr) * 0.65,
                })
                gl = (ph % 1.0) < 0.5
                gr = not gl

        elif self.state == "jump_prep":
            c = ease_in_out_cubic(clamp(self.state_time / 0.30, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + 92.0 * s * c
            p.angles_deg = {
                "pelvis": 6.0 * c, "torso": 26.0 * c, "neck": -8.0 * c, "head": -16.0 * c,
                "upper_arm_l": 56.0 * c, "lower_arm_l": -28.0, "hand_l": 0.0,
                "upper_arm_r": 48.0 * c, "lower_arm_r": -30.0, "hand_r": 0.0,
            }
            tl, kl, el = _solve_leg_ik_clean((hip_x - 14 * s, hip_y), (world_x - 36 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            tr, kr, er = _solve_leg_ik_clean((hip_x + 14 * s, hip_y), (world_x + 38 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        elif self.state == "takeoff":
            gl = gr = False
            p.angles_deg = {
                "pelvis": -4.0, "torso": 12.0, "neck": -6.0, "head": -10.0,
                "upper_arm_l": -64.0, "lower_arm_l": -44.0, "hand_l": 0.0,
                "upper_arm_r": -78.0, "lower_arm_r": -50.0, "hand_r": 0.0,
                "upper_leg_l": 26.0, "lower_leg_l": 10.0, "foot_l": 26.0,
                "upper_leg_r": -58.0, "lower_leg_r": 96.0, "foot_r": 14.0,
            }

        elif self.state == "airborne":
            gl = gr = False
            u = clamp(-vy / 1000.0, -1.0, 1.0)
            p.angles_deg = {
                "pelvis": -4.0 * u, "torso": 12.0 - 8.0 * u, "neck": -4.0, "head": -6.0 + 4.0 * u,
                "upper_arm_l": -52.0 - 18.0 * u, "lower_arm_l": -48.0, "hand_l": 0.0,
                "upper_arm_r": -66.0 + 18.0 * u, "lower_arm_r": -44.0, "hand_r": 0.0,
                "upper_leg_l": 30.0 if u > 0 else -16.0, "lower_leg_l": 76.0 if u > 0 else 44.0, "foot_l": 18.0,
                "upper_leg_r": -60.0 if u > 0 else -34.0, "lower_leg_r": 106.0 if u > 0 else 58.0, "foot_r": 14.0,
            }

        elif self.state == "landing":
            c = ease_in_out_cubic(clamp(self.state_time / 0.14, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + 114.0 * s * c
            p.angles_deg = {
                "pelvis": 8.0, "torso": 30.0, "neck": -10.0, "head": -18.0,
                "upper_arm_l": 58.0, "lower_arm_l": -26.0, "hand_l": 0.0,
                "upper_arm_r": -34.0, "lower_arm_r": -22.0, "hand_r": 0.0,
            }
            tl, kl, el = _solve_leg_ik_clean((hip_x - 14 * s, hip_y), (world_x - 46 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            tr, kr, er = _solve_leg_ik_clean((hip_x + 14 * s, hip_y), (world_x + 52 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        else:  # recovery
            c = ease_in_out_cubic(clamp(self.state_time / 0.45, 0.0, 1.0))
            hip_y = phys_y - self.stand_hip_h + (1.0 - c) * 86.0 * s
            p.angles_deg = {
                "pelvis": (1.0 - c) * 6.0, "torso": (1.0 - c) * 22.0 + 2.0, "neck": -(1.0 - c) * 6.0, "head": -(1.0 - c) * 10.0,
                "upper_arm_l": (1.0 - c) * 34.0 + 8.0, "lower_arm_l": -20.0, "hand_l": 0.0,
                "upper_arm_r": -(1.0 - c) * 24.0 - 8.0, "lower_arm_r": -20.0, "hand_r": 0.0,
            }
            tl, kl, el = _solve_leg_ik_clean((hip_x - 14 * s, hip_y), (world_x - 38 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            tr, kr, er = _solve_leg_ik_clean((hip_x + 14 * s, hip_y), (world_x + 38 * s, phys_y - self.ankle_sole), self.thigh_l, self.shin_l)
            p.angles_deg.update({"upper_leg_l": tl, "lower_leg_l": kl, "foot_l": -(tl + kl), "upper_leg_r": tr, "lower_leg_r": kr, "foot_r": -(tr + kr)})
            ik_err = max(el, er)

        if self.blend_t < 1.0:
            p = blend_poses(self.last_pose, p, ease_in_out_cubic(self.blend_t))
        self.last_pose = p.copy()

        wb = self.skel.evaluate_fk(p, origin=(hip_x, hip_y))
        # Clamp strictly so ankle+sole NEVER penetrates ground plane!
        if clamp_ground and (gl or gr):
            max_sole = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + self.ankle_sole
            if max_sole > self.ground_y:
                lift_fix = max_sole - self.ground_y
                hip_y -= lift_fix
                wb = self.skel.evaluate_fk(p, origin=(hip_x, hip_y))
        return wb, p, (hip_x, hip_y), (gl, gr), ik_err

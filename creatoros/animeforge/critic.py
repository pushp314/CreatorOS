"""Deterministic Un-Clamped Automated Motion Critic (`critic.py`).

Clearly marked `auto_only`: measures real kinematic defects (foot sliding, ground
penetration, knee popping, bone disconnect, arm/leg stiffness, vertical weight transfer,
stopping snap/overshoot) and maps observed defects to targeted parameter corrections.
Never populates `human_score` and never clamps measurements to pass.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from creatoros.animeforge.schema import WalkSkillParams


def evaluate_walk_sequence(
    snaps: List[dict],
    *,
    ground_y: float = 1460.0,
    leg_len_px: float = 290.0,
    ankle_sole_px: float = 74.0,
) -> Dict[str, Any]:
    """Return un-clamped kinematic metrics, defect tags, and weighted 0–100 `auto_score`."""
    world_slides: List[float] = []
    ground_pens: List[float] = []
    toe_dips: List[float] = []
    bone_errs: List[float] = []
    knee_vels: List[float] = []
    walk_thigh_l: List[float] = []
    walk_arm_l: List[float] = []
    walk_hip_y: List[float] = []
    stop_foot_jumps: List[float] = []

    prev_fl = prev_fr = None
    prev_kl = prev_kr = None
    prev_state = None
    prev_stop_fl = prev_stop_fr = None

    for sn in snaps:
        wb = sn["wb"]
        st = sn["state"]
        gl, gr = sn["contacts"]
        bone_errs.append(float(sn["bone_err_px"]))
        ground_pens.append(float(sn["ground_pen_px"]))
        toe_dips.append(float(sn.get("toe_dip_px", 0.0)))

        kl = float(sn["pose"].angles_deg.get("lower_leg_l", 0.0))
        kr = float(sn["pose"].angles_deg.get("lower_leg_r", 0.0))
        if prev_kl is not None:
            knee_vels.append(max(abs(kl - prev_kl), abs(kr - prev_kr)))
        prev_kl, prev_kr = kl, kr

        if st == "walk":
            walk_thigh_l.append(float(wb["upper_leg_l"].world_deg))
            walk_arm_l.append(float(wb["upper_arm_l"].world_deg))
            walk_hip_y.append(float(sn["hip_xy"][1]))
            if gl and prev_fl is not None and prev_state == "walk":
                world_slides.append(abs(wb["foot_l"].start[0] - prev_fl[0]))
            if gr and prev_fr is not None and prev_state == "walk":
                world_slides.append(abs(wb["foot_r"].start[0] - prev_fr[0]))
            prev_fl = wb["foot_l"].start if gl else None
            prev_fr = wb["foot_r"].start if gr else None
            prev_stop_fl = wb["foot_l"].start
            prev_stop_fr = wb["foot_r"].start
        elif st == "stop":
            if prev_stop_fl is not None and prev_stop_fr is not None and prev_state in ("walk", "stop"):
                stop_foot_jumps.append(
                    max(
                        abs(wb["foot_l"].start[0] - prev_stop_fl[0]),
                        abs(wb["foot_r"].start[0] - prev_stop_fr[0]),
                    )
                )
            prev_stop_fl = wb["foot_l"].start
            prev_stop_fr = wb["foot_r"].start
            prev_fl = prev_fr = None
        else:
            prev_fl = prev_fr = None
        prev_state = st

    slide_mean = float(np.mean(world_slides)) if world_slides else 0.0
    slide_p95 = float(np.percentile(world_slides, 95)) if world_slides else 0.0
    max_gpen = float(max(ground_pens)) if ground_pens else 0.0
    max_toe_dip = float(max(toe_dips)) if toe_dips else 0.0
    max_bone_err = float(max(bone_errs)) if bone_errs else 0.0
    max_knee_vel = float(max(knee_vels)) if knee_vels else 0.0
    stop_jump = float(max(stop_foot_jumps)) if stop_foot_jumps else 0.0

    # Arm vs leg opposition correlation during walk (negative = opposing natural swing!)
    arm_leg_corr = 0.0
    if len(walk_thigh_l) >= 12:
        a = np.array(walk_thigh_l, dtype=np.float64)
        b = np.array(walk_arm_l, dtype=np.float64)
        if a.std() > 1e-5 and b.std() > 1e-5:
            arm_leg_corr = float(np.corrcoef(a, b)[0, 1])

    # Arm swing range check
    arm_range_deg = float(max(walk_arm_l) - min(walk_arm_l)) if walk_arm_l else 0.0
    # Vertical hip weight-transfer amplitude normalized by leg length
    hip_amp_px = (float(max(walk_hip_y) - min(walk_hip_y)) * 0.5) if walk_hip_y else 0.0
    hip_bob_eff = hip_amp_px / max(1.0, leg_len_px)

    # Identify specific objective defect tags!
    defects: List[str] = []
    if slide_mean > 1.0 or slide_p95 > 2.2:
        defects.append("foot_sliding")
    if max_gpen > 1.0:
        defects.append("ground_penetration")
    if max_bone_err > 0.05:
        defects.append("bone_deformation")
    if max_knee_vel > 18.0:
        defects.append("knee_pop_snap")
    if arm_range_deg < 36.0 or arm_leg_corr > -0.50:
        defects.append("stiff_arms")
    if hip_bob_eff < 0.020:
        defects.append("no_weight_transfer")
    elif hip_bob_eff > 0.075:
        defects.append("excessive_bounce")
    if stop_jump > 10.0:
        defects.append("abrupt_stop_snap")

    # Component scores (sum = 100.0 points, un-clamped, honest, reproducible!)
    # 1. Foot stability (32 pts)
    s_foot = 32.0 * math.exp(-slide_mean / 2.2) * (0.85 if slide_p95 > 3.0 else 1.0)
    # 2. Ground contact integrity (14 pts)
    s_ground = max(0.0, 14.0 - max_gpen * 2.2)
    # 3. Joint smoothness / no knee pop (14 pts)
    s_joint = 14.0 * max(0.0, 1.0 - max(0.0, max_knee_vel - 8.0) / 28.0)
    # 4. Bone integrity (10 pts)
    s_bone = max(0.0, 10.0 - max_bone_err * 20.0)
    # 5. Weight transfer naturalness (12 pts) — peaks cleanly inside [0.028, 0.058]
    if 0.028 <= hip_bob_eff <= 0.058:
        s_weight = 12.0
    elif hip_bob_eff < 0.028:
        s_weight = 12.0 * max(0.0, hip_bob_eff / 0.028)
    else:
        s_weight = 12.0 * max(0.0, 1.0 - (hip_bob_eff - 0.058) / 0.075)
    # 6. Opposing arm swing (10 pts)
    opp_bonus = max(0.0, -arm_leg_corr)
    rng_bonus = min(1.0, arm_range_deg / 54.0)
    s_arms = 10.0 * (0.60 * opp_bonus + 0.40 * rng_bonus)
    # 7. Smooth stopping transition (8 pts)
    s_stop = max(0.0, 8.0 * max(0.0, 1.0 - max(0.0, stop_jump - 1.5) / 22.0))

    auto_score = round(s_foot + s_ground + s_joint + s_bone + s_weight + s_arms + s_stop, 2)
    return {
        "evaluator_type": "automated_kinematic_critic_v1",
        "auto_score": auto_score,
        "human_score": None,  # strictly reserved for human supervisor!
        "component_scores": {
            "foot_stability_32": round(s_foot, 2),
            "ground_contact_14": round(s_ground, 2),
            "joint_smoothness_14": round(s_joint, 2),
            "bone_integrity_10": round(s_bone, 2),
            "weight_transfer_12": round(s_weight, 2),
            "arm_opposition_10": round(s_arms, 2),
            "stop_smoothness_8": round(s_stop, 2),
        },
        "metrics": {
            "world_stance_slide_mean_px_f": round(slide_mean, 3),
            "world_stance_slide_p95_px_f": round(slide_p95, 3),
            "stance_slide_samples": len(world_slides),
            "max_ground_penetration_px": round(max_gpen, 3),
            "max_toe_dip_px": round(max_toe_dip, 3),
            "max_bone_len_err_px": round(max_bone_err, 5),
            "max_knee_vel_deg_f": round(max_knee_vel, 2),
            "arm_leg_counter_corr": round(arm_leg_corr, 4),
            "arm_swing_range_deg": round(arm_range_deg, 2),
            "hip_bob_ratio_eff": round(hip_bob_eff, 4),
            "stop_foot_jump_px": round(stop_jump, 2),
        },
        "defects": defects,
        "transfer_gate_ok": bool(
            slide_mean <= 1.0
            and max_gpen <= 1.0
            and max_bone_err <= 0.05
            and stop_jump <= 6.0
        ),
    }


def suggest_corrections(defects: List[str], current: WalkSkillParams) -> List[str]:
    """Map concrete detected defects to targeted, non-random parameter corrections."""
    hints: List[str] = []
    if "foot_sliding" in defects:
        if not current.use_ik:
            hints.append("enable_analytical_2bone_ik")
        elif not current.use_world_lock:
            hints.append("enable_persistent_world_foot_lock")
        else:
            hints.append("tune_duty_factor_and_stride_ratio")
    if "knee_pop_snap" in defects:
        hints.append("enable_pelvis_reachability_drop")
    if "ground_penetration" in defects:
        hints.append("enable_sole_pivot_height_compensation")
    if "no_weight_transfer" in defects:
        hints.append("increase_hip_bob_ratio_to_0.04")
    if "excessive_bounce" in defects:
        hints.append("reduce_hip_bob_ratio_to_0.042")
    if "stiff_arms" in defects:
        hints.append("increase_arm_swing_with_phase_lag_and_elbow_whip")
    if "abrupt_stop_snap" in defects:
        hints.append("enable_smooth_stop_deceleration")
    return hints

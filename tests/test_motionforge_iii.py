"""Automated Regression & Unit Tests for MotionForge III (Phase 3–9)."""

from __future__ import annotations

import math
import unittest

from experiments.motionforge_iii.anime_principles import AnimePrinciplesConfig, apply_squash_stretch
from experiments.motionforge_iii.character_pack import load_character_pack
from experiments.motionforge_iii.locomotion import (
    AdvancedLocomotionRig,
    compute_locomotion_metrics,
    extract_body_anchors,
)
from experiments.motionforge_iii.mesh_skin import build_two_bone_chain_mesh, deform_mesh_lbs
from experiments.motionforge_iii.secondary_physics import SecondaryRigPhysics, VerletRibbon
from experiments.motionforge_iii.voice_and_face import (
    build_viseme_track,
    generate_blink_schedule,
    normalize_for_tts,
)


class TestMotionForgeIII(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pack = load_character_pack("kavi")

    def test_character_pack_agnostic_load(self) -> None:
        self.assertEqual(self.pack.character_id, "kavi")
        self.assertIn("walk", self.pack.gait_profiles)
        self.assertIn("three_quarter", self.pack.face_anchors)

    def test_scarf_anchor_exact_and_no_crouch_spike(self) -> None:
        """Regression #1 & #2: collar uses exact wb['torso'].end and deep landing crouch never spikes above collar."""
        rig = AdvancedLocomotionRig(self.pack)
        phys = SecondaryRigPhysics(ground_y=1460.0, start_x=400.0, fixed_dt=1.0 / 240.0, constraint_iters=10)
        dt = 1.0 / 30.0
        for i in range(180):
            t = i * dt
            if t < 1.0:
                rig.set_state("run"); vx = 390.0
            elif t < 1.3:
                rig.set_state("jump_prep"); vx = 80.0
            elif t < 1.4:
                if rig.state != "takeoff":
                    rig.set_state("takeoff"); phys.trigger_jump(-1060.0)
                vx = 320.0
            elif not phys.grounded:
                rig.set_state("airborne"); vx = 320.0
            else:
                if rig.state == "airborne":
                    rig.set_state("landing")
                elif rig.state == "landing" and rig.state_time > 0.28:
                    rig.set_state("recovery")
                vx = 0.0
            wb, _, _, _, _, _ = rig.evaluate(dt, world_x=phys.x, phys_y=phys.y, vx=phys.vx, vy=phys.vy)
            anc = extract_body_anchors(wb, scale=rig.scale)
            # Confirm collar anchor sits tightly along exact torso bone end (within 22 px along bone)
            dist = math.hypot(anc["collar_xy"][0] - wb["torso"].end[0], anc["collar_xy"][1] - wb["torso"].end[1])
            self.assertLess(dist, 22.0)
            phys.step_frame(
                dt, target_vx=vx,
                collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"],
                hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"],
                torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"],
                wind_gust=1.2,
            )
        rep = phys.stability_report()
        self.assertLess(rep["scarf_max_stretch_pct"], 12.0, f"Excessive scarf stretch: {rep}")
        self.assertLess(rep["scarf_max_above_collar_px"], 70.0, f"Scarf spiked above collar: {rep}")

    def test_persistent_world_foot_lock_beats_mf2c_target(self) -> None:
        """EXP-28 research target: <= 1.216 px/f stance foot slide on translating walk+run (vs 6.078 MF2-C)."""
        rig = AdvancedLocomotionRig(self.pack)
        dt = 1.0 / 30.0
        x = 300.0
        snaps = []
        for i in range(360):
            t = i * dt
            if t < 6.0:
                rig.set_state("walk"); vx = 205.0
            else:
                rig.set_state("run"); vx = 395.0
            x += vx * dt
            wb, pose, _, contacts, _, _ = rig.evaluate(dt, world_x=x, phys_y=1460.0, vx=vx, use_ik=True, use_world_lock=True)
            snaps.append({
                "wb": wb, "state": rig.state, "contacts": contacts,
                "bone_err": rig.skel.max_joint_disconnect_px(wb),
                "pose_angles": dict(pose.angles_deg),
            })
        m = compute_locomotion_metrics(snaps, translating=True, ankle_sole_px=rig.ankle_sole, ground_y_px=1460.0)
        self.assertEqual(m["max_bone_len_err_px"], 0.0)
        self.assertEqual(m["max_ground_penetration_px"], 0.0)
        self.assertIsNotNone(m["world_stance_slide_mean_px_f"])
        self.assertLessEqual(m["world_stance_slide_mean_px_f"], 1.216, f"Missed target: {m}")
        # Foot-X relative alternation is strongly opposite-phase (~ -0.9); IK thigh corr is negative (~ -0.5)
        self.assertLess(m["per_state_lr_thigh_corr"]["walk"], -0.45, f"Walk thigh corr weak: {m}")
        self.assertLess(m["per_state_lr_thigh_corr"]["run"], -0.45, f"Run thigh corr weak: {m}")
        self.assertLess(m["per_state_lr_foot_x_corr"]["walk"], -0.70, f"Walk foot-X corr weak: {m}")
        self.assertLess(m["per_state_lr_foot_x_corr"]["run"], -0.85, f"Run foot-X corr weak: {m}")

    def test_lbs_mesh_no_inverted_triangles_at_90deg_bend(self) -> None:
        parts, meta = self.pack.load_parts()
        pm = meta["parts"]
        mesh = build_two_bone_chain_mesh(
            "leg_r", parts["upper_leg_r"], tuple(pm["upper_leg_r"]["pivot_px"]), tuple(pm["upper_leg_r"]["tip_px"]),
            parts["lower_leg_r"], tuple(pm["lower_leg_r"]["pivot_px"]), tuple(pm["lower_leg_r"]["tip_px"]),
        )
        _, stats_c = deform_mesh_lbs(mesh, hip_or_shoulder_xy=(500.0, 900.0), hinge_xy=(500.0, 1040.0), bone0_world_deg=90.0, bone1_world_deg=170.0, scale=0.90, bulge_compensate=False)
        _, stats_d = deform_mesh_lbs(mesh, hip_or_shoulder_xy=(500.0, 900.0), hinge_xy=(500.0, 1040.0), bone0_world_deg=90.0, bone1_world_deg=170.0, scale=0.90, bulge_compensate=True)
        self.assertEqual(stats_c["inverted_tris"], 0, f"Inverted tris in LBS C: {stats_c}")
        self.assertEqual(stats_d["inverted_tris"], 0, f"Inverted tris in LBS D: {stats_d}")

    def test_voice_viseme_and_principles_isolation(self) -> None:
        spoken = normalize_for_tts("IK cuts slide to 0.4 px/f at -14 LUFS.")
        self.assertIn("eye kay", spoken)
        self.assertIn("pixels per frame", spoken)
        self.assertIn("luffs", spoken)
        blinks = generate_blink_schedule(300, 30, seed=2027)
        self.assertGreater(float(blinks.max()), 0.8)
        vis, opn = build_viseme_track([{"word": "hello", "start": 0.2, "end": 0.8}], None, 60, 30)
        self.assertEqual(len(vis), 60)
        self.assertEqual(float(opn.max()), 0.0)  # No WAV -> zero phantom mouth flapping!
        pure = AnimePrinciplesConfig.pure_math()
        sx, sy = apply_squash_stretch({}, (0, 0), 0.78, gain=pure.squash_stretch_gain)
        self.assertEqual((sx, sy), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()

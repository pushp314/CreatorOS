"""Automated unit & integration tests for Operation MotionForge II (`tests/test_motionforge_ii.py`)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from experiments.motionforge_ii.physics_sim import VerletChain, WorldPhysics
from experiments.motionforge_ii.rig_core import (
    Pose,
    blend_poses,
    build_kavi_skeleton,
    solve_ccd,
    solve_fabrik,
    solve_two_bone_ik,
)
from experiments.motionforge_ii.state_machine import ALL_STATES, AnimationStateMachine


class MotionForgeIITests(unittest.TestCase):
    def test_skeleton_hierarchy_connectivity_and_joint_limits(self) -> None:
        skel = build_kavi_skeleton(scale=0.86)
        extreme = Pose(angles_deg={
            "upper_leg_l": 999.0,
            "lower_leg_l": -500.0,
            "upper_arm_r": 999.0,
            "lower_arm_r": -999.0,
            "head": 200.0,
        })
        wb = skel.evaluate_fk(extreme, origin=(500.0, 1100.0))
        self.assertEqual(len(wb), 17)
        # Direct bone chains must have zero disconnect (< 1e-4 px)
        self.assertLess(skel.max_joint_disconnect_px(wb), 1e-4)
        # Joint rotation limits strictly enforced
        self.assertLessEqual(wb["lower_leg_l"].local_deg, skel.by_name["lower_leg_l"].max_local_deg)
        self.assertGreaterEqual(wb["lower_leg_l"].local_deg, skel.by_name["lower_leg_l"].min_local_deg)
        self.assertLessEqual(wb["head"].local_deg, skel.by_name["head"].max_local_deg)

    def test_ik_solvers_accuracy_comparison(self) -> None:
        root = (0.0, 0.0)
        l1, l2 = 136.0, 143.0
        target = (42.0, 225.0)

        u_deg, k_deg, mid, err_2b = solve_two_bone_ik(root, target, l1, l2, bend_sign=-1)
        self.assertLess(err_2b, 0.5)
        self.assertGreater(k_deg, -155.0)

        _, pts_f, err_fab = solve_fabrik(root, target, [l1, l2], bend_sign=-1, iterations=12)
        self.assertLess(err_fab, 1.5)
        self.assertEqual(len(pts_f), 3)

        _, pts_c, err_ccd = solve_ccd(root, target, [l1, l2], [(0.0, 180.0), (-150.0, -2.0)], iterations=20)
        self.assertLess(err_ccd, 3.0)
        self.assertEqual(len(pts_c), 3)

    def test_pose_blending_shortest_angle(self) -> None:
        a = Pose(root_pos=(0.0, 0.0), angles_deg={"torso": 170.0})
        b = Pose(root_pos=(10.0, 20.0), angles_deg={"torso": -170.0})
        mid = blend_poses(a, b, 0.5)
        # Shortest wrap from +170 to -170 passes through 180 (not 0!)
        self.assertAlmostEqual(abs(mid.angles_deg["torso"]), 180.0, places=3)
        self.assertAlmostEqual(mid.root_pos[0], 5.0)

    def test_fixed_timestep_physics_determinism_and_collision(self) -> None:
        def _sim() -> tuple[float, float, bool]:
            p = WorldPhysics(ground_y=1500.0, seed=42)
            p.trigger_jump(-980.0)
            landed = False
            for _ in range(45):  # 1.5s @ 30fps
                st = p.step_frame(1.0 / 30.0, target_vx=260.0, collar_xy=(p.x, p.y - 420), head_xy=(p.x, p.y - 500))
                if st["just_landed"]:
                    landed = True
            return p.x, p.y, landed

        r1, r2 = _sim(), _sim()
        self.assertEqual(r1, r2)  # Bit-exact determinism!
        self.assertTrue(r1[2])    # Ground collision triggered!
        self.assertEqual(r1[1], 1500.0)

    def test_verlet_floor_constraint(self) -> None:
        vc = VerletChain(100.0, 100.0, n_nodes=8, seg_len=20.0)
        for _ in range(120):
            vc.step(100.0, 100.0, 1.0 / 120.0, wind_x=0.0, floor_y=180.0)
        self.assertTrue(np.isfinite(vc.x).all() and np.isfinite(vc.y).all())
        self.assertLessEqual(float(vc.y.max()), 180.01)

    def test_fsm_transitions_and_ik_reduces_foot_sliding(self) -> None:
        skel = build_kavi_skeleton(scale=0.86)
        fsm_ik = AnimationStateMachine(skel, ground_y=1500.0, scale=0.86)
        fsm_fk = AnimationStateMachine(skel, ground_y=1500.0, scale=0.86)

        # Invalid jump directly from airborne -> walk blocked
        self.assertTrue(fsm_ik.request_state("jump_prep"))
        self.assertTrue(fsm_ik.request_state("takeoff"))
        self.assertTrue(fsm_ik.request_state("airborne"))
        self.assertFalse(fsm_ik.request_state("walk"))
        self.assertTrue(fsm_ik.request_state("landing"))
        self.assertTrue(fsm_ik.request_state("recovery"))
        self.assertTrue(fsm_ik.request_state("idle"))
        self.assertEqual(len(ALL_STATES), 8)

        def _measure_slide(use_ik: bool) -> float:
            fsm = AnimationStateMachine(skel, ground_y=1500.0, scale=0.86)
            fsm.request_state("walk")
            prev_fl = prev_fr = None
            slides = []
            wx = 300.0
            vx = 210.0
            dt = 1.0 / 30.0
            for i in range(90):
                dx = vx * dt
                wx += dx
                res, _ = fsm.step(dt, dx=dx, world_x=wx, phys_y=1500.0, vy=0.0, use_foot_ik=use_ik, enable_blending=False)
                if i > 10:
                    if res.foot_l_grounded and prev_fl is not None:
                        slides.append(abs(res.foot_l_world[0] - prev_fl[0]))
                    if res.foot_r_grounded and prev_fr is not None:
                        slides.append(abs(res.foot_r_world[0] - prev_fr[0]))
                prev_fl = res.foot_l_world if res.foot_l_grounded else None
                prev_fr = res.foot_r_world if res.foot_r_grounded else None
            return float(np.mean(slides)) if slides else 999.0

        ik_slide = _measure_slide(True)
        fk_slide = _measure_slide(False)
        self.assertLess(ik_slide, fk_slide, f"Expected IK slide ({ik_slide:.2f}) < FK slide ({fk_slide:.2f})")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Unit tests for CreatorOS AnimeForge & LearnForge (`tests/test_animeforge.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from creatoros.animeforge.critic import evaluate_walk_sequence
from creatoros.animeforge.schema import FOUNDATIONAL_CURRICULUM_10, SkillArtifact, WalkSkillParams
from creatoros.animeforge.skill_library import load_skill, promote_skill, save_skill
from creatoros.animeforge.walk_engine import (
    KAVI_RIG_SPEC,
    TARO_RIG_SPEC,
    build_skeleton_from_bones,
    simulate_walk_sequence,
)
from creatoros.learnforge.loop import LoopBudget, WalkIterationSpec, run_bounded_walk_loop
from creatoros.learnforge.store import LearnForgeStore


class TestAnimeForgeCore(unittest.TestCase):
    def test_skeleton_parameterization_distinct_rigs(self) -> None:
        sk_k = build_skeleton_from_bones(KAVI_RIG_SPEC.bone_lengths_unscaled, KAVI_RIG_SPEC.default_scale)
        sk_t = build_skeleton_from_bones(TARO_RIG_SPEC.bone_lengths_unscaled, TARO_RIG_SPEC.default_scale)
        self.assertGreater(sk_t.by_name["upper_leg_l"].length, sk_k.by_name["upper_leg_l"].length)
        self.assertGreater(sk_t.by_name["torso"].length, sk_k.by_name["torso"].length)

    def test_fk_baseline_vs_ik_world_lock_scores_higher(self) -> None:
        fk = WalkSkillParams()
        ik_good = WalkSkillParams(
            use_ik=True, use_world_lock=True, pelvis_drop_enabled=True,
            stride_leg_ratio=0.46, duty_factor=0.60, lift_leg_ratio=0.14,
            heel_strike_deg=-12.0, toe_off_deg=18.0, sole_pivot_comp=True,
            hip_bob_ratio=0.042, torso_lean_deg=4.5, torso_bob_deg=2.8,
            pelvis_tilt_deg=3.0, head_lag_phase=0.07, arm_swing_deg=32.0,
            arm_phase_lag=0.07, elbow_flex_deg=30.0, stop_decel_s=0.45,
        )
        leg_len = (KAVI_RIG_SPEC.bone_lengths_unscaled["thigh"] + KAVI_RIG_SPEC.bone_lengths_unscaled["shin"]) * KAVI_RIG_SPEC.default_scale
        ev_fk = evaluate_walk_sequence(simulate_walk_sequence(KAVI_RIG_SPEC, fk), leg_len_px=leg_len)
        ev_ik = evaluate_walk_sequence(simulate_walk_sequence(KAVI_RIG_SPEC, ik_good), leg_len_px=leg_len)
        self.assertIn("foot_sliding", ev_fk["defects"])
        self.assertGreater(ev_ik["auto_score"], ev_fk["auto_score"] + 25.0)
        self.assertIsNone(ev_ik["human_score"])
        self.assertLess(ev_ik["metrics"]["world_stance_slide_mean_px_f"], 1.0)
        self.assertLessEqual(ev_ik["metrics"]["max_bone_len_err_px"], 0.05)

    def test_skill_library_rejects_untransferred_and_worse_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            a_untr = SkillArtifact(
                skill_id="walk", category="locomotion", version="1.0.0", status="CANDIDATE",
                params={"use_ik": True}, source_experiment_id="AF-1", baseline_experiment_id="AF-0",
                git_commit="abc", auto_score=90.0, baseline_auto_score=30.0,
                transfer_checks={"all_passed": False},
            )
            ok, reason, _ = promote_skill(a_untr, require_transfer_pass=True, base_dir=d)
            self.assertFalse(ok)
            self.assertEqual(reason, "transfer_validation_not_passed")

            a_ok = SkillArtifact(**{**a_untr.to_dict(), "transfer_checks": {"all_passed": True}})
            ok2, _, p = promote_skill(a_ok, require_transfer_pass=True, base_dir=d)
            self.assertTrue(ok2)
            self.assertIsNotNone(p)
            self.assertEqual(load_skill("walk", "locomotion", base_dir=d).version, "1.0.0")

            a_worse = SkillArtifact(**{**a_ok.to_dict(), "version": "1.1.0", "auto_score": 85.0})
            ok3, reason3, _ = promote_skill(a_worse, require_transfer_pass=True, base_dir=d)
            self.assertFalse(ok3)
            self.assertIn("not_better", reason3)
            save_skill(a_ok, base_dir=d)

    def test_learnforge_store_and_bounded_loop_rejects_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "lf.sqlite"
            with LearnForgeStore(db) as store:
                self.assertEqual(len(store.list_curriculum()), len(FOUNDATIONAL_CURRICULUM_10))
                plan = [
                    WalkIterationSpec("T-00", 0, "baseline", "base FK", "none", {}, "baseline"),
                    WalkIterationSpec("T-01", 1, "code_fix", "enable IK", "ik", {"use_ik": True, "use_world_lock": True, "pelvis_drop_enabled": True, "sole_pivot_comp": True}, "ik helps"),
                    WalkIterationSpec("T-02", 2, "ablation_negative", "extreme bounce regression", "bad_bounce", {"hip_bob_ratio": 0.16, "duty_factor": 0.36}, "critic rejects"),
                ]
                res = run_bounded_walk_loop(
                    KAVI_RIG_SPEC, WalkSkillParams(), plan, store,
                    git_commit="test", budget=LoopBudget(max_iters=5, plateau_patience=2),
                )
                self.assertEqual(res["best_exp_id"], "T-01")
                statuses = {r["exp_id"]: r["status"] for r in res["history"]}
                self.assertEqual(statuses["T-00"], "BASELINE")
                self.assertEqual(statuses["T-01"], "RETAINED")
                self.assertEqual(statuses["T-02"], "REJECTED")
                jpath = store.export_jsonl(Path(td) / "exp.jsonl")
                self.assertTrue(jpath.is_file())
                store.record_preference(skill="walking", exp_a="T-00", exp_b="T-01", winner="T-01", reviewer="test")


if __name__ == "__main__":
    unittest.main()

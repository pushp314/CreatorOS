"""Comprehensive Automated Tests for MotionForge V (`tests/test_motionforge_v.py`).

Covers Phase 17 requirements across both `.venv-core` and `.venv-mflux` (no top-level `cv2`!).
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from experiments.motionforge_v.acting_engine import ACTING_PATTERNS, CharacterPerformanceProfile, PerformanceTimeline
from experiments.motionforge_v.dialogue_perf import ConversationDirector, DialogueTurn, LISTENING_STATES
from experiments.motionforge_v.emotion_engine import EmotionalStateController
from experiments.motionforge_v.expressions import EXPRESSION_NAMES, ExpressionMixer, build_expression, compose_expressions
from experiments.motionforge_v.eye_behavior import EyeGazeController, MicroExpressionCue
from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig
from experiments.motionforge_v.lip_sync import (
    align_script_to_whisper_dp,
    build_coarticulated_viseme_track,
    ipa_word_to_visemes,
    text_to_ipa,
)


class TestMotionForgeV(unittest.TestCase):
    def setUp(self) -> None:
        self.kavi_cfg = FacialRigConfig.load("kavi")
        self.mira_cfg = FacialRigConfig.load("mira")

    def test_facial_rig_bounds_and_multi_char(self) -> None:
        c = FacialController(brow_l_y=-9.0, mouth_open=3.0, jaw_drop=-2.0, head_yaw_deg=99.0).clamped()
        self.assertEqual(c.brow_l_y, -1.0)
        self.assertEqual(c.mouth_open, 1.0)
        self.assertEqual(c.jaw_drop, 0.0)
        self.assertEqual(c.head_yaw_deg, 18.0)
        self.assertEqual(self.kavi_cfg.facing_sign, 1)
        self.assertEqual(self.mira_cfg.facing_sign, -1)

    def test_expressions_15_presets_and_smooth_interruption(self) -> None:
        self.assertEqual(len(EXPRESSION_NAMES), 15)
        for name in EXPRESSION_NAMES:
            for inten in (0.3, 0.65, 1.0):
                ex = build_expression(name, inten)
                self.assertTrue(0.0 <= ex.mouth_open <= 1.0)
                self.assertTrue(-1.0 <= ex.mouth_curve <= 1.0)
        mix = compose_expressions({"happy": 0.65, "embarrassed": 0.35})
        self.assertGreater(mix.mouth_curve, 0.1)
        self.assertGreater(mix.cheek_blush, 0.1)

        mixer = ExpressionMixer("neutral", 0.5)
        mixer.transition_to("surprised", intensity=1.0, duration_s=0.35)
        for _ in range(5):
            mixer.step(1.0 / 30.0)
        # Interrupt mid-transition -> must stay smooth (no popping!)
        mixer.transition_to("sad", intensity=0.9, duration_s=0.35)
        for _ in range(15):
            mixer.step(1.0 / 30.0)
        self.assertLess(mixer.max_frame_jump, 0.32)

    def test_ipa_lip_sync_dp_alignment_and_silence(self) -> None:
        ipa = text_to_ipa("Maybe five thick bees")
        vs = ipa_word_to_visemes(ipa)
        self.assertIn("MBP", vs)
        self.assertIn("FV", vs)
        self.assertTrue(any(v in vs for v in ("EE", "AA")))

        # DP script-forced alignment preserves exact clean script text (0 ASR typos!)
        asr = [{"word": "maybe", "start": 0.1, "end": 0.4}, {"word": "fife", "start": 0.45, "end": 0.8}, {"word": "bees", "start": 1.1, "end": 1.45}]
        al = align_script_to_whisper_dp("Maybe five thick bees", asr, 0.0, 1.6)
        self.assertEqual([w["word"] for w in al], ["Maybe", "five", "thick", "bees"])
        self.assertEqual(al[0]["start"], 0.1)
        self.assertEqual(al[3]["word"], "bees")

        # Silence track must have 0.0% mouth flapping when wav is missing/silent!
        tr = build_coarticulated_viseme_track(al, None, 60, 30, mode="hybrid_ipa")
        self.assertEqual(tr["metrics"]["silence_flap_pct"], 0.0)
        self.assertTrue(all(v == "X" for v in tr["visemes"]))

    def test_emotion_persistence_decay_and_eyes(self) -> None:
        em = EmotionalStateController("neutral", decay_rate=0.5)
        em.set_emotion("angry")
        for _ in range(30):
            em.step(1.0 / 30.0)
        self.assertLess(em.state.valence, -0.3)
        em.set_emotion("happy", mix_with="embarrassed", mix_ratio=0.4)
        for _ in range(30):
            em.step(1.0 / 30.0, allow_decay=True)
        self.assertGreater(em.state.valence, 0.1)
        self.assertGreater(em.state.tension, 0.1)

        eg = EyeGazeController(seed=42)
        eg.set_gaze_target(0.9, 0.2, mode="saccade")
        out = eg.step(1.0 / 30.0, 0.1, suppress_blink=True)
        self.assertGreater(out["pupil_x"], 0.1)
        # Head follows smoothly with lag behind fast saccade!
        self.assertLess(abs(out["head_yaw_deg"]), 5.0)
        c = eg.apply_microexpressions(FacialController(), 0.2, [MicroExpressionCue(0.1, 0.3, "brow_flash", 0.8)])
        self.assertLess(c.brow_l_y, -0.1)

    def test_dialogue_director_overlap_listener_lock_and_timeline(self) -> None:
        turns_ok = [
            DialogueTurn("t1", "kavi", 0.0, 3.0, "Hello!", "happy", 0.7, "curious", 0.25),
            DialogueTurn("t2", "mira", 3.3, 2.5, "Hi Kavi!", "amused", 0.7, "agreeing", 0.25),
        ]
        d = ConversationDirector({"kavi": "kokoro/am_puck", "mira": "kokoro/af_heart"}, turns_ok)
        self.assertEqual(d.detect_overlaps(), [])
        self.assertEqual(d.validate_voices(), [])
        # Before reaction delay -> attentive; after delay -> curious, mouth strictly locked!
        self.assertEqual(d.query_state_at("mira", 0.05)["listener_state"], "attentive")
        lst = d.query_state_at("mira", 0.8)
        self.assertEqual(lst["listener_state"], "curious")
        self.assertFalse(lst["mouth_allowed"])

        # Negative test: overlapping speech MUST be caught!
        turns_bad = [
            DialogueTurn("t1", "kavi", 0.0, 3.0, "Hello!"),
            DialogueTurn("t2", "mira", 2.0, 2.5, "Wait!"),
        ]
        d_bad = ConversationDirector({"kavi": "am_puck", "mira": "af_heart"}, turns_bad)
        self.assertEqual(len(d_bad.detect_overlaps()), 1)

        # Priority timeline enforces listener mouth lock even if viseme passed!
        tl = PerformanceTimeline(self.mira_cfg, seed=7)
        tl.set_acting_pattern("curious")
        fc, meta = tl.evaluate_frame(1.0 / 30.0, 0.5, viseme="AA", mouth_open=0.9, is_speaking=False)
        self.assertEqual(fc.mouth_open, 0.0)
        self.assertEqual(fc.viseme, "X")
        self.assertEqual(meta["pattern"], "curious")
        self.assertEqual(len(LISTENING_STATES), 10)
        self.assertGreaterEqual(len(ACTING_PATTERNS), 6)


if __name__ == "__main__":
    unittest.main()

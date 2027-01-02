"""Unit & integration tests for VoiceForge (`creatoros/voiceforge/` VF-02..VF-10)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from creatoros.core import EventBus, EventType
from creatoros.voiceforge import (
    DEFAULT_KOKORO_PHONEMES,
    DialogueDirector,
    DialogueTurnSpec,
    PRONUNCIATION_TEST_FIXTURES,
    PROSODY_PRESETS,
    PronunciationEngine,
    TARGET_EMOTIONS,
    VISEMES_9,
    build_default_voice_profiles,
    build_viseme_track_cached,
    cached_text_to_ipa,
    detect_language,
    emotion_capability_matrix,
    multilingual_readiness_matrix,
    normalize_text,
    resolve_emotion_control,
    split_into_prosody_chunks,
    trim_edge_silence,
    write_srt,
)


class TestVoiceForge(unittest.TestCase):
    def test_voice_profiles_keep_kavi_and_mira_distinct(self) -> None:
        profs = build_default_voice_profiles()
        self.assertEqual(profs["kavi_kokoro_v1"].voice_id, "am_puck")
        self.assertEqual(profs["mira_kokoro_v1"].voice_id, "af_heart")
        self.assertNotEqual(profs["kavi_kokoro_v1"].voice_id, profs["mira_kokoro_v1"].voice_id)
        self.assertEqual(profs["kavi_kokoro_v1"].license, "Apache-2.0")
        self.assertEqual(profs["kavi_kokoro_v1"].emotion_control_mode, "phrasing_only")
        self.assertEqual(profs["kavi_qwen_aiden_v1"].emotion_control_mode, "instruct_text")

    def test_pronunciation_fixtures_and_kokoro_vs_qwen_adapters(self) -> None:
        pe = PronunciationEngine()
        for fx in PRONUNCIATION_TEST_FIXTURES:
            kok, disp = pe.prepare(fx["input"], provider="kokoro")
            pln, _ = pe.prepare(fx["input"], provider="qwen3_tts")
            self.assertEqual(disp, fx["input"])  # captions stay clean!
            for needle in fx.get("must_contain_kokoro", []):
                self.assertIn(needle, kok, f"fixture {fx['id']} kokoro missing {needle}: {kok}")
            for needle in fx.get("must_contain_plain", []):
                self.assertIn(needle, pln, f"fixture {fx['id']} plain missing {needle}: {pln}")
        self.assertEqual(DEFAULT_KOKORO_PHONEMES["Mira"], "mˈiɹə")
        self.assertIn("January two, 2027", normalize_text("Date: 2027-01-02"))

    def test_prosody_chunks_natural_boundaries(self) -> None:
        txt = "Hello! How are you?\n\nLet's test this carefully."
        chunks = split_into_prosody_chunks(txt, PROSODY_PRESETS["conversational"])
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[1]["boundary"], "paragraph")
        self.assertGreater(chunks[1]["pause_after"], chunks[0]["pause_after"])
        self.assertEqual(chunks[-1]["pause_after"], 0.0)

    def test_emotions_honest_provider_separation(self) -> None:
        self.assertEqual(len(TARGET_EMOTIONS), 10)
        q_res = resolve_emotion_control("qwen3_tts", "curious")
        k_res = resolve_emotion_control("kokoro", "curious")
        self.assertTrue(q_res["native_supported"])
        self.assertFalse(k_res["native_supported"])
        self.assertIsNone(k_res["instruct"])
        self.assertEqual(len(emotion_capability_matrix()), 10)

    def test_dialogue_director_turns_overlap_recovery_and_events(self) -> None:
        bus = EventBus()
        dd = DialogueDirector({"kavi": "kavi_kokoro_v1", "mira": "mira_kokoro_v1"}, event_bus=bus)
        specs = [
            DialogueTurnSpec("t1", "kavi", "Intro", emotion="curious", listener_state="curious", pause_after_s=0.3),
            DialogueTurnSpec("t2", "mira", "Question?", emotion="confused", listener_state="agreeing", pause_after_s=0.2),
            DialogueTurnSpec("t3", "kavi", "Missing", emotion="confident"),
        ]
        sched = dd.schedule_turns(specs, {"t1": 2.0, "t2": 1.5}, on_missing="skip_recover")
        self.assertEqual(len(dd.detect_overlaps()), 0)
        self.assertEqual(sched[2].status, "recovered_skip")
        # Delayed listener reaction + strict mouth lock
        self.assertEqual(dd.query_state_at("mira", 0.40)["listener_state"], "attentive")
        self.assertEqual(dd.query_state_at("mira", 1.00)["listener_state"], "curious")
        self.assertFalse(dd.query_state_at("mira", 1.00)["mouth_allowed"])
        self.assertTrue(dd.query_state_at("kavi", 1.00)["mouth_allowed"])
        self.assertGreaterEqual(len(bus.history(EventType.SPEAKER_CHANGED)), 2)

        # Negative overlap test (unintended clash must be caught)
        bad_specs = [
            DialogueTurnSpec("a", "kavi", "One", pause_after_s=0.0),
            DialogueTurnSpec("b", "mira", "Two", interrupt_prev_s=0.5, allow_overlap=False),
        ]
        dd_bad = DialogueDirector({"kavi": "kavi_kokoro_v1", "mira": "mira_kokoro_v1"})
        st = dd_bad.schedule_turns(bad_specs, {"a": 2.0, "b": 2.0})
        st[1].allow_overlap = False  # simulate accidental clash
        self.assertEqual(len(dd_bad.detect_overlaps()), 1)

    def test_trim_alignment_cache_visemes_and_srt(self) -> None:
        sr = 24000
        sig = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, sr // 2)), np.zeros(sr // 2)]).astype(np.float32)
        trimmed = trim_edge_silence(sig, sr)
        self.assertLess(len(trimmed), len(sig))
        ipa1 = cached_text_to_ipa("maybe", "en-us")
        ipa2 = cached_text_to_ipa("maybe", "en-us")
        self.assertEqual(ipa1, ipa2)
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "test.wav"
            sf.write(str(wp), sig, sr)
            words = [{"word": "maybe", "start": 0.52, "end": 0.96}]
            vt = build_viseme_track_cached(words, wp, 45, 30)
            self.assertEqual(vt["metrics"]["silence_flap_pct"], 0.0)
            self.assertTrue(all(v in VISEMES_9 for v in vt["visemes"]))
            srt = write_srt([{"start_s": 0.5, "end_s": 1.0, "text": "maybe", "words": words, "speaker_label": "Kavi"}], Path(td) / "t.srt")
            self.assertIn("Kavi: maybe", srt.read_text(encoding="utf-8"))

    def test_multilingual_detection_and_readiness(self) -> None:
        self.assertEqual(detect_language("Hello Render Sandbox"), "en")
        self.assertEqual(detect_language("नमस्ते दोस्त"), "hi")
        self.assertEqual(detect_language("Wie geht es dir und das Wetter ist schön"), "de")
        mat = multilingual_readiness_matrix()
        langs = {r["language"]: r["status"] for r in mat}
        self.assertEqual(langs["English (en-US / en-GB)"], "PRODUCTION_READY")
        self.assertEqual(langs["German (de)"], "READY_FOR_EVAL")
        self.assertEqual(langs["Hindi (hi)"], "EXTENSION_POINT_ONLY")


if __name__ == "__main__":
    unittest.main()

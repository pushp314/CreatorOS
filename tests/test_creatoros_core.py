"""Unit & integration tests for CreatorOS Core (`creatoros/core/`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from creatoros.core import (
    AssetRegistry,
    CancellationToken,
    CharacterRegistry,
    CharacterSpec,
    EventBus,
    EventType,
    ExecutionProfile,
    MotionForgeInterface,
    ResourceManager,
    STANDARD_TRACKS,
    TimelineClip,
    TimelineEngine,
    VoiceForgeInterface,
    build_default_character_registry,
)
from creatoros.voiceforge import VoiceForgeEngine


class TestCreatorOSCore(unittest.TestCase):
    def test_character_registry_extensible_and_persistent(self) -> None:
        reg = build_default_character_registry()
        self.assertTrue(reg.has("kavi"))
        self.assertTrue(reg.has("mira"))
        # Must NOT be hardcoded to only Kavi & Mira!
        reg.register(CharacterSpec(character_id="sol", name="Sol", identity="Test archivist", voice_profile_id="narrator_kokoro_george_v1"))
        self.assertEqual(len(reg.list_all()), 3)
        with self.assertRaises(ValueError):
            reg.register(CharacterSpec(character_id="kavi", name="Dup", identity="Dup"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chars.json"
            reg.save_json(p)
            loaded = CharacterRegistry.load_json(p)
            self.assertEqual(loaded.get("sol").name, "Sol")
            self.assertEqual(loaded.get("mira").voice_profile_id, "mira_kokoro_v1")

    def test_asset_registry_sha256_dedupe(self) -> None:
        reg = AssetRegistry()
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.txt"
            b = Path(td) / "b.txt"
            a.write_text("identical-payload", encoding="utf-8")
            b.write_text("identical-payload", encoding="utf-8")
            r1, reused1 = reg.register_file(a, kind="audio", license="Apache-2.0")
            r2, reused2 = reg.register_file(b, kind="audio", license="Apache-2.0")
            self.assertFalse(reused1)
            self.assertTrue(reused2)
            self.assertEqual(r1.sha256, r2.sha256)
            self.assertEqual(len(reg.list_all()), 1)

    def test_event_bus_deterministic_order_and_all_standard_events(self) -> None:
        bus = EventBus()
        seen = []
        bus.subscribe(None, lambda e: seen.append(e.event_type))
        bus.subscribe(EventType.SPEAKER_CHANGED, lambda e: seen.append(("spk", e.character_id)))
        for et in EventType:
            bus.emit(et, t_s=1.0, source="test", character_id="kavi")
        self.assertEqual(len(bus.history()), len(EventType))
        self.assertEqual([e.seq for e in bus.history()], list(range(1, len(EventType) + 1)))
        self.assertIn(("spk", "kavi"), seen)

    def test_timeline_engine_tracks_overlap_and_roundtrip(self) -> None:
        tl = TimelineEngine(scene_id="lab_test", fps=30)
        for name in STANDARD_TRACKS:
            self.assertIn(name, tl.tracks)
        tl.add_clip(TimelineClip("t1", "dialogue", 0.5, 3.0, "kavi", "Hello"))
        tl.add_clip(TimelineClip("t2", "dialogue", 2.0, 4.0, "mira", "Clash!"))
        overlaps = tl.find_dialogue_overlaps()
        self.assertEqual(len(overlaps), 1)
        self.assertAlmostEqual(overlaps[0][2], 1.0, places=2)
        self.assertEqual(len(tl.at(2.5)["dialogue"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tl.json"
            tl.save_json(p)
            tl2 = TimelineEngine.load_json(p)
            self.assertEqual(tl2.scene_id, "lab_test")
            self.assertAlmostEqual(tl2.duration_s(), 4.0, places=2)

    def test_resource_manager_evicts_and_cancels(self) -> None:
        unloaded = []
        rm = ResourceManager("eco_4gb")
        rm.acquire_model("m1", lambda: {"id": 1}, unloader=lambda o: unloaded.append(o["id"]), estimated_gb=1.0)
        rm.acquire_model("m2", lambda: {"id": 2}, unloader=lambda o: unloaded.append(o["id"]), estimated_gb=1.0)
        self.assertEqual(unloaded, [1])
        self.assertEqual(rm.loaded_models(), ["m2"])
        with self.assertRaises(MemoryError):
            rm.acquire_model("huge", lambda: {}, estimated_gb=9.0)
        tok = CancellationToken()
        tok.cancel()
        with self.assertRaises(InterruptedError):
            rm.acquire_model("m3", lambda: {}, token=tok)
        rm.unload_all()
        self.assertEqual(rm.loaded_models(), [])
        self.assertEqual(unloaded, [1, 2])

    def test_voiceforge_implements_core_protocol(self) -> None:
        vf = VoiceForgeEngine()
        self.assertIsInstance(vf, VoiceForgeInterface)
        self.assertTrue(hasattr(MotionForgeInterface, "render_scene_frames"))


if __name__ == "__main__":
    unittest.main()

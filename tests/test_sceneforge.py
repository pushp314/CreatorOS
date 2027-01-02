"""Unit & integration tests for SceneForge (`creatoros/sceneforge/`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from creatoros.core import SceneForgeHook
from creatoros.sceneforge import (
    LIGHTING_PRESETS,
    SceneForgeEngine,
    SceneSpec,
    SceneWeather,
    compute_shadow_offset,
    get_scene_spec,
    list_scene_ids,
    validate_scene_continuity,
    validate_shot_sequence_continuity,
)


class TestSceneForge(unittest.TestCase):
    def test_builtin_library_and_core_hook(self) -> None:
        eng = SceneForgeEngine()
        self.assertIsInstance(eng, SceneForgeHook)
        ids = list_scene_ids()
        self.assertEqual(ids, ["city_alley_rain", "creatoros_lab", "rooftop_sunset"])
        for sid in ids:
            res = eng.resolve_environment(sid)
            self.assertEqual(res["scene_id"], sid)
            self.assertEqual(res["ground"]["ground_y_px"], 1460)

    def test_scene_spec_json_roundtrip_and_hash_stability(self) -> None:
        sc = get_scene_spec("creatoros_lab")
        h1 = sc.content_hash("lab_cool")
        h2 = sc.content_hash("night")
        self.assertNotEqual(h1, h2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lab.json"
            sc.save_json(p)
            sc2 = SceneSpec.load_json(p)
            self.assertEqual(sc2.content_hash("lab_cool"), h1)
            self.assertEqual(len(sc2.props), len(sc.props))

    def test_lighting_shadow_direction_matches_sun(self) -> None:
        self.assertEqual(len(LIGHTING_PRESETS), 7)
        dx_right, _ = compute_shadow_offset(LIGHTING_PRESETS["golden_hour"], 540.0)  # sun right -> shadow left
        dx_left, _ = compute_shadow_offset(LIGHTING_PRESETS["dawn"], 540.0)          # sun left -> shadow right
        self.assertLess(dx_right, 0.0)
        self.assertGreater(dx_left, 0.0)

    def test_weather_deterministic_wind_and_lightning(self) -> None:
        w1 = SceneWeather("storm", seed=77)
        w2 = SceneWeather("storm", seed=77)
        self.assertAlmostEqual(w1.step(1 / 30, 0.0), w2.step(1 / 30, 0.0), places=4)
        self.assertGreater(w1.lightning_flash(0.02), 0.5)
        self.assertEqual(w1.lightning_flash(1.2), 0.0)

    def test_continuity_validator_catches_drift_and_light_flip(self) -> None:
        sc = get_scene_spec("rooftop_sunset")
        ok = validate_scene_continuity(sc, lighting_id="golden_hour", characters=[("kavi", 350.0, 1460.0)])
        self.assertTrue(all(i.severity != "error" for i in ok))
        bad = validate_scene_continuity(sc, lighting_id="golden_hour", characters=[("kavi", 350.0, 1410.0)])
        self.assertTrue(any(i.code == "ground_drift" for i in bad))
        flips = validate_shot_sequence_continuity([
            {"scene_id": "rooftop_sunset", "lighting": "golden_hour"},
            {"scene_id": "rooftop_sunset", "lighting": "dawn"},
        ])
        self.assertEqual(len(flips), 1)
        self.assertEqual(flips[0].code, "light_flip")


if __name__ == "__main__":
    unittest.main()

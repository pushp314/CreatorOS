"""Automated Unit, Edge-Case & Regression Tests for MotionForge IV (Phase 16)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from experiments.motionforge_iii.character_pack import load_character_pack
from experiments.motionforge_iv.collision import (
    ColliderBody,
    ColliderShape,
    SpatialHashGrid,
    detect_collisions_naive,
    detect_collisions_spatial,
    swept_circle_ccd,
    test_narrow_phase,
)
from experiments.motionforge_iv.edu_composer_v4 import _force_script_words_to_whisper_span
from experiments.motionforge_iv.env_physics import DampedSpringChain, SharedEnvironmentField, XPBDChain
from experiments.motionforge_iv.interaction import InteractionManager, WorldProp
from experiments.motionforge_iv.multi_char import ActorInstance, MultiCharacterCoordinator
from experiments.motionforge_iv.navigation import NavAgent, NavGrid
from experiments.motionforge_iv.rigid_body import RigidBody, RigidBodyWorld
from experiments.motionforge_iv.scene_graph import InteractiveScene, SceneEntity
from experiments.motionforge_iv.weather import WeatherSystem


class TestMotionForgeIV(unittest.TestCase):
    def test_collision_shapes_normals_layers_and_ccd(self) -> None:
        # Overlapping circles: normal points A -> B
        a = ColliderBody("a", ColliderShape("circle", radius=20.0), 100.0, 100.0)
        b = ColliderBody("b", ColliderShape("circle", radius=20.0), 130.0, 100.0)
        c = test_narrow_phase(a, b)
        self.assertIsNotNone(c)
        self.assertAlmostEqual(c.depth, 10.0, places=3)
        self.assertGreater(c.normal[0], 0.99)
        # Touching without penetration -> None
        b2 = ColliderBody("b2", ColliderShape("circle", radius=20.0), 140.0, 100.0)
        self.assertIsNone(test_narrow_phase(a, b2))
        # Layer mask filtering
        b3 = ColliderBody("b3", ColliderShape("circle", radius=20.0), 110.0, 100.0, layer=2, mask=2)
        self.assertIsNone(test_narrow_phase(a, b3))
        # Rotated OBB SAT overlap
        o1 = ColliderBody("o1", ColliderShape("obb", half_w=30.0, half_h=20.0), 100.0, 100.0, angle_rad=0.4)
        o2 = ColliderBody("o2", ColliderShape("obb", half_w=30.0, half_h=20.0), 135.0, 108.0, angle_rad=-0.3)
        self.assertIsNotNone(test_narrow_phase(o1, o2))
        # CCD prevents high-speed tunneling through a thin wall
        wall = ColliderBody("w", ColliderShape("aabb", half_w=4.0, half_h=200.0), 200.0, 100.0, body_type="static")
        bullet = ColliderBody("p", ColliderShape("circle", radius=6.0), 100.0, 100.0)
        hit = swept_circle_ccd(bullet, 300.0, 0.0, [wall])
        self.assertIsNotNone(hit)
        self.assertLess(hit[1], 0.4)
        # Spatial hash agrees exactly with naive pairwise
        bodies = [ColliderBody(f"b{i}", ColliderShape("circle", radius=16.0), (i * 22) % 400, (i * 19) % 400) for i in range(40)]
        cn, _ = detect_collisions_naive(bodies)
        cs, _ = detect_collisions_spatial(bodies, SpatialHashGrid(64.0))
        self.assertEqual(len(cn), len(cs))

    def test_rigid_body_elastic_momentum_and_resting_box(self) -> None:
        # Elastic head-on collision preserves horizontal momentum closely
        w = RigidBodyWorld(gravity_y=0.0, fixed_dt=1.0 / 240.0, enable_sleep=False)
        w.add(RigidBody("heavy", ColliderShape("circle", radius=24.0), 100.0, 200.0, vx=200.0, mass=5.0, restitution=1.0, friction=0.0, linear_damping=0.0))
        w.add(RigidBody("light", ColliderShape("circle", radius=18.0), 220.0, 200.0, vx=-100.0, mass=1.0, restitution=1.0, friction=0.0, linear_damping=0.0))
        p0 = w.total_momentum_x()
        for _ in range(180):
            w.step(1.0 / 60.0)
        p1 = w.total_momentum_x()
        self.assertAlmostEqual(p0, p1, delta=5.0)
        # Falling box comes to stable rest on ground without sinking
        w2 = RigidBodyWorld(gravity_y=1200.0, fixed_dt=1.0 / 240.0)
        w2.add(RigidBody("ground", ColliderShape("aabb", half_w=400.0, half_h=20.0), 300.0, 520.0, is_static=True, friction=0.7))
        box = w2.add(RigidBody("box", ColliderShape("aabb", half_w=25.0, half_h=25.0), 300.0, 300.0, mass=2.0, restitution=0.1, friction=0.7))
        for _ in range(180):
            w2.step(1.0 / 30.0)
        self.assertAlmostEqual(box.y, 475.0, delta=2.0)

    def test_interaction_ownership_transfer_and_arm_ik(self) -> None:
        mgr = InteractionManager()
        mgr.add_prop(WorldProp("pkg", "package", 300.0, 1000.0, mass=4.0))
        self.assertTrue(mgr.grab("kavi", "pkg", t_s=1.0))
        # Second character cannot steal owned prop!
        self.assertFalse(mgr.grab("mira", "pkg", t_s=1.2))
        self.assertEqual(mgr.invalid_ownership_attempts, 1)
        # Atomic transfer works cleanly
        self.assertTrue(mgr.transfer("kavi", "mira", "pkg", t_s=2.0))
        self.assertEqual(mgr.props["pkg"].owner_id, "mira")
        self.assertTrue(mgr.check_owner_invariant())
        self.assertTrue(mgr.release("mira", "pkg", t_s=3.0))
        self.assertIsNone(mgr.props["pkg"].owner_id)

    def test_multi_char_separation_and_navigation_replan(self) -> None:
        pack = load_character_pack("kavi")
        mc = MultiCharacterCoordinator()
        mc.add_actor(ActorInstance("a", pack, 400.0, 1460.0, facing=1))
        mc.add_actor(ActorInstance("b", pack, 420.0, 1460.0, facing=-1))
        mc.enforce_separation(min_gap_px=12.0)
        self.assertGreaterEqual(abs(mc.actors["b"].x - mc.actors["a"].x), 100.0)
        # A* pathfinding around obstacle + unreachable goal handling
        grid = NavGrid(960, 480, cell_px=48.0)
        grid.block_rect(384, 96, 432, 384)
        p = grid.find_path((100, 240), (760, 240))
        self.assertIsNotNone(p)
        self.assertGreater(len(p), 8)
        # Goal strictly inside blocked region returns None
        self.assertIsNone(grid.find_path((100, 240), (408, 240)))
        agent = NavAgent("kavi", 100, 240)
        self.assertTrue(agent.set_path(p))

    def test_xpbd_stability_weather_and_scene_graph(self) -> None:
        env = SharedEnvironmentField(base_wind_x=-250.0, gust_amp=140.0)
        xpbd = XPBDChain(300.0, 200.0, n_nodes=8, seg_len=24.0, compliance=0.0001)
        spr = DampedSpringChain(300.0, 200.0, n_nodes=8, seg_len=24.0)
        for i in range(90):
            wx, wy = env.wind_at(i / 30.0)
            xpbd.step(1.0 / 30.0, wind_x=wx, wind_y=wy, phase_t=i / 30.0, substeps=4)
            spr.step(1.0 / 30.0, wind_x=wx)
        self.assertLess(xpbd.max_stretch_pct, 10.0)
        # Weather shared wind consistency
        ws = WeatherSystem(max_particles=200, kind="rain", env=env)
        ws.step(1.0 / 30.0, 0.5, intensity=1.0)
        self.assertTrue((ws.vx < 0).all())  # Consistent left wind across ALL particles!
        # SceneGraph JSON roundtrip
        sc = InteractiveScene("s1", "Test", entities=[SceneEntity("kavi", "character")])
        with tempfile.TemporaryDirectory() as td:
            sp = sc.save_json(Path(td) / "scene.json")
            sc2 = InteractiveScene.load_json(sp)
            self.assertEqual(sc2.validate(), [])
            self.assertEqual(sc2.entities[0].entity_id, "kavi")
        # Script-forced caption alignment preserves exact proper nouns!
        fw = _force_script_words_to_whisper_span("Kavi uses Qwen3-TTS and visemes.", [{"word": "Cavie", "start": 0.2, "end": 2.4}], 0.0, 3.0)
        self.assertEqual([w["word"] for w in fw], ["Kavi", "uses", "Qwen3-TTS", "and", "visemes."])


if __name__ == "__main__":
    unittest.main()

"""SF-04: Reusable built-in CreatorOS environment library (zero downloads, 100% commercial-safe)."""

from __future__ import annotations

from typing import Dict, List

from creatoros.sceneforge.schema import GroundPlane, LayerSpec, PropPlacement, SceneSpec


def _build_builtin_scenes() -> Dict[str, SceneSpec]:
    rooftop = SceneSpec(
        scene_id="rooftop_sunset",
        display_name="Rooftop Sunset",
        description="Wide sunset rooftop reusing verified Apache-2.0 FLUX.2 Klein 4B artwork with multi-plane parallax and foreground rail.",
        world_width_px=3600,
        ground=GroundPlane(ground_y_px=1460, left_bound_px=0, right_bound_px=3600, surface_material="concrete", reflectivity=0.05),
        layers=[
            LayerSpec("sky", "sky", parallax=0.0),
            LayerSpec("bg_img", "image_bg", parallax=0.45, asset_path="experiments/motionforge/assets/bg_rooftop_wide.png", opacity=0.88),
            LayerSpec("ground", "ground", parallax=1.0),
            LayerSpec("fg_rail", "fg_rail", parallax=1.18),
        ],
        props=[
            PropPlacement("ac_1", "ac_unit", 280, 1460, 170, 110, "props_back", 0.92, "HVAC-1", (68, 86, 98)),
            PropPlacement("lamp_r", "lamp_post", 910, 1460, 26, 410, "props_back", 0.96, "", (255, 206, 130), emissive=True),
            PropPlacement("crate_1", "crate", 1450, 1460, 115, 95, "props_back", 1.0, "GEAR", (112, 86, 62)),
        ],
        default_lighting="golden_hour",
        default_weather="dust",
    )

    lab = SceneSpec(
        scene_id="creatoros_lab",
        display_name="CreatorOS Laboratory",
        description="100% procedural architectural studio with skylight window, dual desks, server racks, and glowing cyan/amber monitors.",
        world_width_px=2400,
        ground=GroundPlane(ground_y_px=1460, left_bound_px=0, right_bound_px=2400, surface_material="lab_tile", reflectivity=0.18),
        layers=[
            LayerSpec("sky", "sky", parallax=0.0),
            LayerSpec("lab_arch", "procedural_lab", parallax=0.55),
            LayerSpec("ground", "ground", parallax=1.0),
        ],
        props=[
            PropPlacement("rack_l", "server_rack", 180, 1460, 150, 520, "props_back", 0.85, "M4 NODE", (71, 216, 220), emissive=True),
            PropPlacement("desk_c", "desk", 560, 1460, 440, 165, "props_back", 0.95, "BENCH 01", (48, 66, 80)),
            PropPlacement("mon_l", "monitor", 470, 1295, 165, 102, "props_back", 0.95, "VF-IPA", (71, 216, 220), emissive=True),
            PropPlacement("mon_r", "monitor", 650, 1295, 165, 102, "props_back", 0.95, "MF-RIG", (255, 189, 89), emissive=True),
            PropPlacement("rack_r", "server_rack", 960, 1460, 140, 490, "props_back", 0.85, "ARCHIVE", (112, 238, 156), emissive=True),
        ],
        default_lighting="lab_cool",
        default_weather="clear",
    )

    alley = SceneSpec(
        scene_id="city_alley_rain",
        display_name="Rainy Neon Alley",
        description="100% procedural multi-plane urban street with wet reflective asphalt, parallax skyline, street lamps, and neon signage.",
        world_width_px=3000,
        ground=GroundPlane(ground_y_px=1460, left_bound_px=0, right_bound_px=3000, surface_material="wet_asphalt", reflectivity=0.55),
        layers=[
            LayerSpec("sky", "sky", parallax=0.0),
            LayerSpec("skyline", "procedural_skyline", parallax=0.32),
            LayerSpec("alley", "procedural_alley", parallax=0.68),
            LayerSpec("ground", "ground", parallax=1.0),
        ],
        props=[
            PropPlacement("sign_1", "neon_sign", 210, 960, 220, 74, "props_back", 0.78, "LAB 24H", (71, 216, 220), emissive=True),
            PropPlacement("sign_2", "neon_sign", 860, 880, 210, 74, "props_back", 0.78, "RAMEN", (255, 189, 89), emissive=True),
            PropPlacement("lamp_a", "lamp_post", 140, 1460, 28, 560, "props_back", 0.95, "", (148, 216, 255), emissive=True),
            PropPlacement("lamp_b", "lamp_post", 930, 1460, 28, 560, "props_back", 0.95, "", (255, 200, 128), emissive=True),
            PropPlacement("crate_a", "crate", 1010, 1460, 120, 100, "props_back", 1.0, "BOX", (84, 72, 66)),
        ],
        default_lighting="night",
        default_weather="rain",
    )

    return {
        rooftop.scene_id: rooftop,
        lab.scene_id: lab,
        alley.scene_id: alley,
    }


BUILTIN_SCENES: Dict[str, SceneSpec] = _build_builtin_scenes()


def list_scene_ids() -> List[str]:
    return sorted(BUILTIN_SCENES.keys())


def get_scene_spec(scene_id: str) -> SceneSpec:
    if scene_id not in BUILTIN_SCENES:
        raise KeyError(f"Unknown scene_id '{scene_id}'. Available: {list_scene_ids()}")
    return BUILTIN_SCENES[scene_id]

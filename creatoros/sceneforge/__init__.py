"""SceneForge — Reusable Environments, Lighting, Weather & Spatial Continuity (`creatoros/sceneforge/`)."""

from creatoros.sceneforge.composer import SceneForgeEngine
from creatoros.sceneforge.continuity import ContinuityIssue, validate_scene_continuity, validate_shot_sequence_continuity
from creatoros.sceneforge.library import BUILTIN_SCENES, get_scene_spec, list_scene_ids
from creatoros.sceneforge.lighting import LIGHTING_PRESETS, LightRig, apply_lighting_grade, compute_shadow_offset, draw_contact_shadow
from creatoros.sceneforge.schema import GroundPlane, LayerSpec, PropPlacement, SceneSpec
from creatoros.sceneforge.weather import AtmospherePreset, SceneWeather, WindField

__all__ = [
    "AtmospherePreset",
    "BUILTIN_SCENES",
    "ContinuityIssue",
    "GroundPlane",
    "LIGHTING_PRESETS",
    "LayerSpec",
    "LightRig",
    "PropPlacement",
    "SceneForgeEngine",
    "SceneSpec",
    "SceneWeather",
    "WindField",
    "apply_lighting_grade",
    "compute_shadow_offset",
    "draw_contact_shadow",
    "get_scene_spec",
    "list_scene_ids",
    "validate_scene_continuity",
    "validate_shot_sequence_continuity",
]

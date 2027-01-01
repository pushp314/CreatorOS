"""Character-agnostic Multi-View Character Pack Loader (`character_pack.py`, EXP-26).

No animation module in MotionForge III hardcodes Kavi! Every character defines a declarative
`character.json` containing palette, bone lengths, joint limits, multi-view sprite paths,
editable joint anchors, facial anchor coordinates, and voice profile metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from creatoros.config import ROOT_DIR

SUPPORTED_VIEWS = ("front", "three_quarter", "side", "rear")
MF3_DIR = Path(__file__).resolve().parent
CHARACTERS_DIR = MF3_DIR / "characters"


@dataclass
class FaceAnchors:
    """Normalized (0..1) anchor coordinates inside a character head sprite."""
    eye_l: Tuple[float, float] = (0.38, 0.56)
    eye_r: Tuple[float, float] = (0.64, 0.56)
    brow_l: Tuple[float, float] = (0.38, 0.45)
    brow_r: Tuple[float, float] = (0.64, 0.45)
    mouth: Tuple[float, float] = (0.52, 0.78)
    eye_radius_norm: float = 0.085
    mouth_width_norm: float = 0.24
    skin_rgb: Tuple[int, int, int] = (254, 231, 210)
    hair_rgb: Tuple[int, int, int] = (28, 30, 38)
    visible: bool = True


@dataclass
class CharacterPack:
    character_id: str
    display_name: str
    license: str
    source_model: str
    default_scale: float
    ground_y_px: float
    bone_lengths_unscaled: Dict[str, float]
    joint_limits_deg: Dict[str, Tuple[float, float]]
    palette_rgb: Dict[str, Tuple[int, int, int]]
    parts_dir: Path
    multiview_paths: Dict[str, Path]
    face_anchors: Dict[str, FaceAnchors]
    voice_profile: dict
    gait_profiles: Dict[str, dict]
    raw_config: dict = field(repr=False, default_factory=dict)

    def load_parts(self) -> Tuple[Dict[str, np.ndarray], dict]:
        meta = json.loads((self.parts_dir / "parts_meta.json").read_text(encoding="utf-8"))
        imgs = {
            name: np.asarray(Image.open(self.parts_dir / f"{name}.png").convert("RGBA"), dtype=np.uint8)
            for name in meta["parts"]
        }
        return imgs, meta

    def load_view_rgba(self, view: str) -> np.ndarray | None:
        if view not in self.multiview_paths:
            return None
        p = self.multiview_paths[view]
        if not p.is_file():
            return None
        return np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8)

    def available_views(self) -> List[str]:
        return [v for v in SUPPORTED_VIEWS if v in self.multiview_paths and self.multiview_paths[v].is_file()]

    def select_view_for_motion(self, vx: float, *, facing_camera: bool = False, turning_away: bool = False) -> str:
        if turning_away and "rear" in self.available_views():
            return "rear"
        if facing_camera and "front" in self.available_views():
            return "front"
        if abs(vx) > 260.0 and "side" in self.available_views():
            return "side"
        if abs(vx) < 40.0 and "front" in self.available_views() and facing_camera:
            return "front"
        return "three_quarter"


def load_character_pack(path_or_id: str | Path = "kavi") -> CharacterPack:
    p = Path(path_or_id)
    if not p.is_file():
        p = CHARACTERS_DIR / str(path_or_id) / "character.json"
    if not p.is_file():
        raise FileNotFoundError(f"Character pack not found: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    parts_dir = ROOT_DIR / cfg["parts_dir"]
    mv_paths = {k: ROOT_DIR / v for k, v in cfg.get("multiview_sprites", {}).items()}
    face_map: Dict[str, FaceAnchors] = {}
    for view, fcfg in cfg.get("face_anchors", {}).items():
        face_map[view] = FaceAnchors(
            eye_l=tuple(fcfg["eye_l"]),
            eye_r=tuple(fcfg["eye_r"]),
            brow_l=tuple(fcfg["brow_l"]),
            brow_r=tuple(fcfg["brow_r"]),
            mouth=tuple(fcfg["mouth"]),
            eye_radius_norm=float(fcfg.get("eye_radius_norm", 0.085)),
            mouth_width_norm=float(fcfg.get("mouth_width_norm", 0.24)),
            skin_rgb=tuple(fcfg.get("skin_rgb", cfg["palette_rgb"]["skin"])),
            hair_rgb=tuple(fcfg.get("hair_rgb", [28, 30, 38])),
            visible=bool(fcfg.get("visible", view != "rear")),
        )
    return CharacterPack(
        character_id=str(cfg["character_id"]),
        display_name=str(cfg["display_name"]),
        license=str(cfg["license"]),
        source_model=str(cfg["source_model"]),
        default_scale=float(cfg["default_scale"]),
        ground_y_px=float(cfg["ground_y_px"]),
        bone_lengths_unscaled={k: float(v) for k, v in cfg["bone_lengths_unscaled"].items()},
        joint_limits_deg={k: (float(v[0]), float(v[1])) for k, v in cfg["joint_limits_deg"].items()},
        palette_rgb={k: (int(v[0]), int(v[1]), int(v[2])) for k, v in cfg["palette_rgb"].items()},
        parts_dir=parts_dir,
        multiview_paths=mv_paths,
        face_anchors=face_map,
        voice_profile=dict(cfg.get("voice_profile", {})),
        gait_profiles=dict(cfg.get("gait_profiles", {})),
        raw_config=cfg,
    )

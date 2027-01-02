"""SF-01: Declarative, versioned SceneForge data schemas (stdlib-only, JSON-serializable)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class GroundPlane:
    ground_y_px: int = 1460
    left_bound_px: int = 0
    right_bound_px: int = 3600
    surface_material: str = "concrete"  # "concrete" | "lab_tile" | "wet_asphalt"
    reflectivity: float = 0.0  # 0.0 (matte) .. 1.0 (wet mirror street)


@dataclass(frozen=True)
class PropPlacement:
    prop_id: str
    kind: str  # "desk" | "monitor" | "server_rack" | "lamp_post" | "crate" | "rail" | "neon_sign" | "ac_unit"
    x_px: float
    y_px: float  # anchored at ground/bottom center
    width_px: float
    height_px: float
    layer: str = "props_back"  # "props_back" | "props_front"
    parallax: float = 1.0
    label: str = ""
    color_rgb: RGB = (71, 216, 220)
    emissive: bool = False


@dataclass(frozen=True)
class LayerSpec:
    layer_id: str
    kind: str  # "sky" | "image_bg" | "procedural_skyline" | "procedural_lab" | "procedural_alley" | "ground" | "fg_rail"
    parallax: float = 1.0
    asset_path: Optional[str] = None
    opacity: float = 1.0
    tint_rgb: Optional[RGB] = None


@dataclass
class SceneSpec:
    scene_id: str
    display_name: str
    description: str
    world_width_px: int = 3600
    canvas_width_px: int = 1080
    canvas_height_px: int = 1920
    ground: GroundPlane = field(default_factory=GroundPlane)
    layers: List[LayerSpec] = field(default_factory=list)
    props: List[PropPlacement] = field(default_factory=list)
    default_lighting: str = "golden_hour"
    default_weather: str = "clear"
    license: str = "COMMERCIAL_SAFE (original CreatorOS procedural + Apache-2.0 FLUX.2 Klein 4B)"
    schema_version: str = "1.0"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def content_hash(self, lighting_id: Optional[str] = None) -> str:
        """Deterministic SHA-256 key so identical static layers are cached and reused across frames/episodes."""
        payload = {
            "scene_id": self.scene_id,
            "schema_version": self.schema_version,
            "world_width_px": self.world_width_px,
            "canvas": [self.canvas_width_px, self.canvas_height_px],
            "ground": asdict(self.ground),
            "layers": [asdict(l) for l in self.layers],
            "props": [asdict(p) for p in self.props],
            "lighting": lighting_id or self.default_lighting,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneSpec":
        g = GroundPlane(**data.get("ground", {}))
        layers = [LayerSpec(**{**l, "tint_rgb": tuple(l["tint_rgb"]) if l.get("tint_rgb") else None}) for l in data.get("layers", [])]
        props = [PropPlacement(**{**p, "color_rgb": tuple(p.get("color_rgb", (71, 216, 220)))}) for p in data.get("props", [])]
        return cls(
            scene_id=data["scene_id"],
            display_name=data["display_name"],
            description=data.get("description", ""),
            world_width_px=int(data.get("world_width_px", 3600)),
            canvas_width_px=int(data.get("canvas_width_px", 1080)),
            canvas_height_px=int(data.get("canvas_height_px", 1920)),
            ground=g,
            layers=layers,
            props=props,
            default_lighting=data.get("default_lighting", "golden_hour"),
            default_weather=data.get("default_weather", "clear"),
            license=data.get("license", "COMMERCIAL_SAFE"),
            schema_version=data.get("schema_version", "1.0"),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load_json(cls, path: Path) -> "SceneSpec":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

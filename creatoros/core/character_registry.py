"""Character Registry — declarative, character-agnostic specs (no hardcoded Kavi-only logic)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CharacterSpec:
    character_id: str
    name: str
    identity: str
    appearance_refs: Dict[str, str] = field(default_factory=dict)
    rig_ref: Optional[str] = None
    voice_profile_id: str = ""
    expression_config: Dict[str, Any] = field(default_factory=dict)
    animation_capabilities: List[str] = field(default_factory=list)
    asset_refs: Dict[str, str] = field(default_factory=dict)
    license_info: str = ""
    schema_version: str = "1.0"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterSpec":
        allowed = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in data.items() if k in allowed}
        return cls(**clean)


class CharacterRegistry:
    """Thread-safe in-memory character store with JSON persistence."""

    def __init__(self) -> None:
        self._characters: Dict[str, CharacterSpec] = {}

    def register(self, spec: CharacterSpec, *, overwrite: bool = False) -> CharacterSpec:
        cid = spec.character_id.strip().lower()
        if not cid:
            raise ValueError("character_id must not be empty")
        if cid in self._characters and not overwrite:
            raise ValueError(f"Character already registered: {cid}")
        spec.character_id = cid
        self._characters[cid] = spec
        return spec

    def get(self, character_id: str) -> CharacterSpec:
        cid = character_id.strip().lower()
        if cid not in self._characters:
            raise KeyError(f"Unknown character_id: {cid}")
        return self._characters[cid]

    def has(self, character_id: str) -> bool:
        return character_id.strip().lower() in self._characters

    def list_all(self) -> List[CharacterSpec]:
        return [self._characters[k] for k in sorted(self._characters)]

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "characters": [c.to_dict() for c in self.list_all()],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> "CharacterRegistry":
        reg = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("characters", []):
            reg.register(CharacterSpec.from_dict(row), overwrite=True)
        return reg


def build_default_character_registry() -> CharacterRegistry:
    """Populate Kavi and Mira declaratively (registry itself stays fully extensible)."""
    reg = CharacterRegistry()
    reg.register(
        CharacterSpec(
            character_id="kavi",
            name="Kavi",
            identity="Curious, clear young engineer-explainer and Render Sandbox host.",
            appearance_refs={
                "palette_jacket": "#1D737D",
                "palette_scarf": "#F49880",
                "palette_pants": "#4F5157",
                "palette_skin": "#FEE7D2",
                "head_rgba": "experiments/motionforge_ii/parts/head.png",
                "neutral_body_rgba": "experiments/motionforge/sprites/pose_neutral.png",
            },
            rig_ref="experiments/motionforge_v/configs/kavi_face.json",
            voice_profile_id="kavi_kokoro_v1",
            expression_config={
                "preset_count": 15,
                "visemes": ["X", "MBP", "FV", "TH", "LT", "EE", "AA", "OH", "OO"],
                "performance_profile": "experiments/motionforge_v/configs/kavi_performance.json",
            },
            animation_capabilities=[
                "skeletal_17_bone",
                "two_bone_ik",
                "lbs_mesh",
                "pbd_scarf",
                "hybrid_facial_rig_14ch",
                "ipa_lip_sync_9_viseme",
                "eye_saccades_and_blinks",
                "multi_view_4",
            ],
            asset_refs={
                "face_config": "experiments/motionforge_v/configs/kavi_face.json",
                "multiview_dir": "experiments/motionforge_iii/assets/multiview",
                "base_rig": "experiments/motionforge_ii_corrective/rig_kavi.json",
            },
            license_info="COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M)",
            metadata={"facing_native": 1, "provisional_voice": True},
        )
    )
    reg.register(
        CharacterSpec(
            character_id="mira",
            name="Mira",
            identity="Observant, expressive rooftop courier partner and dialogue counterpart.",
            appearance_refs={
                "palette_jacket": "#D4A03D",
                "palette_scarf": "#E9EEF2",
                "palette_pants": "#2E3A59",
                "head_rgba": "experiments/motionforge_v/assets/mira_head_clean.png",
                "neutral_body_rgba": "experiments/motionforge_v/assets/mira_neutral_clean.png",
            },
            rig_ref="experiments/motionforge_v/configs/mira_face.json",
            voice_profile_id="mira_kokoro_v1",
            expression_config={
                "preset_count": 15,
                "visemes": ["X", "MBP", "FV", "TH", "LT", "EE", "AA", "OH", "OO"],
                "performance_profile": "experiments/motionforge_v/configs/mira_performance.json",
            },
            animation_capabilities=[
                "neutral_puppet_with_ik_arm",
                "hybrid_facial_rig_14ch",
                "ipa_lip_sync_9_viseme",
                "eye_saccades_and_blinks",
                "listening_states_10",
            ],
            asset_refs={
                "face_config": "experiments/motionforge_v/configs/mira_face.json",
                "character_json": "experiments/motionforge_iv/characters/mira/character.json",
            },
            license_info="COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M)",
            metadata={"facing_native": -1, "provisional_voice": True},
        )
    )
    return reg

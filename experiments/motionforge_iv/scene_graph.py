"""Phase 11: Reusable Interactive Scene Graph Architecture (`scene_graph.py`).

Lightweight ECS-style JSON-serializable scene definition separating:
  1. Simulation state (transforms, colliders, rigid bodies, env physics)
  2. Animation state (character rigs, FSM states, expressions)
  3. Scene events (pickups, handoffs, doors, collisions, weather triggers)
  4. Rendering layers (sky, parallax, props, characters, weather, debug overlays)
  5. Audio emitters (dialogue, ambient wind/rain, material SFX)
  6. Educational overlays / benchmarking / publication metadata

Character-agnostic & ready for MotionForge V, VoiceForge, SceneForge, StoryForge,
SoundForge, RenderForge, LearnForge, and DirectorForge without tying to Kavi or rooftops!
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SceneEntity:
    entity_id: str
    kind: str  # "character" | "prop" | "door" | "cloth" | "emitter" | "trigger"
    transform: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0, "angle_deg": 0.0, "scale": 1.0})
    components: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InteractiveScene:
    scene_id: str
    title: str
    environment: Dict[str, Any] = field(default_factory=dict)
    entities: List[SceneEntity] = field(default_factory=list)
    timeline_events: List[Dict[str, Any]] = field(default_factory=list)
    dialogue: List[Dict[str, Any]] = field(default_factory=list)
    camera: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=lambda: {"width": 1080, "height": 1920, "fps": 30, "resource_profile": "eco_4gb"})
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> "InteractiveScene":
        data = json.loads(path.read_text(encoding="utf-8"))
        ents = [SceneEntity(**e) for e in data.get("entities", [])]
        return cls(
            scene_id=data["scene_id"],
            title=data["title"],
            environment=data.get("environment", {}),
            entities=ents,
            timeline_events=data.get("timeline_events", []),
            dialogue=data.get("dialogue", []),
            camera=data.get("camera", {}),
            output=data.get("output", {}),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> List[str]:
        errs: List[str] = []
        if not self.scene_id:
            errs.append("missing_scene_id")
        seen = set()
        for e in self.entities:
            if e.entity_id in seen:
                errs.append(f"duplicate_entity_id:{e.entity_id}")
            seen.add(e.entity_id)
        for ev in self.timeline_events:
            if "time_s" not in ev or "action" not in ev:
                errs.append(f"invalid_timeline_event:{ev}")
        return errs

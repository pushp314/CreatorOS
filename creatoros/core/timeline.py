"""Unified Timeline Engine coordinating dialogue, audio, visemes, expressions, gestures, scene events & subtitles."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

STANDARD_TRACKS = (
    "dialogue",
    "audio",
    "visemes",
    "expressions",
    "gestures",
    "scene_events",
    "subtitles",
)


@dataclass
class TimelineClip:
    clip_id: str
    track: str
    start_s: float
    end_s: float
    character_id: Optional[str] = None
    label: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimelineClip":
        allowed = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class TimelineTrack:
    name: str
    clips: List[TimelineClip] = field(default_factory=list)

    def add(self, clip: TimelineClip) -> None:
        if clip.end_s < clip.start_s:
            raise ValueError(f"Clip {clip.clip_id} has end_s < start_s")
        self.clips.append(clip)
        self.clips.sort(key=lambda c: (c.start_s, c.end_s, c.clip_id))

    def at(self, t_s: float) -> List[TimelineClip]:
        return [c for c in self.clips if c.start_s <= t_s < c.end_s]

    def duration_s(self) -> float:
        return max((c.end_s for c in self.clips), default=0.0)


class TimelineEngine:
    """Deterministic multi-track scene timeline shared by VoiceForge, MotionForge & RenderForge."""

    def __init__(self, scene_id: str, fps: int = 30) -> None:
        self.scene_id = scene_id
        self.fps = fps
        self.tracks: Dict[str, TimelineTrack] = {name: TimelineTrack(name=name) for name in STANDARD_TRACKS}

    def add_clip(self, clip: TimelineClip) -> TimelineClip:
        if clip.track not in self.tracks:
            self.tracks[clip.track] = TimelineTrack(name=clip.track)
        self.tracks[clip.track].add(clip)
        return clip

    def duration_s(self) -> float:
        return round(max((tr.duration_s() for tr in self.tracks.values()), default=0.0), 4)

    def at(self, t_s: float) -> Dict[str, List[TimelineClip]]:
        return {name: tr.at(t_s) for name, tr in self.tracks.items()}

    def find_dialogue_overlaps(self, tolerance_s: float = 0.02) -> List[tuple[str, str, float]]:
        clips = self.tracks["dialogue"].clips
        overlaps: List[tuple[str, str, float]] = []
        for i in range(len(clips)):
            for j in range(i + 1, len(clips)):
                a, b = clips[i], clips[j]
                if a.character_id and b.character_id and a.character_id == b.character_id:
                    continue
                if a.payload.get("allow_overlap") or b.payload.get("allow_overlap"):
                    continue
                if b.start_s < a.end_s - tolerance_s:
                    overlaps.append((a.clip_id, b.clip_id, round(a.end_s - b.start_s, 3)))
        return overlaps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "scene_id": self.scene_id,
            "fps": self.fps,
            "duration_s": self.duration_s(),
            "tracks": {name: [c.to_dict() for c in tr.clips] for name, tr in self.tracks.items()},
        }

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> "TimelineEngine":
        data = json.loads(path.read_text(encoding="utf-8"))
        eng = cls(scene_id=data["scene_id"], fps=int(data.get("fps", 30)))
        for name, rows in data.get("tracks", {}).items():
            for row in rows:
                eng.add_clip(TimelineClip.from_dict(row))
        return eng

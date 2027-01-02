"""Stable Subsystem Protocols connecting CreatorOS Core, VoiceForge, MotionForge & future Forges."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from creatoros.core.timeline import TimelineEngine


@runtime_checkable
class VoiceForgeInterface(Protocol):
    """Contract any speech production backend exposes to CreatorOS Core."""

    def synthesize_dialogue(
        self,
        turns: List[Dict[str, Any]],
        out_dir: Path,
        *,
        scene_id: str,
        fps: int = 30,
        timeline: Optional[TimelineEngine] = None,
        bgm_path: Optional[Path] = None,
        progress_cb: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Generate raw + mastered speech, DP alignment, viseme tracks, SRT, and timeline updates."""
        ...


@runtime_checkable
class MotionForgeInterface(Protocol):
    """Contract MotionForge exposes to CreatorOS Core for consuming VoiceForge tracks."""

    def render_scene_frames(
        self,
        timeline: TimelineEngine,
        viseme_tracks: Dict[str, Dict[str, Any]],
        out_video_path: Path,
        *,
        audio_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        ...


# Lightweight extension hooks for future Forges (NOT implemented in Operation VoiceForge!)
@runtime_checkable
class SceneForgeHook(Protocol):
    def resolve_environment(self, scene_id: str) -> Dict[str, Any]: ...


@runtime_checkable
class StoryForgeHook(Protocol):
    def load_script(self, episode_id: str) -> Dict[str, Any]: ...


@runtime_checkable
class SoundForgeHook(Protocol):
    def mix_sfx(self, timeline: TimelineEngine, out_wav: Path) -> Path: ...


@runtime_checkable
class RenderForgeHook(Protocol):
    def encode(self, frames_spec: Dict[str, Any], out_mp4: Path) -> Path: ...


@runtime_checkable
class LearnForgeHook(Protocol):
    def build_explanation(self, experiment_id: str) -> Dict[str, Any]: ...


@runtime_checkable
class DirectorForgeHook(Protocol):
    def plan_shots(self, timeline: TimelineEngine) -> List[Dict[str, Any]]: ...

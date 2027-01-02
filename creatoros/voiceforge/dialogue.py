"""VF-06: Dialogue Orchestration — upgraded ConversationDirector with interruptions, cancel, failure recovery & EventBus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from creatoros.core.event_bus import EventBus, EventType

LISTENING_STATES: Dict[str, dict] = {
    "attentive":   {"expr": "neutral", "intensity": 0.35, "gaze": (0.28, 0.0), "thinking": False, "nod": False, "shake": False},
    "curious":     {"expr": "curious", "intensity": 0.65, "gaze": (0.34, -0.05), "thinking": False, "nod": False, "shake": False},
    "confused":    {"expr": "confused", "intensity": 0.72, "gaze": (0.18, -0.18), "thinking": True, "nod": False, "shake": False},
    "agreeing":    {"expr": "happy", "intensity": 0.50, "gaze": (0.30, 0.0), "thinking": False, "nod": True, "shake": False},
    "disagreeing": {"expr": "determined", "intensity": 0.58, "gaze": (0.22, 0.02), "thinking": False, "nod": False, "shake": True},
    "surprised":   {"expr": "surprised", "intensity": 0.74, "gaze": (0.35, -0.05), "thinking": False, "nod": False, "shake": False},
    "concerned":   {"expr": "worried", "intensity": 0.64, "gaze": (0.26, 0.08), "thinking": False, "nod": False, "shake": False},
    "amused":      {"expr": "amused", "intensity": 0.66, "gaze": (0.28, 0.02), "thinking": False, "nod": True, "shake": False},
    "distracted":  {"expr": "tired", "intensity": 0.40, "gaze": (-0.65, 0.12), "thinking": False, "nod": False, "shake": False},
    "thinking":    {"expr": "curious", "intensity": 0.45, "gaze": (-0.45, -0.40), "thinking": True, "nod": False, "shake": False},
}


@dataclass
class DialogueTurnSpec:
    turn_id: str
    character_id: str
    text: str
    emotion: str = "neutral"
    emotion_intensity: float = 0.68
    listener_state: str = "attentive"
    listener_delay_s: float = 0.26
    pause_before_s: float = 0.0
    pause_after_s: float = 0.28
    interrupt_prev_s: float = 0.0  # >0 only when intentional dramatic interruption is desired
    allow_overlap: bool = False
    voice_profile_override: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ScheduledTurn:
    turn_id: str
    character_id: str
    start_s: float
    duration_s: float
    text: str
    emotion: str = "neutral"
    emotion_intensity: float = 0.68
    listener_state: str = "attentive"
    listener_delay_s: float = 0.26
    allow_overlap: bool = False
    wav_path: Optional[str] = None
    raw_wav_path: Optional[str] = None
    words: List[dict] = field(default_factory=list)
    voice_profile_id: str = ""
    status: str = "ok"  # "ok" | "recovered_skip" | "failed"
    error: Optional[str] = None

    @property
    def end_s(self) -> float:
        return round(self.start_s + self.duration_s, 4)


class DialogueDirector:
    """Coordinates deterministic multi-character scripts with turn-taking, overlap guard & event emission."""

    def __init__(
        self,
        character_voices: Dict[str, str],
        *,
        event_bus: Optional[EventBus] = None,
    ) -> None:
        self.character_voices = dict(character_voices)
        self.event_bus = event_bus
        self.turns: List[ScheduledTurn] = []

    def schedule_turns(
        self,
        specs: List[DialogueTurnSpec],
        durations: Dict[str, float],
        *,
        lead_in_s: float = 0.25,
        on_missing: str = "raise",  # "raise" | "skip_recover"
    ) -> List[ScheduledTurn]:
        """Convert turn specs + real synthesized durations into non-overlapping scheduled turns."""
        scheduled: List[ScheduledTurn] = []
        cursor = lead_in_s
        prev_speaker: Optional[str] = None
        for sp in specs:
            if sp.character_id not in self.character_voices and not sp.voice_profile_override:
                raise KeyError(f"Unknown speaker '{sp.character_id}' on turn '{sp.turn_id}'")
            if sp.turn_id not in durations:
                if on_missing == "skip_recover":
                    scheduled.append(
                        ScheduledTurn(
                            turn_id=sp.turn_id,
                            character_id=sp.character_id,
                            start_s=round(cursor, 4),
                            duration_s=0.0,
                            text=sp.text,
                            emotion=sp.emotion,
                            status="recovered_skip",
                            error="missing_synthesized_audio",
                        )
                    )
                    continue
                raise KeyError(f"Missing audio duration for turn '{sp.turn_id}'")
            dur = float(durations[sp.turn_id])
            start = max(0.0, cursor + sp.pause_before_s - sp.interrupt_prev_s)
            allow_ov = sp.allow_overlap or (sp.interrupt_prev_s > 0.0)
            st = ScheduledTurn(
                turn_id=sp.turn_id,
                character_id=sp.character_id,
                start_s=round(start, 4),
                duration_s=round(dur, 4),
                text=sp.text,
                emotion=sp.emotion,
                emotion_intensity=sp.emotion_intensity,
                listener_state=sp.listener_state,
                listener_delay_s=sp.listener_delay_s,
                allow_overlap=allow_ov,
                voice_profile_id=sp.voice_profile_override or self.character_voices[sp.character_id],
            )
            scheduled.append(st)
            if self.event_bus:
                if prev_speaker != sp.character_id:
                    self.event_bus.emit(
                        EventType.SPEAKER_CHANGED,
                        t_s=start,
                        source="voiceforge.dialogue",
                        character_id=sp.character_id,
                        payload={"prev": prev_speaker, "turn_id": sp.turn_id},
                    )
                self.event_bus.emit(
                    EventType.EMOTION_CHANGED,
                    t_s=start,
                    source="voiceforge.dialogue",
                    character_id=sp.character_id,
                    payload={"emotion": sp.emotion, "intensity": sp.emotion_intensity},
                )
                self.event_bus.emit(
                    EventType.DIALOGUE_STARTED,
                    t_s=start,
                    source="voiceforge.dialogue",
                    character_id=sp.character_id,
                    payload={"turn_id": sp.turn_id, "text": sp.text},
                )
                self.event_bus.emit(
                    EventType.DIALOGUE_COMPLETED,
                    t_s=start + dur,
                    source="voiceforge.dialogue",
                    character_id=sp.character_id,
                    payload={"turn_id": sp.turn_id, "duration_s": dur},
                )
            prev_speaker = sp.character_id
            cursor = start + dur + sp.pause_after_s
        self.turns = scheduled
        return scheduled

    def detect_overlaps(self, tolerance_s: float = 0.02) -> List[Tuple[str, str, float]]:
        hits: List[Tuple[str, str, float]] = []
        active = [t for t in self.turns if t.status == "ok" and t.duration_s > 0.0]
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a, b = active[i], active[j]
                if a.character_id == b.character_id:
                    continue
                if a.allow_overlap or b.allow_overlap:
                    continue
                if b.start_s < a.end_s - tolerance_s:
                    hits.append((a.turn_id, b.turn_id, round(a.end_s - b.start_s, 3)))
        return hits

    def query_state_at(self, actor_id: str, t_s: float) -> dict:
        """Return active speaking OR delayed context-aware listening directive (strict mouth_allowed=False when listening)."""
        for tr in self.turns:
            if tr.status != "ok" or tr.duration_s <= 0.0:
                continue
            if tr.start_s <= t_s < tr.end_s:
                if tr.character_id == actor_id:
                    return {
                        "role": "speaker",
                        "turn_id": tr.turn_id,
                        "emotion": tr.emotion,
                        "intensity": tr.emotion_intensity,
                        "mouth_allowed": True,
                        "listener_state": None,
                        "thinking": False,
                    }
                reacted = t_s >= (tr.start_s + tr.listener_delay_s)
                lst_name = tr.listener_state if reacted else "attentive"
                lst = LISTENING_STATES.get(lst_name, LISTENING_STATES["attentive"])
                return {
                    "role": "listener",
                    "turn_id": tr.turn_id,
                    "emotion": lst["expr"],
                    "intensity": lst["intensity"],
                    "mouth_allowed": False,
                    "listener_state": lst_name,
                    "gaze": lst["gaze"],
                    "thinking": lst["thinking"],
                    "nod": lst["nod"] and abs(t_s - (tr.start_s + tr.listener_delay_s + 0.15)) < 0.04,
                    "shake": lst["shake"] and abs(t_s - (tr.start_s + tr.listener_delay_s + 0.15)) < 0.04,
                }
        return {
            "role": "idle",
            "turn_id": None,
            "emotion": "neutral",
            "intensity": 0.35,
            "mouth_allowed": False,
            "listener_state": "attentive",
            "thinking": False,
        }

    def run_with_recovery(
        self,
        specs: List[DialogueTurnSpec],
        synthesizer: Callable[[DialogueTurnSpec], dict],
        *,
        on_error: str = "skip",  # "raise" | "skip"
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> List[dict]:
        """Execute per-turn synthesis with cooperative cancellation and optional failure recovery."""
        results: List[dict] = []
        for sp in specs:
            if is_cancelled and is_cancelled():
                raise InterruptedError(f"Dialogue cancelled before turn '{sp.turn_id}'")
            try:
                res = synthesizer(sp)
                results.append({"turn_id": sp.turn_id, "status": "ok", **res})
            except Exception as exc:
                if on_error == "raise":
                    raise
                results.append({"turn_id": sp.turn_id, "status": "failed", "error": str(exc)})
        return results

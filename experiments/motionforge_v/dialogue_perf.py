"""EXP-47, EXP-48 & EXP-49: Dialogue Performance, Turn-Taking & Listening Reactions (`dialogue_perf.py`).

Enforces:
- Strict speaker-to-voice identity association
- Zero unintended simultaneous overlapping speech (explicit overlap conflict detector!)
- 10 context-aware listening states (`attentive`, `curious`, `confused`, `agreeing`,
  `disagreeing`, `surprised`, `concerned`, `amused`, `distracted`, `thinking`)
- Configurable reaction delays (`0.18-0.45s`) so characters never mirror expressions identically!
- Strict listener mouth closure (`mouth_open == 0.0`, `viseme == "X"`) while partner speaks!
- 9 reusable multi-character scenario blueprints for StoryForge / DirectorForge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

LISTENING_STATES: Dict[str, dict] = {
    "attentive":   {"expr": "neutral", "intensity": 0.35, "gaze": (0.28, 0.0), "thinking": False, "nod": False, "shake": False},
    "curious":     {"expr": "curious", "intensity": 0.65, "gaze": (0.34, -0.05), "thinking": False, "nod": False, "shake": False},
    "confused":    {"expr": "confused", "intensity": 0.72, "gaze": (0.18, -0.18), "thinking": True, "nod": False, "shake": False},
    "agreeing":    {"expr": "happy", "intensity": 0.48, "gaze": (0.30, 0.0), "thinking": False, "nod": True, "shake": False},
    "disagreeing": {"expr": "determined", "intensity": 0.58, "gaze": (0.22, 0.02), "thinking": False, "nod": False, "shake": True},
    "surprised":   {"expr": "surprised", "intensity": 0.74, "gaze": (0.35, -0.05), "thinking": False, "nod": False, "shake": False},
    "concerned":   {"expr": "worried", "intensity": 0.64, "gaze": (0.26, 0.08), "thinking": False, "nod": False, "shake": False},
    "amused":      {"expr": "amused", "intensity": 0.66, "gaze": (0.28, 0.02), "thinking": False, "nod": True, "shake": False},
    "distracted":  {"expr": "tired", "intensity": 0.40, "gaze": (-0.65, 0.12), "thinking": False, "nod": False, "shake": False},
    "thinking":    {"expr": "curious", "intensity": 0.45, "gaze": (-0.45, -0.40), "thinking": True, "nod": False, "shake": False},
}


@dataclass
class DialogueTurn:
    turn_id: str
    speaker_id: str
    start_s: float
    duration_s: float
    text: str
    speaker_emotion: str = "neutral"
    speaker_intensity: float = 0.68
    listener_state: str = "attentive"
    listener_delay_s: float = 0.28
    allow_overlap: bool = False
    wav_path: Optional[str] = None
    words: List[dict] = field(default_factory=list)

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


class ConversationDirector:
    """Manages multi-character turn-taking, overlap checks, and delayed listener reactions."""

    def __init__(self, speaker_voices: Dict[str, str], turns: List[DialogueTurn]) -> None:
        self.speaker_voices = dict(speaker_voices)
        self.turns = sorted(turns, key=lambda t: t.start_s)

    def detect_overlaps(self) -> List[Tuple[str, str, float]]:
        """Explicit negative-test overlap detector — flags unintended simultaneous speech!"""
        hits: List[Tuple[str, str, float]] = []
        for i in range(len(self.turns)):
            for j in range(i + 1, len(self.turns)):
                a, b = self.turns[i], self.turns[j]
                if a.speaker_id == b.speaker_id:
                    continue
                if b.start_s < a.end_s - 0.02 and not (a.allow_overlap or b.allow_overlap):
                    hits.append((a.turn_id, b.turn_id, round(a.end_s - b.start_s, 3)))
        return hits

    def validate_voices(self) -> List[str]:
        errs: List[str] = []
        for tr in self.turns:
            if tr.speaker_id not in self.speaker_voices:
                errs.append(f"unknown_speaker:{tr.speaker_id}:{tr.turn_id}")
        return errs

    def query_state_at(self, actor_id: str, t_s: float) -> dict:
        """Return active speaking OR delayed context-aware listening directive for `actor_id`."""
        for tr in self.turns:
            if tr.start_s <= t_s < tr.end_s:
                if tr.speaker_id == actor_id:
                    return {
                        "role": "speaker",
                        "turn_id": tr.turn_id,
                        "emotion": tr.speaker_emotion,
                        "intensity": tr.speaker_intensity,
                        "mouth_allowed": True,
                        "listener_state": None,
                        "thinking": False,
                    }
                # Listener applies reaction delay so both actors NEVER snap simultaneously!
                reacted = t_s >= (tr.start_s + tr.listener_delay_s)
                lst_name = tr.listener_state if reacted else "attentive"
                lst = LISTENING_STATES.get(lst_name, LISTENING_STATES["agreeing"])
                return {
                    "role": "listener",
                    "turn_id": tr.turn_id,
                    "emotion": lst["expr"],
                    "intensity": lst["intensity"],
                    "mouth_allowed": False,  # STRICT mouth closure while partner speaks!
                    "listener_state": lst_name,
                    "gaze": lst["gaze"],
                    "thinking": lst["thinking"],
                    "nod": lst["nod"] and abs(t_s - (tr.start_s + tr.listener_delay_s + 0.15)) < 0.04,
                    "shake": lst["shake"] and abs(t_s - (tr.start_s + tr.listener_delay_s + 0.15)) < 0.04,
                }
        return {"role": "idle", "turn_id": None, "emotion": "neutral", "intensity": 0.35, "mouth_allowed": False, "listener_state": "attentive", "thinking": False}


SCENARIO_CATALOG: List[dict] = [
    {"id": "greeting", "title": "Friendly Greeting", "kavi": "happy", "mira": "amused"},
    {"id": "question", "title": "Asking a Question", "kavi": "curious", "mira": "thinking"},
    {"id": "explain", "title": "Explaining a Hard Concept", "kavi": "determined", "mira": "confused"},
    {"id": "disagree", "title": "Polite Disagreement", "kavi": "angry", "mira": "disagreeing"},
    {"id": "surprise", "title": "Surprise & Reaction", "kavi": "excited", "mira": "surprised"},
    {"id": "humor", "title": "Humorous Exchange", "kavi": "amused", "mira": "happy"},
    {"id": "worried", "title": "Worried Conversation", "kavi": "worried", "mira": "concerned"},
    {"id": "encourage", "title": "Encouraging Response", "kavi": "sad", "mira": "agreeing"},
    {"id": "edu_chat", "title": "Educational Discussion", "kavi": "curious", "mira": "curious"},
]

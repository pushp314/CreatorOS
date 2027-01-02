"""Deterministic in-process Event Bus for CreatorOS subsystems."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class EventType(str, Enum):
    DIALOGUE_STARTED = "dialogue.started"
    DIALOGUE_COMPLETED = "dialogue.completed"
    SPEAKER_CHANGED = "speaker.changed"
    EMOTION_CHANGED = "emotion.changed"
    VISEME_UPDATED = "viseme.updated"
    EXPRESSION_CHANGED = "expression.changed"
    AUDIO_COMPLETED = "audio.completed"
    ANIMATION_COMPLETED = "animation.completed"
    RENDER_STARTED = "render.started"
    RENDER_COMPLETED = "render.completed"


@dataclass(frozen=True)
class CoreEvent:
    event_type: EventType
    t_s: float
    source: str
    seq: int = 0
    character_id: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


Subscriber = Callable[[CoreEvent], None]


class EventBus:
    """Deterministic synchronous pub/sub bus with monotonically numbered history."""

    def __init__(self, *, max_history: int = 10_000) -> None:
        self._subscribers: Dict[EventType, List[Subscriber]] = defaultdict(list)
        self._wildcard: List[Subscriber] = []
        self._history: List[CoreEvent] = []
        self._max_history = max_history
        self._seq = 0

    def subscribe(self, event_type: Optional[EventType], callback: Subscriber) -> None:
        if event_type is None:
            self._wildcard.append(callback)
        else:
            self._subscribers[event_type].append(callback)

    def emit(
        self,
        event_type: EventType,
        *,
        t_s: float = 0.0,
        source: str,
        character_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> CoreEvent:
        self._seq += 1
        evt = CoreEvent(
            event_type=event_type,
            t_s=round(float(t_s), 4),
            source=source,
            seq=self._seq,
            character_id=character_id,
            payload=dict(payload or {}),
        )
        self._history.append(evt)
        if len(self._history) > self._max_history:
            del self._history[: len(self._history) - self._max_history]
        for cb in list(self._subscribers.get(event_type, ())):
            cb(evt)
        for cb in list(self._wildcard):
            cb(evt)
        return evt

    def history(self, event_type: Optional[EventType] = None) -> List[CoreEvent]:
        if event_type is None:
            return list(self._history)
        return [e for e in self._history if e.event_type == event_type]

    def clear_history(self) -> None:
        self._history.clear()

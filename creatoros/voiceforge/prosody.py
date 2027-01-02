"""VF-04: Natural Prosody & Pacing Presets (segmentation/pause control — NO crude pitch hacks)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ProsodyPreset:
    name: str
    speed: float
    comma_pause_s: float
    sentence_pause_s: float
    question_pause_s: float
    paragraph_pause_s: float
    lead_in_s: float = 0.0
    description: str = ""


PROSODY_PRESETS: Dict[str, ProsodyPreset] = {
    "conversational": ProsodyPreset(
        name="conversational",
        speed=1.00,
        comma_pause_s=0.14,
        sentence_pause_s=0.28,
        question_pause_s=0.40,
        paragraph_pause_s=0.55,
        description="Natural everyday Kavi/Mira dialogue rhythm.",
    ),
    "explainer_warm": ProsodyPreset(
        name="explainer_warm",
        speed=0.98,
        comma_pause_s=0.16,
        sentence_pause_s=0.34,
        question_pause_s=0.46,
        paragraph_pause_s=0.62,
        description="Clear Render Sandbox educational pacing for complex ideas.",
    ),
    "curious_hook": ProsodyPreset(
        name="curious_hook",
        speed=1.03,
        comma_pause_s=0.12,
        sentence_pause_s=0.24,
        question_pause_s=0.48,
        paragraph_pause_s=0.50,
        description="Engaging opening question without rushing consonants.",
    ),
    "calm_reflection": ProsodyPreset(
        name="calm_reflection",
        speed=0.93,
        comma_pause_s=0.20,
        sentence_pause_s=0.44,
        question_pause_s=0.52,
        paragraph_pause_s=0.72,
        description="Unhurried concluding takeaway or thoughtful beat.",
    ),
}


def split_into_prosody_chunks(text: str, preset: ProsodyPreset) -> List[dict]:
    """Split text on natural sentence/paragraph boundaries with punctuation-aware pauses.

    Intentionally avoids mid-clause chopping (which makes TTS sound robotic!) and avoids
    any post-hoc pitch/time-stretch warping.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks: List[dict] = []
    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for s_idx, sent in enumerate(sentences):
            is_last_in_para = s_idx == len(sentences) - 1
            is_last_total = is_last_in_para and p_idx == len(paragraphs) - 1
            if is_last_total:
                pause = 0.0
            elif is_last_in_para:
                pause = preset.paragraph_pause_s
            elif sent.endswith("?"):
                pause = preset.question_pause_s
            else:
                pause = preset.sentence_pause_s
            chunks.append({
                "text": sent,
                "speed": preset.speed,
                "pause_after": round(pause, 3),
                "lead_in": preset.lead_in_s if (p_idx == 0 and s_idx == 0) else 0.0,
                "boundary": "paragraph" if is_last_in_para else ("question" if sent.endswith("?") else "sentence"),
            })
    return chunks

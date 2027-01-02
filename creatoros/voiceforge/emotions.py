"""VF-05: 10-Emotion Voice Control Registry & Honest Provider Capability Matrix.

Never fakes emotion by pitch-shifting or speed-cranking a neutral voice.
Explicitly distinguishes:
  - `native_instruct`: Qwen3-TTS-12Hz-0.6B-CustomVoice (`instruct` text conditioning)
  - `phrasing_only`:   Kokoro-82M (no native emotion token; punctuation/pause phrasing only)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

TARGET_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "excited",
    "sad",
    "angry",
    "curious",
    "worried",
    "confident",
    "calm",
    "hesitant",
)


@dataclass(frozen=True)
class EmotionDirective:
    name: str
    qwen_instruct: str
    kokoro_note: str
    recommended_preset: str
    facial_expression: str
    facial_intensity: float


EMOTION_DIRECTIVES: Dict[str, EmotionDirective] = {
    "neutral":   EmotionDirective("neutral", "Speak clearly and naturally in a relaxed conversational tone.", "Native neutral read; clear pacing.", "conversational", "neutral", 0.35),
    "happy":     EmotionDirective("happy", "Speak warmly with a gentle smile and natural lightness, not overly theatrical.", "Phrasing/punctuation only (no native emotion token).", "conversational", "happy", 0.65),
    "excited":   EmotionDirective("excited", "Speak with genuine enthusiasm and bright forward energy, keeping every word crisp.", "Phrasing/exclamation only (no native emotion token).", "curious_hook", "excited", 0.78),
    "sad":       EmotionDirective("sad", "Speak softly and gently with subtle disappointment and slower natural pauses.", "Slower sentence pauses only (no native sad timbre).", "calm_reflection", "sad", 0.62),
    "angry":     EmotionDirective("angry", "Speak firmly with controlled frustration and crisp consonants, without shouting.", "Phrasing/punctuation only (no native anger token).", "conversational", "angry", 0.70),
    "curious":   EmotionDirective("curious", "Speak with genuine curiosity and a gentle upward inquisitive inflection.", "Question intonation via '?' only (no native token).", "curious_hook", "curious", 0.68),
    "worried":   EmotionDirective("worried", "Speak with light concern and slightly tentative pacing, staying clear and natural.", "Phrasing/pause control only (no native worry token).", "calm_reflection", "worried", 0.65),
    "confident": EmotionDirective("confident", "Speak steadily and clearly with calm authority and grounded sentence endings.", "Well-matched to Kokoro natural neutral delivery.", "explainer_warm", "determined", 0.62),
    "calm":      EmotionDirective("calm", "Speak slowly, warmly, and reassuringly with gentle breathing pauses.", "Matches Kokoro calm_reflection preset pacing.", "calm_reflection", "neutral", 0.45),
    "hesitant":  EmotionDirective("hesitant", "Speak thoughtfully with slight uncertainty and a brief natural hesitation mid-thought.", "Ellipses/comma pause hints only (no native token).", "calm_reflection", "confused", 0.60),
}


def resolve_emotion_control(provider: str, emotion: str) -> dict:
    key = emotion.strip().lower()
    if key not in EMOTION_DIRECTIVES:
        raise KeyError(f"Unsupported emotion '{emotion}'. Valid: {TARGET_EMOTIONS}")
    d = EMOTION_DIRECTIVES[key]
    if provider == "qwen3_tts":
        return {
            "emotion": d.name,
            "mode": "native_instruct",
            "native_supported": True,
            "instruct": d.qwen_instruct,
            "prosody_preset": d.recommended_preset,
            "facial_expression": d.facial_expression,
            "facial_intensity": d.facial_intensity,
        }
    return {
        "emotion": d.name,
        "mode": "phrasing_only",
        "native_supported": False,
        "instruct": None,
        "note": d.kokoro_note,
        "prosody_preset": d.recommended_preset,
        "facial_expression": d.facial_expression,
        "facial_intensity": d.facial_intensity,
    }


def emotion_capability_matrix() -> List[dict]:
    return [
        {
            "emotion": e,
            "kokoro_82m": "phrasing_only (no native token)",
            "qwen3_tts_0_6b": "native_instruct",
            "facial_expression": EMOTION_DIRECTIVES[e].facial_expression,
            "facial_intensity": EMOTION_DIRECTIVES[e].facial_intensity,
        }
        for e in TARGET_EMOTIONS
    ]

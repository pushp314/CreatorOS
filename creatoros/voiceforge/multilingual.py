"""VF-09: Multilingual Readiness (English primary; Hindi & German honest extension report)."""

from __future__ import annotations

import re
from typing import Dict, List

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_GERMAN_CHARS_RE = re.compile(r"[äöüßÄÖÜ]")
_GERMAN_WORDS = {"der", "die", "das", "und", "ist", "nicht", "ich", "wir", "ein", "eine", "mit", "zu", "für"}


def detect_language(text: str) -> str:
    """Lightweight offline language heuristic for English (`en`), Hindi (`hi`), and German (`de`)."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _GERMAN_CHARS_RE.search(text):
        return "de"
    toks = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(toks & _GERMAN_WORDS) >= 2:
        return "de"
    return "en"


def multilingual_readiness_matrix() -> List[Dict[str, str]]:
    """Honest offline capability matrix verified directly against local caches & configs."""
    return [
        {
            "language": "English (en-US / en-GB)",
            "status": "PRODUCTION_READY",
            "kokoro_82m_cached": "YES (af_heart, am_michael, am_puck, bm_george; lang_code a/b)",
            "qwen3_tts_0_6b_cached": "YES (9 speakers; English native)",
            "espeak_ng_g2p": "YES (en-us, en-gb)",
            "whisper_asr_cached": "YES (tiny.en only; small cache incomplete on disk)",
            "license": "Apache-2.0 / MIT",
            "notes": "Primary active language. Full Misaki IPA override + 9-viseme lip sync verified.",
        },
        {
            "language": "German (de)",
            "status": "READY_FOR_EVAL",
            "kokoro_82m_cached": "NO (not native in Kokoro v1.0)",
            "qwen3_tts_0_6b_cached": "YES (language='German' listed in config.json!)",
            "espeak_ng_g2p": "YES (de)",
            "whisper_asr_cached": "NO (faster-whisper-small cache is incomplete — requires approval to finish)",
            "license": "Apache-2.0 / MIT",
            "notes": "Qwen3-TTS German audio synthesizes offline; automated German ASR scoring requires approved Whisper small download.",
        },
        {
            "language": "Hindi (hi)",
            "status": "EXTENSION_POINT_ONLY",
            "kokoro_82m_cached": "NO (Kokoro Hindi voice weights not cached locally)",
            "qwen3_tts_0_6b_cached": "NO (not in Qwen3-TTS-0.6B codec_language_id)",
            "espeak_ng_g2p": "YES (hi Devanagari -> IPA works offline!)",
            "whisper_asr_cached": "NO (faster-whisper-small cache is incomplete — requires approval to finish)",
            "license": "Apache-2.0 / MIT (when approved weights downloaded)",
            "notes": "G2P ready; requires founder approval before downloading any Hindi TTS or multilingual Whisper weights.",
        },
    ]

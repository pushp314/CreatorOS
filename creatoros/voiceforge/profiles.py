"""VF-02: Versioned Character Voice Identity profiles (no voice cloning, Apache-2.0 local models)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class CharacterVoiceProfile:
    profile_id: str
    character_id: str
    provider: str  # "kokoro" | "qwen3_tts"
    model_id: str
    model_version: str
    voice_id: str
    lang_code: str = "a"
    language: str = "English"
    speed: float = 1.0
    pitch_control_supported: bool = False
    prosody_preset: str = "conversational"
    emotion_control_mode: str = "phrasing_only"  # "phrasing_only" | "instruct_text"
    supported_emotions: List[str] = field(default_factory=list)
    pronunciation_overrides: Dict[str, str] = field(default_factory=dict)
    audio_master_profile: Dict[str, float] = field(default_factory=lambda: {"target_lufs": -14.8, "true_peak_dbtp": -1.5})
    license: str = "Apache-2.0"
    limitations: List[str] = field(default_factory=list)
    schema_version: str = "1.0"
    status: str = "provisional"

    def to_dict(self) -> dict:
        return asdict(self)


def build_default_voice_profiles() -> Dict[str, CharacterVoiceProfile]:
    """Return canonical versioned profiles for Kavi & Mira plus optional Qwen3-TTS candidates."""
    qwen_emotions = ["neutral", "happy", "excited", "sad", "angry", "curious", "worried", "confident", "calm", "hesitant"]
    return {
        "kavi_kokoro_v1": CharacterVoiceProfile(
            profile_id="kavi_kokoro_v1",
            character_id="kavi",
            provider="kokoro",
            model_id="hexgrad/Kokoro-82M",
            model_version="f3ff3571791e39611d31c381e3a41a3af07b4987",
            voice_id="am_puck",
            lang_code="a",
            language="English",
            speed=1.00,
            pitch_control_supported=False,
            prosody_preset="explainer_warm",
            emotion_control_mode="phrasing_only",
            supported_emotions=["neutral"],
            audio_master_profile={"target_lufs": -14.8, "true_peak_dbtp": -1.5},
            license="Apache-2.0",
            limitations=[
                "No native emotion conditioning token (punctuation/pacing/pause control only).",
                "No direct pitch slider; avoid post-hoc pitch-shifting.",
                "Requires Misaki phoneme overrides for 'Kavi', 'Mira', 'LUFS', 'viseme'.",
            ],
            status="active_provisional",
        ),
        "mira_kokoro_v1": CharacterVoiceProfile(
            profile_id="mira_kokoro_v1",
            character_id="mira",
            provider="kokoro",
            model_id="hexgrad/Kokoro-82M",
            model_version="f3ff3571791e39611d31c381e3a41a3af07b4987",
            voice_id="af_heart",
            lang_code="a",
            language="English",
            speed=1.02,
            pitch_control_supported=False,
            prosody_preset="conversational",
            emotion_control_mode="phrasing_only",
            supported_emotions=["neutral"],
            audio_master_profile={"target_lufs": -14.8, "true_peak_dbtp": -1.5},
            license="Apache-2.0",
            limitations=[
                "No native emotion conditioning token (punctuation/pacing/pause control only).",
                "Requires Misaki phoneme override for 'Mira' (/mˈiɹə/) so it does not say 'Myra'.",
            ],
            status="active_provisional",
        ),
        "kavi_qwen_aiden_v1": CharacterVoiceProfile(
            profile_id="kavi_qwen_aiden_v1",
            character_id="kavi",
            provider="qwen3_tts",
            model_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            model_version="0.6B-CustomVoice",
            voice_id="aiden",
            lang_code="a",
            language="English",
            speed=1.0,
            pitch_control_supported=False,
            prosody_preset="conversational",
            emotion_control_mode="instruct_text",
            supported_emotions=qwen_emotions,
            license="Apache-2.0",
            limitations=[
                "Slower on M4 than Kokoro-82M and higher memory footprint.",
                "Earlier MF3 benchmark mispronounced 'Kavi' as 'Covey' without respelling.",
                "Optional emotion-conditioned candidate; does not replace Kokoro baseline.",
            ],
            status="candidate_eval",
        ),
        "kavi_qwen_ryan_v1": CharacterVoiceProfile(
            profile_id="kavi_qwen_ryan_v1",
            character_id="kavi",
            provider="qwen3_tts",
            model_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            model_version="0.6B-CustomVoice",
            voice_id="ryan",
            lang_code="a",
            language="English",
            speed=1.0,
            pitch_control_supported=False,
            prosody_preset="explainer_warm",
            emotion_control_mode="instruct_text",
            supported_emotions=qwen_emotions,
            license="Apache-2.0",
            limitations=["Candidate voice for Kavi expressive lines; pending human listening sign-off."],
            status="candidate_eval",
        ),
        "mira_qwen_serena_v1": CharacterVoiceProfile(
            profile_id="mira_qwen_serena_v1",
            character_id="mira",
            provider="qwen3_tts",
            model_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            model_version="0.6B-CustomVoice",
            voice_id="serena",
            lang_code="a",
            language="English",
            speed=1.0,
            pitch_control_supported=False,
            prosody_preset="conversational",
            emotion_control_mode="instruct_text",
            supported_emotions=qwen_emotions,
            license="Apache-2.0",
            limitations=["Candidate expressive voice for Mira; pending human listening sign-off."],
            status="candidate_eval",
        ),
        "narrator_kokoro_michael_v1": CharacterVoiceProfile(
            profile_id="narrator_kokoro_michael_v1",
            character_id="narrator_alt",
            provider="kokoro",
            model_id="hexgrad/Kokoro-82M",
            model_version="f3ff3571791e39611d31c381e3a41a3af07b4987",
            voice_id="am_michael",
            lang_code="a",
            language="English",
            speed=1.0,
            emotion_control_mode="phrasing_only",
            supported_emotions=["neutral"],
            license="Apache-2.0",
            limitations=["MF3 WER 0.1429 vs am_puck 0.0714."],
            status="alternate_cached",
        ),
        "narrator_kokoro_george_v1": CharacterVoiceProfile(
            profile_id="narrator_kokoro_george_v1",
            character_id="narrator_uk",
            provider="kokoro",
            model_id="hexgrad/Kokoro-82M",
            model_version="f3ff3571791e39611d31c381e3a41a3af07b4987",
            voice_id="bm_george",
            lang_code="b",
            language="English",
            speed=0.96,
            emotion_control_mode="phrasing_only",
            supported_emotions=["neutral"],
            license="Apache-2.0",
            limitations=["British English voice (lang_code='b')."],
            status="alternate_cached",
        ),
    }


def save_voice_profiles(profiles: Dict[str, CharacterVoiceProfile], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema_version": "1.0", "profiles": {k: v.to_dict() for k, v in sorted(profiles.items())}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path

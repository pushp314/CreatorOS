"""VoiceForge — CreatorOS's primary local-first speech production subsystem."""

from creatoros.voiceforge.alignment import (
    VISEMES_9,
    align_script_to_whisper_dp,
    build_viseme_track_cached,
    cached_text_to_ipa,
    write_srt,
)
from creatoros.voiceforge.audio_enhance import (
    MasteringConfig,
    build_clean_lab_room_bed,
    master_audio,
    measure_loudness,
    mix_turns_to_raw_wav,
    trim_edge_silence,
)
from creatoros.voiceforge.dialogue import DialogueDirector, DialogueTurnSpec, LISTENING_STATES, ScheduledTurn
from creatoros.voiceforge.emotions import EMOTION_DIRECTIVES, TARGET_EMOTIONS, emotion_capability_matrix, resolve_emotion_control
from creatoros.voiceforge.multilingual import detect_language, multilingual_readiness_matrix
from creatoros.voiceforge.pipeline import VoiceForgeEngine
from creatoros.voiceforge.profiles import CharacterVoiceProfile, build_default_voice_profiles, save_voice_profiles
from creatoros.voiceforge.pronunciation import (
    DEFAULT_KOKORO_PHONEMES,
    DEFAULT_PLAIN_RESPELLINGS,
    PRONUNCIATION_TEST_FIXTURES,
    PronunciationEngine,
    normalize_text,
)
from creatoros.voiceforge.prosody import PROSODY_PRESETS, ProsodyPreset, split_into_prosody_chunks

__all__ = [
    "CharacterVoiceProfile",
    "DEFAULT_KOKORO_PHONEMES",
    "DEFAULT_PLAIN_RESPELLINGS",
    "DialogueDirector",
    "DialogueTurnSpec",
    "EMOTION_DIRECTIVES",
    "LISTENING_STATES",
    "MasteringConfig",
    "PRONUNCIATION_TEST_FIXTURES",
    "PROSODY_PRESETS",
    "PronunciationEngine",
    "ProsodyPreset",
    "ScheduledTurn",
    "TARGET_EMOTIONS",
    "VISEMES_9",
    "VoiceForgeEngine",
    "align_script_to_whisper_dp",
    "build_clean_lab_room_bed",
    "build_default_voice_profiles",
    "build_viseme_track_cached",
    "cached_text_to_ipa",
    "detect_language",
    "emotion_capability_matrix",
    "master_audio",
    "measure_loudness",
    "mix_turns_to_raw_wav",
    "multilingual_readiness_matrix",
    "normalize_text",
    "resolve_emotion_control",
    "save_voice_profiles",
    "split_into_prosody_chunks",
    "trim_edge_silence",
    "write_srt",
]

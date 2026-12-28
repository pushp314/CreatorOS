"""Central paths, toolchain resolution, and voice profiles for CreatorOS."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = ROOT_DIR / "projects"
OUTPUT_DIR = ROOT_DIR / "output"

VENV_CORE_PYTHON = ROOT_DIR / ".venv-core" / "bin" / "python"
VENV_KOKORO_PYTHON = ROOT_DIR / ".venv-kokoro" / "bin" / "python"
VENV_QWEN_PYTHON = ROOT_DIR / ".venv-qwen-tts" / "bin" / "python"


def resolve_ffmpeg() -> str:
    """Prefer Homebrew ffmpeg-full (has libass/freetype/drawtext/loudnorm)."""
    candidates = [
        os.environ.get("CREATOROS_FFMPEG", ""),
        "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        shutil.which("ffmpeg") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise FileNotFoundError("ffmpeg-full not found. Install via: brew install ffmpeg-full")


def resolve_ffprobe() -> str:
    candidates = [
        os.environ.get("CREATOROS_FFPROBE", ""),
        "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe",
        shutil.which("ffprobe") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise FileNotFoundError("ffprobe not found. Install via: brew install ffmpeg-full")


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    provider: str  # "kokoro" | "qwen3_tts"
    voice_id: str
    speed: float = 1.0
    instruct: str = ""
    lang_code: str = "a"


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "storyteller": VoiceProfile(
        name="storyteller",
        provider="kokoro",
        voice_id="am_michael",
        speed=1.04,  # Crisp dramatic pacing targeting ~45s
        lang_code="a",
    ),
    "technical_presenter": VoiceProfile(
        name="technical_presenter",
        provider="kokoro",
        voice_id="am_michael",
        speed=1.0,
        lang_code="a",
    ),
    "professional_presenter": VoiceProfile(
        name="professional_presenter",
        provider="kokoro",
        voice_id="bm_george",
        speed=0.96,
        lang_code="b",
    ),
    "storyteller_qwen": VoiceProfile(
        name="storyteller_qwen",
        provider="qwen3_tts",
        voice_id="ryan",
        speed=1.0,
        instruct="Speak slowly in a low, suspenseful, dramatic storytelling tone with tense pauses.",
    ),
    "fable_female": VoiceProfile(
        name="fable_female",
        provider="kokoro",
        voice_id="af_heart",
        speed=1.10,
        lang_code="a",
    ),
}

# BT.709 conversion & stream tagging (adapted from MoneyPrinterTurbo app/services/video.py, MIT)
BT709_VIDEO_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)

AUDIO_SAMPLE_RATE = 48_000
DEFAULT_WIDTH = 1080
DEFAULT_HEIGHT = 1920
DEFAULT_FPS = 30

# License registry for local MLX image models (prevents accidentally monetizing NC outputs)
MLX_MODEL_LICENSES: dict[str, dict[str, str]] = {
    "schnell": {
        "mode": "commercial",
        "label": "COMMERCIAL SAFE",
        "license": "Apache-2.0",
        "repo": "mflux-community/flux-1-schnell-mflux-q4",
    },
    "flux2-klein-4b": {
        "mode": "commercial",
        "label": "COMMERCIAL SAFE",
        "license": "Apache-2.0",
        "repo": "mflux-community/flux2-klein-4b-mflux-q4",
    },
    "anima-turbo": {
        "mode": "non_commercial",
        "label": "NON-COMMERCIAL ONLY",
        "license": "CircleStone NC + NVIDIA Open Model",
        "repo": "mflux-community/anima-turbo-mflux-q4",
    },
    "anima-aesthetic": {
        "mode": "non_commercial",
        "label": "NON-COMMERCIAL ONLY",
        "license": "CircleStone NC + NVIDIA Open Model",
        "repo": "mflux-community/anima-aesthetic-mflux-q4",
    },
}


def resolve_model_license(model_name: str | None) -> dict[str, str]:
    key = (model_name or "schnell").strip().lower()
    if key in MLX_MODEL_LICENSES:
        return MLX_MODEL_LICENSES[key]
    if "anima" in key:
        return MLX_MODEL_LICENSES["anima-turbo"]
    if "klein" in key and "4b" in key:
        return MLX_MODEL_LICENSES["flux2-klein-4b"]
    if "schnell" in key:
        return MLX_MODEL_LICENSES["schnell"]
    return {
        "mode": "verify",
        "label": "VERIFY LICENSE",
        "license": "Unknown/Custom",
        "repo": model_name or "unknown",
    }

"""CreatorOS ContinuityForge — Local-first multi-model video continuation & episode assembly.

Kept lightweight at import time so non-OpenCV venvs (`.venv-core`, `.venv-kokoro`) can
import `voice_continuity` or `adapters` without requiring `cv2`.
"""

__all__ = [
    "adapters",
    "assembler",
    "color_match",
    "frames",
    "inspector",
    "normalize",
    "scenes",
    "voice_continuity",
]

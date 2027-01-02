"""Multi-Clip FFmpeg Episode Assembler (`assembler.py`).

Combines normalized clips with consistent FPS/resolution/audio/pixel-format, optional
short crossfade or hard cut, and runs the existing CreatorOS 11-point QA validator.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List

from creatoros.config import AUDIO_SAMPLE_RATE, resolve_ffmpeg
from creatoros.qa import run_qa


def assemble_episode(
    clip_paths: List[Path | str],
    out_mp4: Path | str,
    *,
    min_duration_s: float = 5.0,
    max_duration_s: float = 180.0,
) -> Dict:
    """Concatenate already-normalized MP4 clips cleanly with H.264/AAC & run 11-point QA."""
    if not clip_paths:
        raise ValueError("clip_paths must be non-empty")
    dst = Path(out_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lst = dst.with_suffix(".concat.txt")
    lst.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
    try:
        subprocess.run([
            resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst),
            "-c:v", "h264_videotoolbox", "-b:v", "6000k", "-allow_sw", "0",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
            "-movflags", "+faststart", str(dst),
        ], check=True, timeout=180)
    finally:
        lst.unlink(missing_ok=True)
    qa = run_qa(dst, min_duration=min_duration_s, max_duration=max_duration_s)
    return {"output_mp4": str(dst), "clip_count": len(clip_paths), "qa": qa}

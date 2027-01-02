"""Video metadata & loudness inspection via `ffprobe` and `ffmpeg` (`inspector.py`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict

from creatoros.config import resolve_ffmpeg


def inspect_video(video_path: Path | str) -> Dict[str, Any]:
    """Return real measured stream metadata, duration, frame count, and EBU R128 loudness."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(p),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    data = json.loads(probe.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fps = 0.0
    if vs and vs.get("r_frame_rate") and "/" in vs["r_frame_rate"]:
        num, den = vs["r_frame_rate"].split("/")
        fps = round(float(num) / max(1.0, float(den)), 3)

    lufs = None
    tp = None
    if aus is not None:
        eb = subprocess.run(
            [
                resolve_ffmpeg(), "-hide_banner", "-i", str(p),
                "-af", "ebur128=peak=true", "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=60,
        )
        m_i = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", eb.stderr)
        m_p = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", eb.stderr)
        if m_i:
            lufs = float(m_i[-1])
        if m_p:
            tp = float(m_p[-1])

    dur = float(fmt.get("duration") or 0.0)
    nb_frames = int(vs.get("nb_frames") or round(dur * fps)) if vs else 0
    return {
        "file_name": p.name,
        "file_size_bytes": p.stat().st_size,
        "duration_s": round(dur, 4),
        "nb_frames": nb_frames,
        "width": int(vs["width"]) if vs else 0,
        "height": int(vs["height"]) if vs else 0,
        "aspect_ratio": f"{vs['width']}:{vs['height']}" if vs else "none",
        "fps": fps,
        "video_codec": vs.get("codec_name") if vs else None,
        "pix_fmt": vs.get("pix_fmt") if vs else None,
        "bitrate_kbps": round(float(fmt.get("bit_rate") or 0.0) / 1000.0, 1),
        "has_audio": aus is not None,
        "audio_codec": aus.get("codec_name") if aus else None,
        "audio_sr": int(aus.get("sample_rate") or 0) if aus else 0,
        "audio_channels": int(aus.get("channels") or 0) if aus else 0,
        "integrated_lufs": lufs,
        "true_peak_dbfs": tp,
    }

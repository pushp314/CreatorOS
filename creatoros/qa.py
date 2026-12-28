"""Automated QA checks for rendered CreatorOS MP4 outputs."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from creatoros.config import resolve_ffmpeg, resolve_ffprobe


def run_qa(
    mp4_path: Path,
    *,
    expected_width: int = 1080,
    expected_height: int = 1920,
    expected_fps: int = 30,
    min_duration: float = 35.0,
    max_duration: float = 55.0,
) -> dict:
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()

    # 1. Stream & container inspection
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(mp4_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    v_dur = float(v_stream.get("duration", info["format"]["duration"])) if v_stream else 0.0
    a_dur = float(a_stream.get("duration", info["format"]["duration"])) if a_stream else 0.0
    fmt_dur = float(info["format"]["duration"])
    fps_num, fps_den = (v_stream.get("r_frame_rate", "0/1").split("/") if v_stream else ("0", "1"))
    fps = round(float(fps_num) / max(float(fps_den), 1.0), 2)

    # 2. Black-frame detection (ignoring tiny 0.2s fade tails)
    bd = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(mp4_path), "-vf", "blackdetect=d=0.6:pix_th=0.05", "-an", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    black_segments = re.findall(r"black_start:[\d.]+ black_end:[\d.]+ black_duration:[\d.]+", bd.stderr)

    # 3. EBU R128 loudness & true-peak clipping check
    ln = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-vn", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    summary_block = ln.stderr.split("Summary:")[-1] if "Summary:" in ln.stderr else ln.stderr
    i_match = re.search(r"Integrated loudness:\s*I:\s*(-?[\d.]+)\s*LUFS", summary_block)
    tp_match = re.search(r"True peak:\s*Peak:\s*(-?[\d.]+)\s*dBFS", summary_block)
    integrated_lufs = float(i_match.group(1)) if i_match else None
    true_peak_dbfs = float(tp_match.group(1)) if tp_match else None

    checks = {
        "has_video_stream": v_stream is not None,
        "has_audio_stream": a_stream is not None,
        "video_codec_h264": bool(v_stream and v_stream.get("codec_name") == "h264"),
        "audio_codec_aac": bool(a_stream and a_stream.get("codec_name") == "aac"),
        "pixel_format_yuv420p": bool(v_stream and v_stream.get("pix_fmt") == "yuv420p"),
        "resolution_match": bool(v_stream and v_stream.get("width") == expected_width and v_stream.get("height") == expected_height),
        "fps_match": abs(fps - expected_fps) <= 0.1,
        "duration_in_range": min_duration <= fmt_dur <= max_duration,
        "av_sync_ok": abs(v_dur - a_dur) <= 0.25,
        "no_extended_black_frames": len(black_segments) == 0,
        "no_audio_clipping": (true_peak_dbfs is not None and true_peak_dbfs < 0.0),
    }
    return {
        "passed": all(checks.values()),
        "file_size_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2),
        "format_duration_s": round(fmt_dur, 3),
        "video_duration_s": round(v_dur, 3),
        "audio_duration_s": round(a_dur, 3),
        "resolution": f"{v_stream.get('width')}x{v_stream.get('height')}" if v_stream else None,
        "fps": fps,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "pix_fmt": v_stream.get("pix_fmt") if v_stream else None,
        "integrated_lufs": integrated_lufs,
        "true_peak_dbfs": true_peak_dbfs,
        "black_segments": black_segments,
        "checks": checks,
    }

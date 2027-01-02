"""FPS, resolution, character-aware vertical reframing & EBU R128 normalization (`normalize.py`)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from creatoros.config import AUDIO_SAMPLE_RATE, resolve_ffmpeg
from experiments.continuityforge.color_match import match_color_lab


def compute_reframe_window(bgr: np.ndarray, target_aspect: float = 9.0 / 16.0) -> Tuple[int, int, int, int]:
    """Compute a character-aware crop `(x0, y0, x1, y1)` using edge+warmth saliency centroid."""
    h, w = bgr.shape[:2]
    cur_aspect = w / float(h)
    if cur_aspect <= target_aspect * 1.02:
        # Already vertical or taller: crop vertically if needed
        nh = min(h, int(round(w / target_aspect)))
        y0 = (h - nh) // 2
        return (0, y0, w, y0 + nh)
    # Landscape -> vertical 9:16 crop centered on horizontal saliency centroid!
    cw = min(w, int(round(h * target_aspect)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Use |dI/dx| (vertical edges) so full-width horizon/floor lines cannot bias centroid to center!
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    col_energy = gx.mean(axis=0)
    # Subtract median background energy so uniform textured bands contribute zero weight
    col_energy = np.maximum(0.0, col_energy - float(np.median(col_energy)))
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    # Require minimum luminance (Y >= 65) so dark slate/brown backgrounds never match skin mask!
    skin = (
        (ycrcb[:, :, 0] >= 65)
        & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
        & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
    ).astype(np.float32)
    # Color-contrast vs median column color catches non-skin anime silhouettes & armor
    med_bgr = np.median(bgr.reshape(-1, 3), axis=0).astype(np.float32)
    chroma_sal = np.linalg.norm(bgr.astype(np.float32) - med_bgr, axis=2).mean(axis=0)
    chroma_sal = np.maximum(0.0, chroma_sal - float(np.percentile(chroma_sal, 55)))
    weights = col_energy * 2.0 + chroma_sal * 0.8 + skin.mean(axis=0) * 180.0 + 1e-4
    # Peak-focused centroid (weighted power concentrates on the dominant character cluster)
    w_norm = weights / max(1e-6, float(weights.max()))
    w_focus = (w_norm ** 2) + 1e-6
    xs = np.arange(w, dtype=np.float32)
    cx = float((xs * w_focus).sum() / w_focus.sum())
    x0 = int(round(max(0.0, min(float(w - cw), cx - cw * 0.5))))
    return (x0, 0, x0 + cw, h)


def normalize_clip(
    in_mp4: Path | str,
    out_mp4: Path | str,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    color_ref_bgr: Optional[np.ndarray] = None,
    color_strength: float = 0.85,
    target_lufs: float = -14.6,
    target_tp_db: float = -2.0,
) -> Dict:
    """Normalize resolution (character-aware reframe), FPS, optional LAB colour match & audio."""
    src = Path(in_mp4)
    dst = Path(out_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    src_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_s = src_n / max(src_fps, 1.0)
    out_n = max(1, int(round(dur_s * fps)))

    # Probe audio presence
    ap = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(src)], capture_output=True, text=True, timeout=15)
    has_audio = bool(ap.stdout.strip())

    # Smooth character-aware reframe center via EMA damping
    tmp_v = dst.with_suffix(".tmp_v.mp4")
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "h264_videotoolbox", "-b:v", "6000k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(tmp_v),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    ema_x0 = None
    try:
        for oi in range(out_n):
            si = min(src_n - 1, int(round(oi * (src_fps / float(fps)))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, si)
            ok, bgr = cap.read()
            if not ok:
                continue
            x0, y0, x1, y1 = compute_reframe_window(bgr, width / float(height))
            if ema_x0 is None:
                ema_x0 = float(x0)
            else:
                ema_x0 = ema_x0 * 0.90 + x0 * 0.10
            cw = x1 - x0
            sx0 = int(round(max(0.0, min(float(bgr.shape[1] - cw), ema_x0))))
            crop = bgr[y0:y1, sx0 : sx0 + cw]
            res = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
            if color_ref_bgr is not None:
                res = match_color_lab(res, color_ref_bgr, strength=color_strength)
            proc.stdin.write(res.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=180) != 0:
            raise RuntimeError(proc.stderr.read().decode("utf-8", "ignore")[-300:])
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    if has_audio:
        subprocess.run([
            resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_v), "-i", str(src), "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-af", f"loudnorm=I={target_lufs}:TP={target_tp_db}:LRA=11,alimiter=limit=0.76:level=disabled",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(dst),
        ], check=True, timeout=90)
    else:
        subprocess.run([
            resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_v), "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
            "-shortest", "-movflags", "+faststart", str(dst),
        ], check=True, timeout=60)
    tmp_v.unlink(missing_ok=True)
    return {"output_mp4": str(dst), "duration_s": round(dur_s, 3), "fps": fps, "width": width, "height": height, "had_audio": has_audio, "color_matched": color_ref_bgr is not None}

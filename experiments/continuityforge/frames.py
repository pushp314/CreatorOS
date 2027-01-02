"""Keyframe, ending-frame, and character reference crop extraction (`frames.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def extract_ending_frame(video_path: Path | str, out_png: Path | str, *, offset_from_end: int = 1) -> Dict:
    """Extract the exact last usable frame (default: final frame) cleanly for I2V continuation."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    idx = max(0, n - max(1, offset_from_end))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    # Guard against empty EOF frame on VBR MP4s
    while not ok and idx > 0:
        idx -= 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read ending frame from {video_path}")
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), bgr)
    h, w = bgr.shape[:2]
    return {"frame_idx": idx, "total_frames": n, "timestamp_s": round(idx / fps, 3), "width": w, "height": h, "path": str(out_p)}


def extract_keyframes(video_path: Path | str, out_dir: Path | str, *, count: int = 6) -> List[Dict]:
    """Uniformly sample keyframe PNGs across a clip (first, intermediates, last)."""
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    idxs = sorted({min(n - 1, max(0, int(round(k * (n - 1) / max(1, count - 1))))) for k in range(count)})
    out: List[Dict] = []
    for k, idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            continue
        p = od / f"kf_{k:02d}_f{idx:05d}.png"
        cv2.imwrite(str(p), bgr)
        out.append({"k": k, "frame_idx": idx, "timestamp_s": round(idx / fps, 3), "path": str(p)})
    cap.release()
    return out


def extract_character_ref(
    image_path: Path | str,
    out_png: Path | str,
    *,
    bbox_norm: Optional[Tuple[float, float, float, float]] = None,
    pad_frac: float = 0.08,
) -> Dict:
    """Extract a clean character reference crop using explicit box or warm-skin/edge saliency."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = bgr.shape[:2]
    if bbox_norm is not None:
        x0 = int(round(bbox_norm[0] * w))
        y0 = int(round(bbox_norm[1] * h))
        x1 = int(round(bbox_norm[2] * w))
        y1 = int(round(bbox_norm[3] * h))
    else:
        # Lightweight edge + center-weighted saliency bbox (zero heavy model load!)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        prior = np.exp(-(((xx - w * 0.5) / (w * 0.35)) ** 2 + ((yy - h * 0.50) / (h * 0.38)) ** 2))
        sal = cv2.GaussianBlur(edges * prior, (31, 31), 0)
        thr = float(np.percentile(sal, 86))
        ys, xs = np.where(sal >= thr)
        if xs.size < 100:
            x0, y0, x1, y1 = int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.85)
        else:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
        pw, ph = int((x1 - x0) * pad_frac), int((y1 - y0) * pad_frac)
        x0, y0 = max(0, x0 - pw), max(0, y0 - ph)
        x1, y1 = min(w, x1 + pw), min(h, y1 + ph)

    crop = bgr[y0:y1, x0:x1]
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), crop)
    return {"bbox_px": [x0, y0, x1, y1], "size_px": [int(crop.shape[1]), int(crop.shape[0])], "path": str(out_p)}

"""Scene-boundary detection using HSV histogram Bhattacharyya distance + luma delta (`scenes.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def detect_scene_boundaries(
    video_path: Path | str,
    *,
    sample_stride: int = 2,
    hist_threshold: float = 0.42,
    luma_threshold: float = 28.0,
    min_shot_s: float = 0.45,
) -> Dict:
    """Detect shot cuts reliably without heavy neural models."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cuts: List[Dict] = []
    prev_hist = None
    prev_luma = None
    last_cut_s = -999.0

    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0:
            small = cv2.resize(bgr, (180, 320), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
            luma = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
            if prev_hist is not None and prev_luma is not None:
                dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                dl = abs(luma - prev_luma)
                ts = idx / fps
                if (dist >= hist_threshold or dl >= luma_threshold) and (ts - last_cut_s >= min_shot_s):
                    cuts.append({
                        "frame_idx": idx,
                        "timestamp_s": round(ts, 3),
                        "hist_dist": round(dist, 4),
                        "luma_delta": round(dl, 2),
                    })
                    last_cut_s = ts
            prev_hist = hist
            prev_luma = luma
        idx += 1
    cap.release()
    return {
        "video": Path(video_path).name,
        "fps": round(fps, 3),
        "total_frames": total,
        "duration_s": round(total / max(fps, 1.0), 3),
        "cut_count": len(cuts),
        "cuts": cuts,
    }

"""Reinhard LAB colour/contrast matching & un-clamped cross-clip continuity metrics (`color_match.py`)."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


def match_color_lab(src_bgr: np.ndarray, ref_bgr: np.ndarray, *, strength: float = 0.85) -> np.ndarray:
    """Match source frame's perceptual LAB mean & std to reference frame (blended by `strength`)."""
    s = max(0.0, min(1.0, strength))
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = src_lab.copy()
    for ch in range(3):
        sm, ss = float(src_lab[:, :, ch].mean()), max(1e-3, float(src_lab[:, :, ch].std()))
        rm, rs = float(ref_lab[:, :, ch].mean()), max(1e-3, float(ref_lab[:, :, ch].std()))
        ratio = max(0.55, min(1.80, rs / ss))  # avoid extreme noise amplification
        matched = (src_lab[:, :, ch] - sm) * ratio + rm
        out[:, :, ch] = src_lab[:, :, ch] * (1.0 - s) + matched * s
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1, c2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2) + 1e-6
    return float((num / den).mean())


def compute_continuity_metrics(ref_end_bgr: np.ndarray, cont_start_bgr: np.ndarray) -> Dict[str, float]:
    """Un-clamped perceptual seam metrics between Clip A's ending frame and Clip B's start frame."""
    h, w = 320, 180
    a = cv2.resize(ref_end_bgr, (w, h), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cont_start_bgr, (w, h), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-4 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ha = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 24], [0, 180, 0, 256])
    hb = cv2.calcHist([cv2.cvtColor(b, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(ha, ha, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hb, hb, 0, 1, cv2.NORM_MINMAX)
    hist_corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
    la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_delta = float(np.sqrt(np.mean((la.mean(axis=(0, 1)) - lb.mean(axis=(0, 1))) ** 2)))
    return {
        "ssim_first_frame": round(_ssim_gray(ga, gb), 4),
        "psnr_db": round(psnr, 2),
        "hsv_hist_corr": round(hist_corr, 4),
        "lab_mean_delta_e": round(lab_delta, 2),
        "luma_delta": round(abs(float(ga.mean()) - float(gb.mean())), 2),
    }


def compute_temporal_stability(video_path: str, *, max_frames: int = 120) -> Dict[str, float]:
    """Measure consecutive-frame flicker (luma jump) and optical motion energy (un-clamped)."""
    cap = cv2.VideoCapture(str(video_path))
    diffs = []
    luma_jumps = []
    prev = None
    cnt = 0
    while cnt < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(bgr, (180, 320)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(g - prev))))
            luma_jumps.append(abs(float(g.mean()) - float(prev.mean())))
        prev = g
        cnt += 1
    cap.release()
    return {
        "frames_sampled": cnt,
        "mean_motion_mad": round(float(np.mean(diffs)), 3) if diffs else 0.0,
        "mean_luma_flicker": round(float(np.mean(luma_jumps)), 3) if luma_jumps else 0.0,
        "max_luma_flicker": round(float(max(luma_jumps)), 3) if luma_jumps else 0.0,
    }

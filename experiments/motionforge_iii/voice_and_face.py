"""EXP-30: Character Voice Normalizer, Word-to-Viseme Aligner & Facial Animation Rig (`voice_and_face.py`).

Honest design (DEC-010):
- `models--mlx-community--MuseTalk-1.5-q4` has NO downloaded weights locally.
- Rather than downloading large models without approval, we drive crisp cel-shaded facial
  animation using:
  1. `faster-whisper` word timestamps (in `.venv-core`) mapped to 8 phonetic visemes
     (`X`, `A`, `E`, `I`, `O`, `U`, `M`, `F`) weighted by frame-level WAV RMS + ZCR!
  2. Natural non-robotic seeded eye blinking (2.6–5.1s intervals, crisp close / soft open).
  3. Eye gaze tracking `(gx, gy)` & eyebrow height/tilt across 6 expressions:
     `neutral`, `happy`, `fear`, `anger`, `surprise`, `curiosity`.
- Also provides `normalize_for_tts()` using character-pack pronunciation rules so technical
  acronyms (`IK`, `FK`, `LBS`, `LUFS`, `dBTP`, `px/f`) sound natural!
"""

from __future__ import annotations

import math
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.motionforge_iii.character_pack import FaceAnchors

EXPRESSIONS = ("neutral", "happy", "fear", "anger", "surprise", "curiosity")
VISEMES = ("X", "A", "E", "I", "O", "U", "M", "F")


def normalize_for_tts(text: str, pronunciation_map: Optional[Dict[str, str]] = None) -> str:
    """Replace technical shorthand with spoken English using character pack rules."""
    out = text
    pmap = pronunciation_map or {
        "IK": "eye kay", "FK": "eff kay", "LBS": "linear blend skinning",
        "px/f": "pixels per frame", "LUFS": "luffs", "dBTP": "decibels true peak",
        "FLUX.2": "Flux two", "RSS": "RAM",
    }
    # Replace longest keys first with safe word boundaries
    for k in sorted(pmap.keys(), key=len, reverse=True):
        if "/" in k or "." in k:
            out = out.replace(k, pmap[k])
        else:
            out = re.sub(rf"\b{re.escape(k)}\b", pmap[k], out)
    return out


def _word_to_viseme_seq(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ["X"]
    seq: List[str] = []
    i = 0
    while i < len(w):
        ch = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in "mbp":
            seq.append("M")
        elif ch in "fv":
            seq.append("F")
        elif ch == "o" and nxt == "o":
            seq.append("U"); i += 1
        elif ch == "e" and nxt == "e":
            seq.append("I"); i += 1
        elif ch == "o":
            seq.append("O")
        elif ch == "u":
            seq.append("U")
        elif ch == "a":
            seq.append("A")
        elif ch == "e":
            seq.append("E")
        elif ch in "iy":
            seq.append("I")
        elif ch in "wq":
            seq.append("U")
        else:
            seq.append("E")
        i += 1
    # Collapse consecutive duplicates to keep mouth motion readable & snappy
    collapsed = [seq[0]]
    for v in seq[1:]:
        if v != collapsed[-1]:
            collapsed.append(v)
    return collapsed[:5]


def load_wav_energy(wav_path: Optional[Path], n_frames: int, fps: int) -> Tuple[np.ndarray, np.ndarray]:
    if not wav_path or not wav_path.is_file():
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)

    rms = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    spf = max(1, int(sr / fps))
    for i in range(n_frames):
        seg = data[i * spf : (i + 1) * spf]
        if seg.size < 8:
            continue
        rms[i] = float(np.sqrt(np.mean(seg * seg)))
        zcr[i] = float(np.mean(np.abs(np.diff(np.sign(seg))) > 0))
    # Gentle smoothing preserves crisp syllabic beats without flicker
    k = np.array([0.18, 0.64, 0.18], dtype=np.float32)
    rms = np.convolve(rms, k, mode="same")
    p95 = float(np.percentile(rms, 95)) + 1e-6
    rms = np.clip((rms - p95 * 0.05) / (p95 * 0.95), 0.0, 1.0)
    zp95 = float(np.percentile(zcr, 95)) + 1e-6
    zcr = np.clip(zcr / zp95, 0.0, 1.0)
    return rms, zcr


def build_viseme_track(
    words: List[dict],
    wav_path: Optional[Path],
    n_frames: int,
    fps: int,
) -> Tuple[List[str], np.ndarray]:
    """Return `(visemes[n_frames], openness[n_frames])` synchronized to words + audio RMS."""
    rms, zcr = load_wav_energy(wav_path, n_frames, fps)
    visemes: List[str] = ["X"] * n_frames
    openness = np.zeros(n_frames, dtype=np.float32)

    if words:
        for w in words:
            tok = str(w.get("word") or "")
            t0, t1 = float(w["start"]), float(w["end"])
            seq = _word_to_viseme_seq(tok)
            f0 = max(0, int(round(t0 * fps)))
            f1 = min(n_frames, max(f0 + 1, int(round(t1 * fps))))
            span = max(1, f1 - f0)
            for f in range(f0, f1):
                u = (f - f0) / span
                v = seq[min(len(seq) - 1, int(u * len(seq)))]
                visemes[f] = v

    # Modulate openness strictly with actual audio RMS (never flap mouth during silence!)
    open_lut = {"X": 0.0, "M": 0.08, "F": 0.25, "I": 0.48, "E": 0.62, "U": 0.44, "O": 0.78, "A": 1.0}
    for i in range(n_frames):
        e = float(rms[i])
        if e < 0.06:
            visemes[i] = "X"
            openness[i] = 0.0
            continue
        if visemes[i] == "X":
            # Acoustic fallback if a sound falls slightly outside word bounds
            visemes[i] = "F" if zcr[i] > 0.72 else ("O" if e > 0.62 else ("A" if e > 0.38 else "E"))
        openness[i] = min(1.0, e * (0.45 + 0.75 * open_lut.get(visemes[i], 0.5)))

    return visemes, openness


def generate_blink_schedule(n_frames: int, fps: int, seed: int = 2027) -> np.ndarray:
    """Seeded natural blink envelope (0=open, 1=closed) — fast 2f close, 3f reopen."""
    rng = np.random.default_rng(seed)
    blink = np.zeros(n_frames, dtype=np.float32)
    f = int(rng.uniform(1.4, 2.8) * fps)
    while f < n_frames - 6:
        # 5-frame natural blink: 0.5 -> 1.0 -> 1.0 -> 0.55 -> 0.15
        pat = [0.55, 1.0, 1.0, 0.5, 0.15]
        for k, val in enumerate(pat):
            if f + k < n_frames:
                blink[f + k] = max(blink[f + k], val)
        f += int(rng.uniform(2.6, 5.1) * fps)
    return blink


@dataclass
class FaceState:
    expression: str = "neutral"
    viseme: str = "X"
    mouth_open: float = 0.0
    blink: float = 0.0
    gaze_x: float = 0.0   # -1..+1
    gaze_y: float = 0.0   # -1..+1


_EXPR_BROW = {
    # (dy_l, dy_r, tilt_l_deg, tilt_r_deg, eye_open_mult, mouth_smile)
    "neutral":   (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "happy":     (-0.04, -0.04, -5.0, 5.0, 0.90, 0.8),
    "fear":      (-0.07, -0.07, -16.0, 16.0, 1.18, -0.5),
    "anger":     (0.04, 0.04, 20.0, -20.0, 0.86, -0.7),
    "surprise":  (-0.09, -0.09, 0.0, 0.0, 1.24, -0.1),
    "curiosity": (-0.06, 0.02, -14.0, 6.0, 1.06, 0.25),
}


def draw_face_overlay_on_head(
    head_rgba: np.ndarray,
    anchors: FaceAnchors,
    state: FaceState,
) -> np.ndarray:
    """Apply crisp cel-shaded blink, gaze, brows, expression, and viseme mouth onto a COPY of `head_rgba`."""
    import cv2

    if not anchors.visible:
        return head_rgba
    out = head_rgba.copy()
    orig_rgb = np.ascontiguousarray(out[:, :, :3])
    rgb = orig_rgb.copy()
    h, w = out.shape[:2]
    skin_col = (int(anchors.skin_rgb[0]), int(anchors.skin_rgb[1]), int(anchors.skin_rgb[2]))  # RGB canvas!
    hair_col = (int(anchors.hair_rgb[0]), int(anchors.hair_rgb[1]), int(anchors.hair_rgb[2]))
    ink = (28, 26, 34)
    # Protect dark anime hair bangs & alpha border from ever being overwritten by skin patches!
    is_skin_or_eye = (out[:, :, 3] > 200) & (
        ((orig_rgb[:, :, 0].astype(np.int16) - orig_rgb[:, :, 2].astype(np.int16)) > 16)
        | (orig_rgb.mean(axis=2) > 170)
    )
    # Mask strictly for upper brow skin area (never touches dark blue-black hair!)
    is_bright_skin = (out[:, :, 3] > 200) & (orig_rgb[:, :, 0] > 195) & (orig_rgb[:, :, 1] > 160) & (orig_rgb[:, :, 2] > 130)

    dy_l, dy_r, tl, tr, e_mult, smile = _EXPR_BROW.get(state.expression, _EXPR_BROW["neutral"])
    ex_r = max(4, int(round(w * anchors.eye_radius_norm)))
    ey_h = max(3, int(round(ex_r * 0.85 * e_mult)))
    eyes = [(anchors.eye_l, anchors.brow_l, dy_l, tl), (anchors.eye_r, anchors.brow_r, dy_r, tr)]
    if math.hypot(anchors.eye_l[0] - anchors.eye_r[0], anchors.eye_l[1] - anchors.eye_r[1]) < 0.03:
        eyes = [eyes[0]]

    # 1. Eyebrows (delicate anime ink line drawn cleanly over protected skin — NEVER paints across bangs!)
    if state.expression != "neutral":
        brow_layer = rgb.copy()
        for (_, brow_uv, bdy, btilt) in eyes:
            bx = int(round(brow_uv[0] * w))
            by = int(round((brow_uv[1] + bdy * 0.42) * h))
            ang = math.radians(btilt)
            hl = ex_r * 0.90
            p1 = (int(round(bx - math.cos(ang) * hl)), int(round(by - math.sin(ang) * hl)))
            p2 = (int(round(bx + math.cos(ang) * hl)), int(round(by + math.sin(ang) * hl)))
            cv2.line(brow_layer, p1, p2, hair_col, max(2, ex_r // 4), cv2.LINE_AA)
        rgb[is_bright_skin] = brow_layer[is_bright_skin]

    # 2. Eye blink & subtle gaze highlight (strictly masked inside skin/eye silhouette!)
    eye_layer = rgb.copy()
    for (eye_uv, _, _, _) in eyes:
        ex, ey = int(round(eye_uv[0] * w)), int(round(eye_uv[1] * h))
        if state.blink > 0.08:
            lid_h = max(2, int(round(ey_h * 1.45 * state.blink)))
            cv2.ellipse(eye_layer, (ex, ey), (int(ex_r * 1.25), lid_h), 0, 0, 360, skin_col, -1, cv2.LINE_AA)
            if state.blink > 0.62:
                cv2.line(eye_layer, (ex - int(ex_r * 0.90), ey + 1), (ex + int(ex_r * 0.90), ey + 1), ink, max(2, ex_r // 3), cv2.LINE_AA)
        elif abs(state.gaze_x) > 0.2 or abs(state.gaze_y) > 0.2:
            gx = int(round(ex + state.gaze_x * ex_r * 0.20))
            gy = int(round(ey + state.gaze_y * ey_h * 0.16))
            cv2.circle(eye_layer, (gx, gy), max(1, ex_r // 4), (250, 252, 255), -1, cv2.LINE_AA)
    rgb[is_skin_or_eye] = eye_layer[is_skin_or_eye]

    # 3. Viseme Mouth (crisp cel-shaded anime sizing!)
    mx = int(round(anchors.mouth[0] * w))
    my = int(round(anchors.mouth[1] * h))
    mw = max(10, int(round(w * anchors.mouth_width_norm)))

    # Clear original tiny static mouth line ONLY when speaking or expressing
    if state.mouth_open > 0.06 or state.expression != "neutral":
        cv2.ellipse(rgb, (mx, my), (int(mw * 0.58), int(mw * 0.30)), 0, 0, 360, skin_col, -1, cv2.LINE_AA)

    v = state.viseme if state.mouth_open > 0.06 else "X"
    if v == "X":
        if state.expression == "surprise":
            cv2.ellipse(rgb, (mx, my + 1), (max(3, mw // 5), max(3, mw // 4)), 0, 0, 360, (72, 38, 46), -1, cv2.LINE_AA)
            cv2.ellipse(rgb, (mx, my + 1), (max(3, mw // 5), max(3, mw // 4)), 0, 0, 360, ink, 1, cv2.LINE_AA)
        elif abs(smile) > 0.15:
            pts = []
            for k in range(9):
                u = (k / 8.0) * 2.0 - 1.0
                px = mx + int(round(u * mw * 0.42))
                py = my + int(round(smile * (1.0 - u * u) * mw * 0.16))
                pts.append([px, py])
            cv2.polylines(rgb, [np.array(pts, dtype=np.int32)], False, ink, max(2, mw // 12), cv2.LINE_AA)
        elif state.expression != "neutral":
            cv2.line(rgb, (mx - mw // 3, my), (mx + mw // 3, my), ink, 2, cv2.LINE_AA)
        out[:, :, :3] = rgb
        return out

    shapes = {
        "M": (0.80, 0.07),
        "F": (0.78, 0.18),
        "I": (0.94, 0.24),
        "E": (0.88, 0.34),
        "U": (0.40, 0.30),
        "O": (0.54, 0.46),
        "A": (0.80, 0.52),
    }
    ws, hs = shapes.get(v, (0.74, 0.32))
    rx = max(3, int(round(mw * 0.50 * ws)))
    ry = max(2, int(round(mw * hs * (0.55 + 0.55 * state.mouth_open))))
    if v == "M":
        cv2.line(rgb, (mx - rx, my), (mx + rx, my), ink, max(2, mw // 11), cv2.LINE_AA)
        out[:, :, :3] = rgb
        return out
    cv2.ellipse(rgb, (mx, my + int(ry * 0.08)), (rx, ry), 0, 0, 360, (68, 36, 44), -1, cv2.LINE_AA)
    if v in ("A", "E", "I", "F") and ry >= 4:
        cv2.ellipse(rgb, (mx, my - int(ry * 0.34)), (max(2, int(rx * 0.76)), max(1, int(ry * 0.32))), 0, 0, 180, (244, 240, 232), -1, cv2.LINE_AA)
    if v in ("A", "O") and ry >= 5:
        cv2.ellipse(rgb, (mx, my + int(ry * 0.56)), (max(2, int(rx * 0.58)), max(2, int(ry * 0.36))), 0, 180, 360, (192, 86, 94), -1, cv2.LINE_AA)
    cv2.ellipse(rgb, (mx, my + int(ry * 0.08)), (rx, ry), 0, 0, 360, ink, max(1, mw // 14), cv2.LINE_AA)
    out[:, :, :3] = rgb
    return out

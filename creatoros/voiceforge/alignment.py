"""VF-08: Cached, language-aware IPA & Viseme Alignment Bridge (reuses MotionForge V!).

Preserves full MotionForge V compatibility (same 9 visemes `X, MBP, FV, TH, LT, EE, AA, OH, OO`),
adds an in-process LRU cache for `espeak-ng -v <lang> -q --ipa`, and exposes detailed
articulation telemetry (MBP closure, FV, AA, OH, OO, silence flap, missed speech, SRT writer).
"""

from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from experiments.motionforge_v.lip_sync import (
    VISEMES_9,
    VISEME_OPENNESS,
    VISEME_WIDTH,
    align_script_to_whisper_dp,
    ipa_word_to_visemes,
)


@functools.lru_cache(maxsize=4096)
def cached_text_to_ipa(text: str, espeak_voice: str = "en-us") -> str:
    """Cached local `espeak-ng` IPA conversion supporting `en-us`, `en-gb`, `hi`, `de`, etc."""
    try:
        res = subprocess.run(
            ["espeak-ng", "-v", espeak_voice, "-q", "--ipa", text],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except Exception:
        return text.lower()


def compute_wav_energy(wav_path: Optional[Path], n_frames: int, fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalized frame-level RMS envelope and zero-crossing rate from a WAV file."""
    rms = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    if wav_path is None or not Path(wav_path).is_file():
        return rms, zcr
    import soundfile as sf
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    mono = data.mean(axis=1) if data.ndim == 2 else data
    spf = max(1, int(round(sr / float(fps))))
    for i in range(n_frames):
        chunk = mono[i * spf : (i + 1) * spf]
        if chunk.size == 0:
            break
        rms[i] = float(np.sqrt(np.mean(chunk * chunk)))
        if chunk.size > 1:
            zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(chunk).astype(np.int8)))))
    p95 = float(np.percentile(rms, 95)) if np.any(rms > 0) else 1.0
    if p95 > 1e-6:
        rms = np.clip(rms / p95, 0.0, 1.0)
    return rms, zcr


def build_viseme_track_cached(
    aligned_words: List[dict],
    wav_path: Optional[Path],
    n_frames: int,
    fps: int,
    *,
    espeak_voice: str = "en-us",
    silence_thresh: float = 0.065,
    anticipation_frames: int = 1,
) -> dict:
    """Build MF5-compatible coarticulated 9-viseme track + articulation audit metrics."""
    rms, zcr = compute_wav_energy(wav_path, n_frames, fps)
    visemes = ["X"] * n_frames
    raw_open = np.zeros(n_frames, dtype=np.float32)
    raw_width = np.ones(n_frames, dtype=np.float32)

    for w in aligned_words:
        tok = str(w.get("word", ""))
        seq = ipa_word_to_visemes(cached_text_to_ipa(tok, espeak_voice))
        f0 = max(0, int(round(float(w["start"]) * fps)))
        f1 = min(n_frames, max(f0 + 1, int(round(float(w["end"]) * fps))))
        span = max(1, f1 - f0)
        for f in range(f0, f1):
            # Shift shape slightly earlier for anticipatory coarticulation
            u = min(1.0, (f - f0 + 0.5 * anticipation_frames) / span)
            visemes[f] = seq[min(len(seq) - 1, int(u * len(seq)))]

    for i in range(n_frames):
        e = float(rms[i])
        if e < silence_thresh:
            visemes[i] = "X"
            raw_open[i] = 0.0
            raw_width[i] = 1.0
            continue
        if visemes[i] == "X":
            visemes[i] = "FV" if zcr[i] > 0.72 else ("OH" if e > 0.58 else "EE")
        target_o = VISEME_OPENNESS.get(visemes[i], 0.45)
        raw_open[i] = 0.0 if visemes[i] == "MBP" else min(1.0, e * (0.42 + 0.72 * target_o))
        raw_width[i] = VISEME_WIDTH.get(visemes[i], 1.0)

    if n_frames >= 3:
        sm_open = raw_open.copy()
        sm_width = raw_width.copy()
        for i in range(1, n_frames - 1):
            if rms[i] >= silence_thresh:
                if visemes[i] != "MBP":
                    sm_open[i] = 0.22 * raw_open[i - 1] + 0.56 * raw_open[i] + 0.22 * raw_open[i + 1]
                sm_width[i] = 0.18 * raw_width[i - 1] + 0.52 * raw_width[i] + 0.30 * raw_width[i + 1]
        raw_open, raw_width = sm_open, sm_width

    jaw_drop = np.clip(raw_open * 0.72, 0.0, 1.0)
    silent_mask = rms < silence_thresh
    speech_mask = ~silent_mask
    silence_flap = float(np.mean(raw_open[silent_mask] > 0.05) * 100.0) if np.any(silent_mask) else 0.0
    missed_speech = float(np.mean(raw_open[speech_mask] < 0.03) * 100.0) if np.any(speech_mask) else 0.0

    def _hit(vname: str, check_fn) -> float:
        idxs = [i for i, v in enumerate(visemes) if v == vname and speech_mask[i]]
        return round(float(np.mean([check_fn(raw_open[i], raw_width[i]) for i in idxs]) * 100.0), 2) if idxs else 100.0

    counts: Dict[str, int] = {}
    for v in visemes:
        counts[v] = counts.get(v, 0) + 1

    # Audio-to-mouth onset lag estimate (ms): compare rising speech energy vs rising mouth open
    onset_lag_ms = 0.0
    if len(rms) > 4:
        e_on = np.where((rms[:-1] < silence_thresh) & (rms[1:] >= silence_thresh))[0]
        m_on = np.where((raw_open[:-1] < 0.04) & (raw_open[1:] >= 0.04))[0]
        if len(e_on) and len(m_on):
            lags = []
            for e0 in e_on:
                nearest = m_on[np.argmin(np.abs(m_on - e0))]
                if abs(int(nearest - e0)) <= 6:
                    lags.append((float(nearest - e0) / float(fps)) * 1000.0)
            if lags:
                onset_lag_ms = round(float(np.mean(lags)), 2)

    return {
        "fps": fps,
        "visemes": visemes,
        "openness": raw_open,
        "width": raw_width,
        "jaw_drop": jaw_drop,
        "rms": rms,
        "metrics": {
            "silence_flap_pct": round(silence_flap, 2),
            "missed_speech_pct": round(missed_speech, 2),
            "mbp_closure_hit_pct": _hit("MBP", lambda o, w: o <= 0.05),
            "fv_active_pct": _hit("FV", lambda o, w: o > 0.03),
            "aa_open_pct": _hit("AA", lambda o, w: o >= 0.18),
            "oo_round_pct": _hit("OO", lambda o, w: w <= 0.85),
            "active_viseme_types": len(set(visemes)),
            "mean_onset_lag_ms": onset_lag_ms,
            "viseme_counts": counts,
        },
    }


def _fmt_srt_ts(t_s: float) -> str:
    ms_total = max(0, int(round(t_s * 1000.0)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: List[dict], out_srt: Path, *, max_words: int = 5) -> Path:
    """Write clean, non-overlapping mobile-readable `.srt` subtitle file."""
    lines: List[str] = []
    idx = 1
    for cue in cues:
        words = cue.get("words") or []
        speaker = cue.get("speaker_label")
        prefix = f"{speaker}: " if speaker else ""
        if not words:
            s0 = float(cue["start_s"])
            s1 = max(s0 + 0.25, float(cue["end_s"]))
            lines.append(f"{idx}\n{_fmt_srt_ts(s0)} --> {_fmt_srt_ts(s1)}\n{prefix}{cue['text'].strip()}\n")
            idx += 1
            continue
        for k in range(0, len(words), max_words):
            grp = words[k : k + max_words]
            s0 = float(grp[0]["start"])
            s1 = max(s0 + 0.12, float(grp[-1]["end"]))
            txt = " ".join(str(w["word"]) for w in grp)
            lbl = prefix if k == 0 else ""
            lines.append(f"{idx}\n{_fmt_srt_ts(s0)} --> {_fmt_srt_ts(s1)}\n{lbl}{txt}\n")
            idx += 1
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return out_srt


__all__ = [
    "VISEMES_9",
    "align_script_to_whisper_dp",
    "build_viseme_track_cached",
    "cached_text_to_ipa",
    "compute_wav_energy",
    "write_srt",
]

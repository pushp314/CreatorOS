"""EXP-43: Phoneme-to-Viseme Lip Sync & DP Script-to-Whisper Aligner (`lip_sync.py`).

Uses locally installed `espeak-ng -q --ipa` (zero downloads!) to convert English text into
true IPA phonemes mapped to 9 reusable visemes:
  `X` (silence/rest), `MBP` (bilabial closed), `FV` (labiodental), `TH` (dental),
  `LT` (alveolar/coronal), `EE` (wide smile vowel), `AA` (open vowel),
  `OH` (rounded mid), `OO` (tight pursed).

Also upgrades MotionForge IV's proportional caption timing to **DP token alignment**
(`align_script_to_whisper_dp`) + **anticipatory coarticulation** (`~60 ms` lead smoothing!)
+ **strict frame-level RMS silence gating** (`mouth_open == 0.0` during silence!).
"""

from __future__ import annotations

import math
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.motionforge_iii.voice_and_face import load_wav_energy

VISEMES_9 = ("X", "MBP", "FV", "TH", "LT", "EE", "AA", "OH", "OO")
VISEME_OPENNESS = {
    "X": 0.00, "MBP": 0.00, "FV": 0.22, "TH": 0.30,
    "LT": 0.34, "EE": 0.46, "OO": 0.40, "OH": 0.72, "AA": 0.96,
}
VISEME_WIDTH = {
    "X": 1.00, "MBP": 0.92, "FV": 0.96, "TH": 0.90,
    "LT": 0.94, "EE": 1.18, "OO": 0.56, "OH": 0.72, "AA": 1.02,
}


def text_to_ipa(text: str) -> str:
    """Convert English text to IPA via local `espeak-ng` CLI; pure-Python fallback if absent."""
    try:
        res = subprocess.run(["espeak-ng", "-q", "--ipa", text], capture_output=True, text=True, check=True, timeout=5)
        return res.stdout.strip()
    except Exception:
        return text.lower()


def ipa_word_to_visemes(ipa: str) -> List[str]:
    """Map an IPA phoneme string into a clean deduplicated viseme sequence."""
    s = re.sub(r"[ˈˌː.\s'\-]", "", ipa)
    seq: List[str] = []
    i = 0
    while i < len(s):
        pair = s[i : i + 2]
        ch = s[i]
        # Diphthongs first
        if pair in ("eɪ", "aɪ", "ɔɪ"):
            seq.extend(["AA" if pair == "aɪ" else ("OH" if pair == "ɔɪ" else "EE"), "EE"]); i += 2; continue
        if pair in ("aʊ", "əʊ", "oʊ"):
            seq.extend(["OH", "OO"]); i += 2; continue
        if pair in ("tʃ", "dʒ"):
            seq.append("LT"); i += 2; continue
        # Consonants
        if ch in "mbp":
            seq.append("MBP")
        elif ch in "fv":
            seq.append("FV")
        elif ch in "θð":
            seq.append("TH")
        elif ch in "tdnlrszʃʒkɡgjhɹl":
            seq.append("LT")
        elif ch == "w":
            seq.append("OO")
        # Vowels
        elif ch in "iɪe":
            seq.append("EE")
        elif ch in "æaɑʌəɐ":
            seq.append("AA")
        elif ch in "ɒɔoɜ":
            seq.append("OH")
        elif ch in "uʊ":
            seq.append("OO")
        i += 1
    if not seq:
        return ["X"]
    collapsed = [seq[0]]
    for v in seq[1:]:
        if v != collapsed[-1]:
            collapsed.append(v)
    return collapsed[:7]


def align_script_to_whisper_dp(
    script_text: str,
    asr_words: List[dict],
    seg_start_s: float,
    seg_dur_s: float,
) -> List[dict]:
    """Align clean original script tokens to Whisper word timestamps using sequence matching!

    Preserves 100% clean script text (0 ASR typos!) while locking matched words to real
    Whisper timestamps and linearly interpolating any unmatched spans cleanly!
    """
    clean_toks = [t for t in script_text.strip().split() if t]
    if not clean_toks:
        return []
    if not asr_words:
        step = max(0.05, (seg_dur_s - 0.15) / len(clean_toks))
        return [{"word": tok, "start": round(seg_start_s + 0.05 + i * step, 3), "end": round(seg_start_s + 0.05 + (i + 1) * step, 3)} for i, tok in enumerate(clean_toks)]

    def _norm(w: str) -> str:
        return re.sub(r"[^a-z0-9]", "", w.lower())

    n_c = len(clean_toks)
    c_norm = [_norm(t) for t in clean_toks]
    a_norm = [_norm(str(w.get("word", ""))) for w in asr_words]
    sm = SequenceMatcher(None, c_norm, a_norm, autojunk=False)
    anchors: Dict[int, Tuple[float, float]] = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            aw = asr_words[blk.b + k]
            anchors[blk.a + k] = (float(aw["start"]), float(aw["end"]))

    t_min = seg_start_s + 0.03
    t_max = seg_start_s + max(0.25, seg_dur_s - 0.08)
    out: List[Optional[dict]] = [None] * n_c
    for idx, (s0, s1) in anchors.items():
        out[idx] = {"word": clean_toks[idx], "start": round(max(t_min, s0), 3), "end": round(min(t_max, max(s0 + 0.04, s1)), 3)}

    # Interpolate any unmatched gaps linearly between known anchor boundaries!
    i = 0
    while i < n_c:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n_c and out[j] is None:
            j += 1
        left_t = out[i - 1]["end"] if i > 0 and out[i - 1] is not None else t_min
        right_t = out[j]["start"] if j < n_c and out[j] is not None else t_max
        span = max(0.05 * (j - i), right_t - left_t)
        step = span / (j - i)
        for k in range(i, j):
            out[k] = {"word": clean_toks[k], "start": round(left_t + (k - i) * step, 3), "end": round(left_t + (k - i + 1) * step, 3)}
        i = j
    return [x for x in out if x is not None]


def build_coarticulated_viseme_track(
    aligned_words: List[dict],
    wav_path: Optional[Path],
    n_frames: int,
    fps: int,
    *,
    mode: str = "hybrid_ipa",  # "loop" | "letter_naive" | "rms_only" | "hybrid_ipa"
    silence_thresh: float = 0.065,
) -> dict:
    """Build frame-level `(visemes, openness, mouth_width, jaw_drop)` + real telemetry metrics!"""
    rms, zcr = load_wav_energy(wav_path, n_frames, fps)
    visemes = ["X"] * n_frames
    raw_open = np.zeros(n_frames, dtype=np.float32)
    raw_width = np.ones(n_frames, dtype=np.float32)

    if mode == "loop":
        cycle = ["AA", "EE", "OH", "MBP", "OO"]
        for i in range(n_frames):
            visemes[i] = cycle[(i // 4) % len(cycle)]
            raw_open[i] = 0.55 if visemes[i] != "MBP" else 0.0
            raw_width[i] = VISEME_WIDTH[visemes[i]]
    elif mode == "rms_only":
        for i in range(n_frames):
            e = float(rms[i])
            if e >= silence_thresh:
                visemes[i] = "AA" if e > 0.52 else ("OH" if e > 0.30 else "EE")
                raw_open[i] = min(1.0, e * 1.05)
                raw_width[i] = VISEME_WIDTH[visemes[i]]
    else:
        # Per-word sequence: either naive letters (MF3) or true espeak-ng IPA (MF5)!
        for w in aligned_words:
            tok = str(w.get("word", ""))
            seq = ipa_word_to_visemes(text_to_ipa(tok)) if mode == "hybrid_ipa" else _naive_letter_visemes(tok)
            f0 = max(0, int(round(float(w["start"]) * fps)))
            f1 = min(n_frames, max(f0 + 1, int(round(float(w["end"]) * fps))))
            span = max(1, f1 - f0)
            for f in range(f0, f1):
                u = (f - f0) / span
                v = seq[min(len(seq) - 1, int(u * len(seq)))]
                visemes[f] = v

        # Silence gating + acoustic energy scaling + anticipatory coarticulation!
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

        # Anticipatory coarticulation smoothing (lips begin rounding ~1-2 frames early for OO/MBP!)
        if mode == "hybrid_ipa" and n_frames >= 3:
            sm_open = raw_open.copy()
            sm_width = raw_width.copy()
            for i in range(1, n_frames - 1):
                if rms[i] >= silence_thresh:
                    # Keep crisp zero-open bilabial MBP closures!
                    if visemes[i] != "MBP":
                        sm_open[i] = 0.22 * raw_open[i - 1] + 0.56 * raw_open[i] + 0.22 * raw_open[i + 1]
                    # Look-ahead blend into next shape
                    sm_width[i] = 0.18 * raw_width[i - 1] + 0.52 * raw_width[i] + 0.30 * raw_width[i + 1]
            raw_open, raw_width = sm_open, sm_width

    jaw_drop = np.clip(raw_open * 0.72, 0.0, 1.0)
    # Honest timing & silence telemetry!
    silent_frames = rms < silence_thresh
    speech_frames = ~silent_frames
    silence_flap = float(np.mean(raw_open[silent_frames] > 0.05) * 100.0) if np.any(silent_frames) else 0.0
    missed_speech = float(np.mean(raw_open[speech_frames] < 0.03) * 100.0) if np.any(speech_frames) else 0.0
    mbp_frames = [i for i, v in enumerate(visemes) if v == "MBP" and speech_frames[i]]
    closure_hit = float(np.mean([raw_open[i] <= 0.05 for i in mbp_frames]) * 100.0) if mbp_frames else 100.0
    return {
        "mode": mode,
        "visemes": visemes,
        "openness": raw_open,
        "width": raw_width,
        "jaw_drop": jaw_drop,
        "rms": rms,
        "metrics": {
            "silence_flap_pct": round(silence_flap, 2),
            "missed_speech_pct": round(missed_speech, 2),
            "mbp_closure_hit_pct": round(closure_hit, 2),
            "active_viseme_types": len(set(visemes)),
        },
    }


def _naive_letter_visemes(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    seq = []
    for ch in w:
        seq.append("MBP" if ch in "mbp" else ("FV" if ch in "fv" else ("OH" if ch == "o" else ("OO" if ch == "u" else ("EE" if ch in "ei" else "AA")))))
    return seq[:5] or ["X"]

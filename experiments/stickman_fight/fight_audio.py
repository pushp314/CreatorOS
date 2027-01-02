"""100% Original 48 kHz Stereo Martial-Arts Score & Frame-Synced Fight SFX (`fight_audio.py`).

Pure NumPy DSP — zero external copyrighted loops, zero API calls.
Events match `render_fight.py`'s exact 15.0s choreography timeline frame-for-frame!
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from creatoros.config import AUDIO_SAMPLE_RATE

# Exact choreography timestamps (shared single source of truth with render_fight.py!)
FIGHT_DUR_S = 15.0
SFX_EVENTS = [
    # (time_s, kind, gain)
    (0.45, "ignite", 0.55),       # Cyan eyes flare
    (1.45, "dash", 0.72),         # Opening sprint dash
    (2.35, "hit_heavy", 0.90),    # Flying kick blocked! (hit-stop #1)
    (2.50, "clang", 0.65),        # Sparks ring
    (3.18, "slash", 0.80),        # Crimson counter slash
    (3.65, "dash", 0.58),         # Cyan flip dodge
    (4.35, "clash", 0.72),        # Rapid flurry hit 1
    (4.70, "slash", 0.65),        # Flurry hit 2
    (5.05, "clash", 0.78),        # Flurry hit 3
    (5.40, "hit_light", 0.75),    # Flurry hit 4
    (5.78, "clang", 0.82),        # Flurry hit 5
    (6.18, "clash", 0.85),        # Flurry hit 6
    (6.95, "hit_heavy", 0.95),    # Heavy uppercut kick launches Cyan!
    (8.18, "slam", 1.00),         # Ground slam shockwave boom!
    (8.85, "charge", 0.80),       # Dual energy charge riser (1.2s)
    (10.05, "dash", 0.92),        # Final head-on blitz
    (10.55, "ultimate", 1.00),    # MASSIVE mid-air clash + 4-frame B&W impact!
    (11.35, "skid", 0.68),        # Dual dust skid separation
    (12.90, "title_hit", 0.85),   # Title sting taiko boom
]


def _add(buf_l: np.ndarray, buf_r: np.ndarray, t_s: float, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
    sr = AUDIO_SAMPLE_RATE
    idx = int(round(t_s * sr))
    if idx >= buf_l.size or idx + sig.size <= 0:
        return
    s0 = max(0, -idx)
    d0 = max(0, idx)
    ln = min(sig.size - s0, buf_l.size - d0)
    gl = gain * math.sqrt(0.5 * (1.0 - max(-1.0, min(1.0, pan))))
    gr = gain * math.sqrt(0.5 * (1.0 + max(-1.0, min(1.0, pan))))
    buf_l[d0 : d0 + ln] += sig[s0 : s0 + ln] * gl
    buf_r[d0 : d0 + ln] += sig[s0 : s0 + ln] * gr


def _synth_taiko(sr: int, f0: float = 95.0, dur: float = 0.36) -> np.ndarray:
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    freq = f0 * (1.0 + 1.35 * np.exp(-t * 28.0))
    phase = 2.0 * math.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * 10.5)
    skin = np.random.default_rng(11).normal(0.0, 0.25, t.size).astype(np.float32) * np.exp(-t * 48.0)
    return (body * 0.85 + skin * 0.35).astype(np.float32)


def _synth_sfx(kind: str, rng: np.random.Generator, sr: int) -> np.ndarray:
    if kind == "ignite":
        t = np.arange(int(0.45 * sr), dtype=np.float32) / sr
        return (np.sin(2 * math.pi * (280 + 920 * t) * t) * 0.35 * np.exp(-t * 6.5) + rng.normal(0, 0.12, t.size) * np.exp(-t * 14)).astype(np.float32)
    if kind == "dash":
        t = np.arange(int(0.28 * sr), dtype=np.float32) / sr
        n = rng.normal(0, 0.5, t.size).astype(np.float32)
        env = np.maximum(0.0, np.sin(math.pi * (t / t[-1]))) ** 1.3
        # Simple moving average wind sweep
        k = np.ones(14, dtype=np.float32) / 14.0
        return (np.convolve(n, k, mode="same") * env * 1.4).astype(np.float32)
    if kind == "slash":
        t = np.arange(int(0.22 * sr), dtype=np.float32) / sr
        n = rng.normal(0, 0.48, t.size).astype(np.float32)
        k = np.ones(6, dtype=np.float32) / 6.0
        wh = np.convolve(n, k, mode="same") * np.exp(-t * 16.0)
        ring = np.sin(2 * math.pi * (2600 - 4200 * t) * t) * 0.22 * np.exp(-t * 22.0)
        return (wh * 1.15 + ring).astype(np.float32)
    if kind in ("hit_light", "hit_heavy"):
        dur = 0.20 if kind == "hit_light" else 0.34
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        punch_f = 150.0 if kind == "hit_light" else 112.0
        ph = 2 * math.pi * np.cumsum(punch_f * (1 + 2.4 * np.exp(-t * 42))) / sr
        th = np.sin(ph) * np.exp(-t * 18) * (0.75 if kind == "hit_light" else 1.15)
        snap = rng.normal(0, 0.45, t.size).astype(np.float32) * np.exp(-t * 65)
        return (th + snap).astype(np.float32)
    if kind in ("clang", "clash"):
        t = np.arange(int(0.42 * sr), dtype=np.float32) / sr
        ratios = (1.0, 1.47, 2.31, 3.18, 4.4)
        base = 1180.0 if kind == "clang" else 940.0
        sig = sum(np.sin(2 * math.pi * base * r * t) * np.exp(-t * (9 + i * 4)) / (i + 1.0) for i, r in enumerate(ratios))
        crack = rng.normal(0, 0.35, t.size).astype(np.float32) * np.exp(-t * 58)
        return (sig * 0.42 + crack * 0.7).astype(np.float32)
    if kind == "slam":
        t = np.arange(int(0.85 * sr), dtype=np.float32) / sr
        ph = 2 * math.pi * np.cumsum(42 + 125 * np.exp(-t * 18)) / sr
        boom = np.sin(ph) * np.exp(-t * 4.5) * 1.1
        debris = rng.normal(0, 0.52, t.size).astype(np.float32) * np.exp(-t * 9.5)
        k = np.ones(10, dtype=np.float32) / 10.0
        return (boom + np.convolve(debris, k, mode="same") * 0.85).astype(np.float32)
    if kind == "charge":
        t = np.arange(int(1.25 * sr), dtype=np.float32) / sr
        f = 90.0 * (2.0 ** (t * 2.4))
        ph = 2 * math.pi * np.cumsum(f) / sr
        riser = (np.sin(ph) * 0.4 + np.sin(ph * 1.5) * 0.22) * (t / t[-1]) ** 1.6
        shimmer = rng.normal(0, 0.14, t.size).astype(np.float32) * (t / t[-1]) ** 2.0
        return (riser + shimmer).astype(np.float32)
    if kind == "ultimate":
        t = np.arange(int(1.35 * sr), dtype=np.float32) / sr
        ph = 2 * math.pi * np.cumsum(38 + 210 * np.exp(-t * 12)) / sr
        sub = np.sin(ph) * np.exp(-t * 2.8) * 1.15
        ring = sum(np.sin(2 * math.pi * (880 * r) * t) * np.exp(-t * (5 + i * 2.5)) * 0.28 for i, r in enumerate((1.0, 1.5, 2.71, 3.9)))
        blast = rng.normal(0, 0.6, t.size).astype(np.float32) * np.exp(-t * 6.0)
        return (sub + ring + blast * 0.75).astype(np.float32)
    if kind == "skid":
        t = np.arange(int(0.55 * sr), dtype=np.float32) / sr
        n = rng.normal(0, 0.35, t.size).astype(np.float32)
        env = np.exp(-t * 4.2) * np.minimum(1.0, t / 0.04)
        k = np.ones(18, dtype=np.float32) / 18.0
        return (np.convolve(n, k, mode="same") * env * 1.2).astype(np.float32)
    # title_hit
    t = np.arange(int(1.6 * sr), dtype=np.float32) / sr
    ph = 2 * math.pi * np.cumsum(46 + 90 * np.exp(-t * 15)) / sr
    return (np.sin(ph) * np.exp(-t * 2.2) * 0.95 + np.sin(2 * math.pi * 220 * t) * np.exp(-t * 3.5) * 0.18).astype(np.float32)


def build_fight_audio(out_wav: Path, out_m4a: Path) -> None:
    import subprocess
    from creatoros.config import resolve_ffmpeg

    sr = AUDIO_SAMPLE_RATE
    n = int(round(FIGHT_DUR_S * sr))
    bl = np.zeros(n, dtype=np.float32)
    br = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(2027)

    # 1. Atmospheric wind + low tension drone bed
    t_all = np.arange(n, dtype=np.float32) / sr
    wind = np.convolve(rng.normal(0, 0.05, n).astype(np.float32), np.ones(28, dtype=np.float32) / 28.0, mode="same")
    drone = (np.sin(2 * math.pi * 55.0 * t_all) * 0.07 + np.sin(2 * math.pi * 82.4 * t_all) * 0.035) * (0.65 + 0.35 * np.sin(2 * math.pi * 0.35 * t_all))
    bl += wind * 0.9 + drone
    br += wind * 1.1 + drone

    # 2. Driving 142 BPM taiko battle pulse during active combat (1.4s -> 10.45s, hard cut on hit-stop!)
    beat = 60.0 / 142.0
    tk_big = _synth_taiko(sr, 78.0, 0.42)
    tk_sm = _synth_taiko(sr, 132.0, 0.22)
    cur = 1.45
    step = 0
    while cur < 10.35:
        if step % 4 == 0:
            _add(bl, br, cur, tk_big, pan=-0.12 if step % 8 == 0 else 0.12, gain=0.45)
        elif step % 2 == 1:
            _add(bl, br, cur, tk_sm, pan=0.25 if step % 4 == 1 else -0.25, gain=0.25)
        cur += beat * 0.5
        step += 1

    # 3. Frame-synced martial-arts & energy SFX events!
    for i, (ts, kind, gain) in enumerate(SFX_EVENTS):
        sig = _synth_sfx(kind, rng, sr)
        pan = -0.35 if (i % 2 == 0 and kind in ("dash", "slash", "hit_light")) else (0.35 if kind in ("dash", "slash", "hit_light") else 0.0)
        _add(bl, br, ts, sig, pan=pan, gain=gain * 0.85)

    # Tiny silence punch right before ultimate clash (dramatic anticipation!)
    s0, s1 = int(10.38 * sr), int(10.52 * sr)
    bl[s0:s1] *= 0.12
    br[s0:s1] *= 0.12

    stereo = np.stack([np.clip(bl, -0.98, 0.98), np.clip(br, -0.98, 0.98)], axis=1)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")

    # EBU R128 mastering (`-14.6 LUFS`, true peak `<= -2.0 dBTP` via alimiter=0.76!)
    subprocess.run([
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(out_wav),
        "-af", "loudnorm=I=-14.6:TP=-2.0:LRA=11,alimiter=limit=0.76:level=disabled",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(sr), str(out_m4a),
    ], check=True, timeout=60)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "audio"
    build_fight_audio(base / "fight_raw.wav", base / "fight_master.m4a")
    print("[fight-audio] DONE ->", base / "fight_master.m4a")

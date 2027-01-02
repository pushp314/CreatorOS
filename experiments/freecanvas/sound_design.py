"""Original Dark-Fantasy Anime Score & Foley Engine (`sound_design.py`) — 100% NumPy DSP, zero copyrighted samples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def _bell_gong(sr: int, dur_s: float = 5.2, base_hz: float = 110.0, amp: float = 0.85) -> np.ndarray:
    """Inharmonic bronze temple/clocktower bell via FM + modal partials (1, 2.0, 2.76, 4.07, 5.4)."""
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    # Sharp bronze strike transient
    strike = np.exp(-t * 48.0) * np.sin(2.0 * np.pi * (base_hz * 6.2) * t) * 0.45
    partials = [
        (1.00, 1.00, 0.55),
        (2.00, 0.62, 0.85),
        (2.76, 0.42, 1.35),
        (4.07, 0.25, 2.10),
        (5.40, 0.16, 2.90),
    ]
    sig = strike.copy()
    for ratio, weight, decay in partials:
        mod = 0.015 * np.exp(-t * 3.0) * np.sin(2.0 * np.pi * (base_hz * 0.5 * ratio) * t)
        sig += weight * np.exp(-t * decay) * np.sin(2.0 * np.pi * (base_hz * ratio) * t + mod * 8.0)
    # Subtle beating partial for haunting shimmer
    sig += 0.35 * np.exp(-t * 0.65) * np.sin(2.0 * np.pi * (base_hz + 1.15) * t)
    pk = float(np.max(np.abs(sig))) or 1.0
    return (sig / pk * amp).astype(np.float32)


def _sub_drop(sr: int, dur_s: float = 1.6, f0: float = 135.0, f1: float = 28.0, amp: float = 0.8) -> np.ndarray:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    freq = f0 * ((f1 / f0) ** (t / dur_s))
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-t * 1.9) * np.minimum(1.0, t / 0.015)
    return (np.sin(phase) * env * amp).astype(np.float32)


def _heartbeat(sr: int, amp: float = 0.85) -> np.ndarray:
    n = int(sr * 0.55)
    t = np.arange(n, dtype=np.float32) / sr
    lub = np.sin(2.0 * np.pi * 54.0 * t) * np.exp(-t * 15.0) * np.minimum(1.0, t / 0.006)
    t2 = np.maximum(0.0, t - 0.19)
    dub = np.where(t >= 0.19, np.sin(2.0 * np.pi * 46.0 * t2) * np.exp(-t2 * 18.0) * 0.72, 0.0)
    return ((lub + dub) * amp).astype(np.float32)


def _slash_sfx(sr: int, rng: np.random.Generator, amp: float = 0.72) -> np.ndarray:
    """Crisp metallic umbrella-blade slash + resonant ring."""
    n = int(sr * 0.55)
    t = np.arange(n, dtype=np.float32) / sr
    noise = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(noise)
    freqs = np.linspace(0.0, sr / 2.0, len(spec), dtype=np.float32)
    bp = np.exp(-((freqs - 2800.0) / 1400.0) ** 2)
    whoosh = np.fft.irfft(spec * bp, n=n).astype(np.float32)
    env = np.exp(-((t - 0.09) / 0.065) ** 2)
    ring = 0.35 * np.exp(-t * 9.5) * (np.sin(2.0 * np.pi * 1760.0 * t) + 0.6 * np.sin(2.0 * np.pi * 2480.0 * t))
    sig = whoosh * env * 2.2 + ring
    pk = float(np.max(np.abs(sig))) or 1.0
    return (sig / pk * amp).astype(np.float32)


def _shatter_sfx(sr: int, rng: np.random.Generator, amp: float = 0.55) -> np.ndarray:
    n = int(sr * 1.1)
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.zeros(n, dtype=np.float32)
    for _ in range(18):
        delay = int(rng.uniform(0.0, 0.35) * sr)
        f = float(rng.uniform(1900.0, 6200.0))
        ln = n - delay
        tt = np.arange(ln, dtype=np.float32) / sr
        sig[delay:] += rng.uniform(0.15, 0.45) * np.exp(-tt * rng.uniform(8.0, 22.0)) * np.sin(2.0 * np.pi * f * tt)
    pk = float(np.max(np.abs(sig))) or 1.0
    return (sig / pk * amp).astype(np.float32)


def _koto_pluck(sr: int, freq: float, dur_s: float = 1.4, amp: float = 0.28) -> np.ndarray:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    s = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.48 * np.sin(2.0 * np.pi * freq * 2.0 * t) * np.exp(-t * 4.0)
        + 0.24 * np.sin(2.0 * np.pi * freq * 3.0 * t) * np.exp(-t * 7.5)
    )
    env = np.exp(-t * 2.9) * np.minimum(1.0, t / 0.005)
    return (s * env * amp).astype(np.float32)


def _add(buf: np.ndarray, t_s: float, clip: np.ndarray, pan: float = 0.0, sr: int = 48_000) -> None:
    i0 = max(0, int(round(t_s * sr)))
    if i0 >= len(buf):
        return
    ln = min(len(clip), len(buf) - i0)
    gl = float(np.cos((pan + 1.0) * np.pi / 4.0))
    gr = float(np.sin((pan + 1.0) * np.pi / 4.0))
    buf[i0 : i0 + ln, 0] += clip[:ln] * gl
    buf[i0 : i0 + ln, 1] += clip[:ln] * gr


def _place_rain(buf: np.ndarray, t0_s: float, t1_s: float, sr: int, rng: np.random.Generator, amp: float = 0.16) -> None:
    i0, i1 = max(0, int(t0_s * sr)), min(len(buf), int(t1_s * sr))
    n = i1 - i0
    if n <= 0:
        return
    for ch in (0, 1):
        nz = rng.standard_normal(n).astype(np.float32)
        sp = np.fft.rfft(nz)
        freqs = np.linspace(0.0, sr / 2.0, len(sp), dtype=np.float32)
        mask = (1.0 / (1.0 + (700.0 / np.maximum(freqs, 1.0)) ** 2)) * (1.0 / (1.0 + (freqs / 5200.0) ** 2))
        rain = np.fft.irfft(sp * mask, n=n).astype(np.float32)
        fade = min(int(0.08 * sr), n // 4)
        if fade > 0:
            rain[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            rain[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        pk = float(np.max(np.abs(rain))) or 1.0
        buf[i0:i1, ch] += (rain / pk) * amp


def apply_echo_reverb(wav: np.ndarray, sr: int) -> np.ndarray:
    """Haunting ghostly cave/bell reverb + slight pitch-darkening warmth for the Bell Echo spirit."""
    # Downward slight eerie double-layer (octave-fifth subtle blend via resampled copy)
    out = wav.astype(np.float32).copy()
    # Multi-tap decaying cathedral echoes
    taps = [(0.11, 0.36), (0.23, 0.28), (0.41, 0.22), (0.64, 0.16), (0.93, 0.11)]
    tail_pad = int(sr * 1.1)
    padded = np.zeros(len(out) + tail_pad, dtype=np.float32)
    padded[: len(out)] = out
    for dt_s, g in taps:
        d = int(dt_s * sr)
        padded[d : d + len(out)] += out * g
    # Subtle low-pitch ghost double (0.86x rate, quiet bed)
    idx = np.linspace(0, len(out) - 1, int(len(out) / 0.86))
    ghost = np.interp(idx, np.arange(len(out)), out).astype(np.float32)
    ln = min(len(padded), len(ghost))
    padded[:ln] += ghost[:ln] * 0.24
    pk = float(np.max(np.abs(padded))) or 1.0
    return (padded / pk * 0.80).astype(np.float32)


def generate_score_and_sfx(
    out_wav: Path,
    duration_s: float,
    cues: dict,
    *,
    sr: int = 48_000,
    seed: int = 303,
) -> Path:
    """Generate full 48 kHz stereo dark-fantasy anime score + time-stop/slash/heartbeat SFX."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sr)))
    buf = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr

    t_bell1 = float(cues.get("bell_freeze_s", 1.85))
    t_land = float(cues.get("dev_land_s", 18.2))
    t_slash = float(cues.get("slash_s", 31.8))
    t_surge = float(cues.get("surge_s", 52.0))
    t_hb = float(cues.get("cliff_silence_s", 60.5))
    t_end_bell = float(cues.get("title_bell_s", max(1.0, duration_s - 4.8)))

    # 1. Rain bed: pours at opening, HARD CUT at time-stop bell, faint eerie return in Act III!
    _place_rain(buf, 0.0, t_bell1 + 0.05, sr, rng, amp=0.22)
    _place_rain(buf, t_surge, t_hb - 0.15, sr, rng, amp=0.14)

    # 2. Dark atmospheric drone (D1 + A1 + subtle tritone Ab1 tension during surge!)
    drone = (
        0.16 * np.sin(2.0 * np.pi * 36.71 * t)
        + 0.10 * np.sin(2.0 * np.pi * 55.00 * t) * (0.7 + 0.3 * np.sin(2.0 * np.pi * 0.11 * t))
        + 0.05 * np.sin(2.0 * np.pi * 51.91 * t) * np.clip((t - t_surge + 8.0) / 14.0, 0.0, 1.0)
    )
    # Mute drone during dead cliffhanger silence (except heartbeat!)
    sil_mask = np.where((t >= t_hb) & (t < t_end_bell - 1.1), 0.12, 1.0).astype(np.float32)
    buf[:, 0] += drone * sil_mask * 0.72
    buf[:, 1] += drone * sil_mask * 0.72

    # 3. Haunting D-minor Japanese/Himalayan pentatonic koto motif (D3, Eb3, G3, A3, C4, D4)
    scale = [146.83, 155.56, 196.00, 220.00, 261.63, 293.66]
    motif_t = 4.2
    idx_m = 0
    pattern = [0, 3, 2, 4, 3, 1, 0, 5, 3, 2]
    while motif_t < t_hb - 0.8:
        note = scale[pattern[idx_m % len(pattern)]]
        pl = _koto_pluck(sr, note, dur_s=1.35, amp=0.19 if motif_t < t_slash - 2.0 else 0.23)
        _add(buf, motif_t, pl, pan=-0.35 if idx_m % 2 == 0 else 0.35, sr=sr)
        motif_t += 0.88 if motif_t < t_slash - 2.0 else 0.44
        idx_m += 1

    # 4. Driving taiko pulse during action sequence (Dev lands -> surge -> cliffhanger silence)
    beat_t = t_land
    bi = 0
    while beat_t < t_hb - 0.5:
        hz = 58.0 if bi % 4 == 0 else 72.0
        amp = 0.48 if bi % 4 == 0 else 0.24
        tk = _sub_drop(sr, 0.32, hz * 1.45, hz * 0.72, amp=amp)
        _add(buf, beat_t, tk, pan=-0.12 if bi % 2 == 0 else 0.12, sr=sr)
        beat_t += 0.441 if beat_t >= t_slash - 1.5 else 0.882  # ~136 BPM in clash!
        bi += 1

    # 5. Signature Hero SFX!
    _add(buf, t_bell1, _bell_gong(sr, 5.6, 110.0, amp=0.88), pan=0.0, sr=sr)
    _add(buf, t_bell1 + 0.04, _sub_drop(sr, 1.85, 140.0, 26.0, amp=0.78), pan=0.0, sr=sr)
    _add(buf, t_land, _sub_drop(sr, 0.85, 120.0, 32.0, amp=0.72), pan=0.15, sr=sr)
    _add(buf, t_slash - 0.1, _slash_sfx(sr, rng, amp=0.80), pan=0.18, sr=sr)
    _add(buf, t_slash + 0.35, _shatter_sfx(sr, rng, amp=0.52), pan=-0.20, sr=sr)
    _add(buf, t_slash + 1.4, _slash_sfx(sr, rng, amp=0.68), pan=-0.16, sr=sr)
    _add(buf, t_surge, _bell_gong(sr, 4.8, 82.4, amp=0.74), pan=0.0, sr=sr)
    _add(buf, t_surge + 0.15, _shatter_sfx(sr, rng, amp=0.60), pan=0.1, sr=sr)

    # 6. Cliffhanger: dead drop -> double heartbeat -> rising screech -> GIGANTIC title bell!
    _add(buf, t_hb + 0.35, _heartbeat(sr, amp=0.92), pan=0.0, sr=sr)
    _add(buf, t_hb + 1.35, _heartbeat(sr, amp=0.96), pan=0.0, sr=sr)
    rise_i0 = max(0, int((t_end_bell - 2.6) * sr))
    rise_i1 = min(n, int(t_end_bell * sr))
    if rise_i1 > rise_i0:
        rt = np.linspace(0.0, 1.0, rise_i1 - rise_i0, dtype=np.float32)
        screech = (np.sin(2.0 * np.pi * np.cumsum(380.0 + 780.0 * (rt ** 2)) / sr) * (rt ** 2.2) * 0.24)
        buf[rise_i0:rise_i1, 0] += screech
        buf[rise_i0:rise_i1, 1] += screech * 0.96
    _add(buf, t_end_bell, _bell_gong(sr, 4.8, 73.42, amp=0.95), pan=0.0, sr=sr)
    _add(buf, t_end_bell + 0.02, _sub_drop(sr, 2.2, 130.0, 24.0, amp=0.85), pan=0.0, sr=sr)

    # Smooth tail fade-out
    fade = min(int(0.8 * sr), n // 6)
    if fade > 0:
        env = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        buf[-fade:] *= env
    pk = float(np.max(np.abs(buf))) or 1.0
    buf = (buf / pk) * 0.88
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), buf, sr, subtype="PCM_16")
    return out_wav

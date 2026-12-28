"""Synthesize original, 100% copyright-safe horror ambient drone & tension SFX (NumPy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def _lowpass_one_pole(x: np.ndarray, alpha: float) -> np.ndarray:
    """Fast vectorized-ish smoothing via FFT low-pass so pure NumPy runs in <0.2s."""
    # Convert alpha to approximate cutoff frequency ratio and apply gentle spectral rolloff
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.linspace(0.0, 1.0, len(spec), dtype=np.float32)
    cutoff = max(0.002, min(0.5, alpha * 0.25))
    mask = 1.0 / (1.0 + (freqs / cutoff) ** 4)
    return np.fft.irfft(spec * mask, n=n).astype(np.float32)


def generate_horror_bed(
    out_path: Path,
    duration_s: float,
    twist_time_s: float,
    sample_rate: int = 48_000,
    seed: int = 314,
) -> Path:
    """Create a dark cinematic stereo horror underscore with heartbeat & twist sting."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate

    # 1. Sub-bass dark drone (slightly detuned D1 / A1 / Eb2 tritone tension)
    lfo1 = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.09 * t)
    lfo2 = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.053 * t + 1.1)
    sub = (
        0.34 * np.sin(2.0 * np.pi * 36.71 * t)
        + 0.24 * np.sin(2.0 * np.pi * 37.35 * t)  # unsettling beating
        + 0.16 * np.sin(2.0 * np.pi * 55.00 * t) * lfo1
        + 0.08 * np.sin(2.0 * np.pi * 77.78 * t) * lfo2  # eerie tritone shimmer
    )

    # 2. High glassy metallic bow drone slowly rising toward the twist
    rise = np.clip(t / max(twist_time_s, 1.0), 0.0, 1.0) ** 1.6
    shimmer_l = 0.035 * rise * np.sin(2.0 * np.pi * (440.0 + 18.0 * rise) * t + 0.3 * np.sin(2.0 * np.pi * 0.4 * t))
    shimmer_r = 0.035 * rise * np.sin(2.0 * np.pi * (444.2 + 19.5 * rise) * t + 0.3 * np.sin(2.0 * np.pi * 0.45 * t))

    # 3. Filtered cold room-tone wind bed (stereo decorrelated)
    wind_l = _lowpass_one_pole(rng.standard_normal(n).astype(np.float32), alpha=0.04)
    wind_r = _lowpass_one_pole(rng.standard_normal(n).astype(np.float32), alpha=0.04)
    wind_l = wind_l / (np.max(np.abs(wind_l)) + 1e-6) * 0.16 * (0.65 + 0.35 * lfo2)
    wind_r = wind_r / (np.max(np.abs(wind_r)) + 1e-6) * 0.16 * (0.65 + 0.35 * lfo1)

    # 4. Distant slow heartbeat pulse in the middle suspense section (10s .. twist_time)
    pulse = np.zeros(n, dtype=np.float32)
    beat_t = 9.0
    while beat_t < twist_time_s - 0.8:
        progress = np.clip((beat_t - 9.0) / max(twist_time_s - 9.8, 1.0), 0.0, 1.0)
        amp = 0.18 + 0.24 * progress
        for offset, freq, gain in ((0.0, 52.0, 1.0), (0.21, 44.0, 0.72)):
            idx = int((beat_t + offset) * sample_rate)
            blen = int(0.18 * sample_rate)
            if idx + blen < n:
                bt = np.arange(blen, dtype=np.float32) / sample_rate
                env = np.exp(-bt * 24.0) * np.sin(np.pi * np.clip(bt / 0.02, 0.0, 1.0) * 0.5)
                pulse[idx : idx + blen] += amp * gain * env * np.sin(2.0 * np.pi * freq * bt)
        # Heartbeat gradually accelerates from 56 BPM to 84 BPM
        beat_t += 1.07 - 0.35 * progress

    # 5. Tension drop right before the twist, then deep cinematic sub-hit sting
    sting = np.zeros(n, dtype=np.float32)
    pre_drop_start = max(0, int((twist_time_s - 1.1) * sample_rate))
    pre_drop_end = min(n, int(twist_time_s * sample_rate))
    drop_env = np.ones(n, dtype=np.float32)
    if pre_drop_end > pre_drop_start:
        drop_env[pre_drop_start:pre_drop_end] = np.linspace(1.0, 0.12, pre_drop_end - pre_drop_start, dtype=np.float32)
    # After sting peak, settle back to cold silence/drone tail
    hit_idx = min(n - 1, int(twist_time_s * sample_rate))
    hit_len = min(n - hit_idx, int(2.6 * sample_rate))
    if hit_len > 0:
        ht = np.arange(hit_len, dtype=np.float32) / sample_rate
        hit_env = np.exp(-ht * 1.9) * np.minimum(1.0, ht / 0.015)
        freq_sweep = 98.0 * np.exp(-ht * 2.2) + 32.0
        phase = 2.0 * np.pi * np.cumsum(freq_sweep) / sample_rate
        boom = 0.55 * hit_env * np.sin(phase)
        metallic = 0.12 * np.exp(-ht * 3.1) * (
            np.sin(2.0 * np.pi * 622.25 * ht) + 0.6 * np.sin(2.0 * np.pi * 880.0 * ht)
        )
        sting[hit_idx : hit_idx + hit_len] = boom + metallic

    # Master fade-in / fade-out
    master_env = np.ones(n, dtype=np.float32)
    fi = min(int(1.2 * sample_rate), n // 4)
    fo = min(int(2.2 * sample_rate), n // 4)
    master_env[:fi] = np.linspace(0.0, 1.0, fi, dtype=np.float32)
    master_env[-fo:] = np.linspace(1.0, 0.0, fo, dtype=np.float32)

    left = ((sub * drop_env) + shimmer_l * drop_env + wind_l + pulse * drop_env + sting) * master_env
    right = ((sub * drop_env) + shimmer_r * drop_env + wind_r + pulse * drop_env + sting) * master_env
    stereo = np.stack([left, right], axis=1)

    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-4:
        stereo = stereo / peak * 0.65

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo.astype(np.float32), sample_rate, subtype="PCM_16")
    return out_path

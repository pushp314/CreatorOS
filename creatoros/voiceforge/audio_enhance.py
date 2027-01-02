"""VF-07: Reusable local audio enhancement & EBU R128 mastering chain.

Always preserves the raw unmastered WAV untouched alongside the mastered output.
Default targets: -14.5 to -15.5 LUFS integrated loudness, true peak <= -1.0 dBTP,
gentle HPF (75 Hz) + subtle speech-clarity EQ (+1.2 dB @ 3.2 kHz), optional de-ess,
silence trim, fades, ducked stereo BGM bed, and two-pass `loudnorm` + `alimiter`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from creatoros.config import resolve_ffmpeg


@dataclass(frozen=True)
class MasteringConfig:
    target_lufs: float = -14.8
    target_tp_db: float = -2.0
    limiter_ceiling: float = 0.76  # ~ -2.4 dBFS headroom so AAC encoding never spikes > -1 dBTP
    sample_rate: int = 48_000
    highpass_hz: float = 75.0
    presence_gain_db: float = 1.2
    presence_freq_hz: float = 3200.0
    gentle_deess: bool = True
    bgm_gain: float = 0.11  # ~ -19 dB relative bed under dialogue
    fade_in_s: float = 0.08
    fade_out_s: float = 0.25
    bitrate_aac: str = "192k"


def trim_edge_silence(wav: np.ndarray, sr: int, thresh_db: float = -48.0, pad_ms: float = 40.0) -> np.ndarray:
    """Trim leading/trailing silence gently while keeping breath padding intact."""
    if wav.size == 0:
        return wav
    mono = np.mean(np.abs(wav), axis=1) if wav.ndim == 2 else np.abs(wav)
    thresh = 10.0 ** (thresh_db / 20.0)
    idx = np.where(mono > thresh)[0]
    if idx.size == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    i0 = max(0, int(idx[0]) - pad)
    i1 = min(len(wav), int(idx[-1]) + pad)
    return wav[i0:i1]


def build_clean_lab_room_bed(
    out_wav: Path,
    duration_s: float,
    sample_rate: int = 48_000,
    seed: int = 505,
) -> Path:
    """Synthesize a calm, subtle, 100% original stereo ambient pad + light lab room tone (no copyrights)."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    # Warm low major-9th hum pad (F2, C3, G3) very softly modulated
    mod_l = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.08 * t)
    mod_r = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.08 * t + 0.6)
    pad_l = (0.36 * np.sin(2.0 * np.pi * 87.31 * t) + 0.26 * np.sin(2.0 * np.pi * 130.81 * t) + 0.14 * np.sin(2.0 * np.pi * 196.00 * t)) * mod_l
    pad_r = (0.36 * np.sin(2.0 * np.pi * 87.31 * t + 0.12) + 0.26 * np.sin(2.0 * np.pi * 130.81 * t + 0.2) + 0.14 * np.sin(2.0 * np.pi * 196.50 * t)) * mod_r
    # Very gentle low-passed air tone (prevents dead digital vacuum between turns)
    air = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(air)
    freqs = np.linspace(0.0, sample_rate / 2.0, len(spec), dtype=np.float32)
    air_lp = np.fft.irfft(spec * (1.0 / (1.0 + (freqs / 420.0) ** 3)), n=n).astype(np.float32)
    stereo = np.stack([pad_l * 0.22 + air_lp * 0.04, pad_r * 0.22 + air_lp * 0.04], axis=1)
    # Smooth 0.5s fade in/out
    fade = min(int(sample_rate * 0.5), n // 4)
    if fade > 0:
        env = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        stereo[:fade] *= env
        stereo[-fade:] *= env[::-1]
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    stereo = stereo * (0.45 / max(peak, 1e-4))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    sf.write(str(out_wav), stereo, sample_rate, subtype="PCM_16")
    return out_wav


def mix_turns_to_raw_wav(
    scheduled_turns: List[dict],
    total_duration_s: float,
    out_raw_wav: Path,
    *,
    sample_rate: int = 48_000,
    sfx_events: Optional[List[Tuple[float, np.ndarray]]] = None,
) -> Path:
    """Assemble dialogue turn WAVs onto one stereo PCM canvas (preserves clean raw mix before mastering!)."""
    import soundfile as sf
    n_total = max(1, int(round(total_duration_s * sample_rate)))
    canvas = np.zeros((n_total, 2), dtype=np.float32)
    for tr in scheduled_turns:
        wp = tr.get("wav_path")
        if not wp or not Path(wp).is_file():
            continue
        data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
        mono = data.mean(axis=1) if data.ndim == 2 else data
        if sr != sample_rate:
            new_n = max(1, int(round(len(mono) * sample_rate / sr)))
            mono = np.interp(np.linspace(0, len(mono) - 1, new_n), np.arange(len(mono)), mono).astype(np.float32)
        pan = float(tr.get("pan", 0.0))  # gentle stereo placement (-0.18 left, +0.18 right)
        gl = float(np.cos((pan + 1.0) * np.pi / 4.0))
        gr = float(np.sin((pan + 1.0) * np.pi / 4.0))
        i0 = max(0, int(round(float(tr["start_s"]) * sample_rate)))
        i1 = min(n_total, i0 + len(mono))
        if i1 > i0:
            seg = mono[: i1 - i0]
            canvas[i0:i1, 0] += seg * gl
            canvas[i0:i1, 1] += seg * gr
    if sfx_events:
        for t0, sfx in sfx_events:
            i0 = max(0, int(round(t0 * sample_rate)))
            arr = sfx if sfx.ndim == 2 else np.stack([sfx, sfx], axis=1)
            i1 = min(n_total, i0 + len(arr))
            if i1 > i0:
                canvas[i0:i1] += arr[: i1 - i0].astype(np.float32)
    out_raw_wav.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    sf.write(str(out_raw_wav), np.clip(canvas, -0.99, 0.99), sample_rate, subtype="PCM_16")
    return out_raw_wav


def measure_loudness(audio_path: Path) -> Dict[str, Optional[float]]:
    """Measure integrated LUFS, LRA, and true peak (dBTP) using ffmpeg loudnorm JSON readout."""
    ffmpeg = resolve_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-i", str(audio_path),
        "-af", "loudnorm=I=-14.8:TP=-2.0:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, flags=re.S)
    if not m:
        return {"integrated_lufs": None, "true_peak_dbtp": None, "lra": None}
    js = json.loads(m.group(0))
    def _f(k: str) -> Optional[float]:
        try:
            v = float(js[k])
            return None if not np.isfinite(v) else round(v, 2)
        except Exception:
            return None
    return {
        "integrated_lufs": _f("input_i"),
        "true_peak_dbtp": _f("input_tp"),
        "lra": _f("input_lra"),
    }


def master_audio(
    raw_voice_wav: Path,
    out_audio_path: Path,
    *,
    bgm_wav: Optional[Path] = None,
    config: Optional[MasteringConfig] = None,
) -> dict:
    """Apply clean voice chain + optional ducked BGM + two-pass EBU R128 loudnorm + true-peak limiter.

    Writes WAV (`.wav`) or AAC (`.m4a`) depending on `out_audio_path.suffix`.
    NEVER overwrites `raw_voice_wav`!
    """
    cfg = config or MasteringConfig()
    if raw_voice_wav.resolve() == out_audio_path.resolve():
        raise ValueError("Refusing to overwrite raw_voice_wav with mastered output")
    ffmpeg = resolve_ffmpeg()
    out_audio_path.parent.mkdir(parents=True, exist_ok=True)
    voice_chain = [
        f"highpass=f={cfg.highpass_hz}",
        f"equalizer=f={cfg.presence_freq_hz}:t=q:w=1.4:g={cfg.presence_gain_db}",
    ]
    if cfg.gentle_deess:
        voice_chain.append("equalizer=f=6800:t=q:w=3.0:g=-2.0")
    voice_chain.append("acompressor=threshold=-20dB:ratio=2.4:attack=12:release=140:makeup=1.0")
    v_str = ",".join(voice_chain)

    # Pass 1: mix voice (+ optional softly ducked BGM) to temp linear wav and measure loudnorm stats
    tmp_mix = out_audio_path.with_suffix(".pre_norm.wav")
    if bgm_wav and bgm_wav.is_file():
        fg = (
            f"[0:a]{v_str},asplit=2[v_main][v_sc];"
            f"[1:a]volume={cfg.bgm_gain}[bgm_in];"
            f"[bgm_in][v_sc]sidechaincompress=threshold=0.04:ratio=4:attack=25:release=320[bgm_duck];"
            f"[v_main][bgm_duck]amix=inputs=2:duration=first:normalize=0[mix]"
        )
        cmd1 = [ffmpeg, "-y", "-hide_banner", "-i", str(raw_voice_wav), "-i", str(bgm_wav), "-filter_complex", fg, "-map", "[mix]", "-ar", str(cfg.sample_rate), "-ac", "2", "-c:a", "pcm_s16le", str(tmp_mix)]
    else:
        cmd1 = [ffmpeg, "-y", "-hide_banner", "-i", str(raw_voice_wav), "-af", v_str, "-ar", str(cfg.sample_rate), "-ac", "2", "-c:a", "pcm_s16le", str(tmp_mix)]
    subprocess.run(cmd1, capture_output=True, text=True, check=True, timeout=120)

    # Measure pass 1 stats
    p1 = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(tmp_mix), "-af", f"loudnorm=I={cfg.target_lufs}:TP={cfg.target_tp_db}:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True, timeout=120,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, flags=re.S)
    import soundfile as sf
    dur_s = sf.info(str(tmp_mix)).duration
    fade_out_st = max(0.0, dur_s - cfg.fade_out_s)
    if m:
        js = json.loads(m.group(0))
        ln = (
            f"loudnorm=I={cfg.target_lufs}:TP={cfg.target_tp_db}:LRA=11:linear=true:"
            f"measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
            f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:"
            f"offset={js['target_offset']}"
        )
    else:
        ln = f"loudnorm=I={cfg.target_lufs}:TP={cfg.target_tp_db}:LRA=11"
    af_final = f"{ln},alimiter=limit={cfg.limiter_ceiling}:level=disabled,afade=t=in:st=0:d={cfg.fade_in_s},afade=t=out:st={fade_out_st:.3f}:d={cfg.fade_out_s}"
    if out_audio_path.suffix.lower() == ".m4a":
        enc = ["-c:a", "aac", "-b:a", cfg.bitrate_aac]
    else:
        enc = ["-c:a", "pcm_s16le"]
    subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-i", str(tmp_mix), "-af", af_final, "-ar", str(cfg.sample_rate), "-ac", "2", *enc, str(out_audio_path)],
        capture_output=True, text=True, check=True, timeout=120,
    )
    tmp_mix.unlink(missing_ok=True)
    raw_stats = measure_loudness(raw_voice_wav)
    master_stats = measure_loudness(out_audio_path)
    return {
        "raw_audio_path": str(raw_voice_wav),
        "mastered_audio_path": str(out_audio_path),
        "duration_s": round(float(dur_s), 4),
        "raw_stats": raw_stats,
        "master_stats": master_stats,
        "config": {
            "target_lufs": cfg.target_lufs,
            "target_tp_db": cfg.target_tp_db,
            "limiter_ceiling": cfg.limiter_ceiling,
            "bgm_ducked": bool(bgm_wav and bgm_wav.is_file()),
        },
    }

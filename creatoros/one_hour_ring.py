"""One Hour on the Ring (`one-hour-ring-001`) — Original Cosmic Anime Short.

100% local Apple Silicon pipeline (ZERO Kaggle CPU/GPU, ₹0 cost).
Enforces `eco_4gb` profile (4.0 GB MLX cap, 0.75 GB cache cap, taskpolicy -b, nice -n 20,
2 CPU threads, thermal & memory-pressure cooling pauses between every single stage),
and restores Pushp's previous Eco profile cleanly when done.

Stages:
  --stage images    Generate Mira anchor + 7 consistent anime stills (flux2-klein-4b + flux2-edit)
  --stage assemble  Synthesize 3-voice Kokoro narration + Interstellar-style organ/tick score +
                    2.5D Depth-Anything-V2 parallax + optional lip-sync + Twin-Clock HUD +
                    golden dust motes + halation bloom + Whisper amber captions + 11/11 QA + packaging
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.config import (
    AUDIO_SAMPLE_RATE,
    BT709_VIDEO_FILTER,
    OUTPUT_DIR,
    ROOT_DIR,
    VoiceProfile,
    resolve_ffmpeg,
    resolve_ffprobe,
)
from creatoros.mlx_image_gen import generate_still_mlx
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.resource_guard import (
    build_eco_env,
    ffmpeg_thread_args,
    get_eco_status_payload,
    load_active_eco_profile,
    save_active_eco_profile,
    wrap_command,
)
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments

PROJECT = "one-hour-ring-001"
PROJ_DIR = OUTPUT_DIR / PROJECT
VIS_DIR = PROJ_DIR / "visuals"
AUDIO_DIR = PROJ_DIR / "audio"
CLIPS_DIR = PROJ_DIR / "clips"
MFLUX_PY = ROOT_DIR / ".venv-mflux" / "bin" / "python"
FONT_BOLD = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"
FONT_REG = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "400Regular.ttf"

WIDTH, HEIGHT, FPS = 1080, 1920, 30
GEN_W, GEN_H = 576, 1024  # Clean 9:16 multiple of 32 for low-RAM eco_4gb MLX generation

STYLE_PREFIX = (
    "Masterpiece Makoto Shinkai cinematic 2D anime film still, crisp fine ink linework, "
    "lush painterly light shafts, rich volumetric golden-amber glow and deep sapphire cosmic indigo palette, "
    "delicate floating luminous dust motes, vertical 9:16 framing, breathtaking theatrical anime art direction, "
    "no text, no letters, no numbers, no UI, no watermarks, no speech bubbles, no borders"
)

MIRA_DESC = (
    "19-year-old young woman astronaut named Mira with short messy dark-brown bob hair, warm hazel-amber eyes, "
    "wearing a dark sapphire-indigo flight jacket with brass zippers and a cozy burnt-amber knit scarf around her neck"
)

# 8 storyboard shots — warm golden cosmic anime (zero horror, 100% original!)
SHOT_SPECS: list[dict] = [
    {
        "id": "s3_mira_anchor",
        "seed": 8801,
        "use_anchor": False,
        "prompt": (
            f"{STYLE_PREFIX}. Medium portrait shot of {MIRA_DESC}, standing calmly inside a curved glass orbital "
            "observation dome looking slightly toward the viewer with a gentle determined expression. Behind the glass, "
            "a vast glowing golden accretion disk curves magnificently across deep sapphire space. Warm amber rim light "
            "traces her cheek, hair, and scarf. Clear symmetrical anime face, expressive eyes."
        ),
    },
    {
        "id": "s1_cockpit_hand",
        "seed": 8802,
        "ref_id": "s3_mira_anchor",
        "prompt": (
            f"{STYLE_PREFIX}. Close cinematic shot inside a quiet dark-indigo spaceship cockpit at dawn above a glowing golden "
            "black hole ring. Same young woman Mira wearing her dark sapphire flight jacket and burnt-amber knit scarf, "
            "seen slightly from the side reaching her gloved hand delicately toward a warm glowing amber toggle switch on "
            "the control console, golden light reflecting off her fingers and visor edge, peaceful emotional opening frame."
        ),
    },
    {
        "id": "s2_golden_ring",
        "seed": 8803,
        "use_anchor": False,
        "prompt": (
            f"{STYLE_PREFIX}. Sweeping majestic wide shot in deep sapphire outer space showing a colossal supermassive "
            "black hole surrounded by a blazing luminous golden-amber and ivory accretion disk warping starlight into a halo. "
            "A tiny sleek silver orbital relay station and solitary astronaut pod drift gracefully near the radiant curve, "
            "epic sense of scale and quiet wonder, Interstellar meets Makoto Shinkai sky."
        ),
    },
    {
        "id": "s4_mira_radio",
        "seed": 8804,
        "ref_id": "s3_mira_anchor",
        "prompt": (
            f"{STYLE_PREFIX}. Same young woman Mira from the reference image inside the dimly lit sapphire spacecraft cabin, "
            "looking softly down with amazed tender eyes at a small warm glowing amber wrist communicator illuminating her "
            "face and knit scarf from below. Tiny folded golden origami paper star taped to the window glass beside her, "
            "golden black hole horizon visible out the window."
        ),
    },
    {
        "id": "s5_earth_window",
        "seed": 8805,
        "use_anchor": False,
        "prompt": (
            f"{STYLE_PREFIX}. Cozy nostalgic Japanese anime interior shot of a tall wooden bedroom window on Earth at "
            "golden-violet twilight with soft rain streaks gliding down the glass. A small delicate golden origami paper star "
            "hangs quietly on a thin thread from the window latch. Warm glowing desk lamp, open astronomy notebook and empty "
            "wooden chair beside the desk, misty blue city skyline far beyond the rain."
        ),
    },
    {
        "id": "s6_brother_star",
        "seed": 8806,
        "ref_id": "s5_earth_window",
        "prompt": (
            f"{STYLE_PREFIX}. Same tall wooden Earth bedroom window at deep amber-violet twilight from the reference image, "
            "twenty years later. A grown 29-year-old man seen in gentle three-quarter rear silhouette wearing a warm knitted "
            "sweater stands quietly beside the window holding up a slightly worn golden origami paper star toward the glowing "
            "evening sky and distant stars, nostalgic bittersweet atmosphere, warm lamp glow behind him."
        ),
    },
    {
        "id": "s7_mira_smile",
        "seed": 8807,
        "ref_id": "s3_mira_anchor",
        "prompt": (
            f"{STYLE_PREFIX}. Emotional close-up anime portrait of the same young woman Mira from the reference image, "
            "dark sapphire flight jacket and burnt-amber knit scarf, gazing gently out across the radiant golden-amber "
            "accretion ring bending across deep starlight behind her. A single tiny warm tear glinting in her luminous "
            "hazel-amber eye and a brave tender quiet smile on her lips, glowing golden dust motes drifting softly past."
        ),
    },
    {
        "id": "s8_cockpit_loop",
        "seed": 8808,
        "ref_id": "s3_mira_anchor",
        "prompt": (
            f"{STYLE_PREFIX}. Poetic cinematic shot inside the quiet dark-indigo spaceship cockpit matching an opening scene: "
            "same young woman Mira in her dark sapphire jacket and burnt-amber scarf leaning close to the panoramic window "
            "filled by the sweeping golden-amber black hole ring, her hand gently hovering above a warm glowing amber launch "
            "switch on the console, tranquil timeless symmetry, breathtaking Makoto Shinkai finale."
        ),
    },
]

# Complete ~64s emotionally gripping original script (3 distinct Kokoro voices, zero overlap!)
SCENES: list[dict] = [
    {
        "id": "s1",
        "visual": "s1_cockpit_hand",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.94,
        "pause_after": 0.40,
        "motion": "zoom_in_slow",
        "narration": "I promised my little brother I'd call him in one hour. I forgot to ask which clock we were using.",
        "hud": None,
        "dust": True,
        "letterbox": 0.0,
    },
    {
        "id": "s2",
        "visual": "s2_golden_ring",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.93,
        "pause_after": 0.42,
        "motion": "zoom_out_slow",
        "narration": "Down beside the golden ring, gravity doesn't just bend starlight. It stretches every single second you breathe.",
        "hud": {"ship_start": 45, "ship_end": 180, "earth_yrs_start": 0.0, "earth_yrs_end": 0.9, "mode": "orbit"},
        "dust": True,
        "letterbox": 0.0,
    },
    {
        "id": "s3",
        "visual": "s3_mira_anchor",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.95,
        "pause_after": 0.38,
        "motion": "zoom_in_slow",
        "narration": "I taped a folded paper star to my visor, clipped my tether, and drifted out to wake the relay.",
        "hud": {"ship_start": 180, "ship_end": 258, "earth_yrs_start": 0.9, "earth_yrs_end": 3.1, "mode": "orbit"},
        "dust": True,
        "letterbox": 0.0,
    },
    {
        "id": "s4",
        "visual": "s4_mira_radio",
        "speaker": "boy",
        "voice_id": "am_puck",
        "speed": 1.00,
        "pause_after": 0.48,
        "motion": "zoom_in_slow",
        "radio": True,
        "narration": "Mira! It's raining here. When are you coming back? I kept your desk chair right where you left it.",
        "hud": {"ship_start": 258, "ship_end": 360, "earth_yrs_start": 3.1, "earth_yrs_end": 4.2, "mode": "radio_boy"},
        "dust": True,
        "letterbox": 0.0,
    },
    {
        "id": "s5",
        "visual": "s5_earth_window",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.92,
        "pause_after": 0.45,
        "motion": "pan_down",
        "narration": "My stopwatch moved ten quiet minutes. Back through the rain, eleven winters swept past that single window.",
        "hud": {"ship_start": 360, "ship_end": 847, "earth_yrs_start": 4.2, "earth_yrs_end": 22.4, "mode": "dilation"},
        "dust": True,
        "letterbox": 0.35,
        "rain": True,
    },
    {
        "id": "s6",
        "visual": "s6_brother_star",
        "speaker": "man",
        "voice_id": "bm_george",
        "speed": 0.90,
        "pause_after": 0.55,
        "motion": "zoom_in_slow",
        "radio": True,
        "narration": "I'm twenty-nine now, Mira. I still fold them the way you taught me. Look up when you can.",
        "hud": {"ship_start": 847, "ship_end": 990, "earth_yrs_start": 22.4, "earth_yrs_end": 23.0, "mode": "radio_man"},
        "dust": True,
        "letterbox": 0.55,
    },
    {
        "id": "s7",
        "visual": "s7_mira_smile",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.90,
        "pause_after": 0.48,
        "motion": "zoom_in_slow",
        "narration": "I didn't miss your childhood. I just took the long way around the light.",
        "hud": {"ship_start": 990, "ship_end": 2400, "earth_yrs_start": 23.0, "earth_yrs_end": 39.8, "mode": "climax"},
        "dust": True,
        "letterbox": 0.85,
        "bloom": 0.28,
    },
    {
        "id": "s8",
        "visual": "s8_cockpit_loop",
        "speaker": "mira",
        "voice_id": "af_heart",
        "speed": 0.93,
        "pause_after": 0.28,
        "motion": "zoom_in_slow",
        "narration": "Hold the window open. I only left a minute ago.",
        "hud": {"ship_start": 3592, "ship_end": 3599, "earth_yrs_start": 68.5, "earth_yrs_end": 70.0, "mode": "loop"},
        "dust": True,
        "letterbox": 0.40,
        "bloom": 0.22,
    },
]

KEYWORDS = {
    "hour", "clock", "ring", "gravity", "starlight", "second", "star", "raining",
    "eleven", "winters", "twenty-nine", "fold", "childhood", "light", "window", "minute",
}


def _check_thermal_and_cooldown(label: str, base_sleep_s: float = 22.0) -> None:
    """Gentle overnight cooling guard for fanless MacBook Air M4."""
    gc.collect()
    st = get_eco_status_payload()
    therm = st.get("thermal_status", "cool")
    press = int(st.get("memory_pressure_level", 1) or 1)
    batt = st.get("battery", {})
    pct = batt.get("percent")
    ac = bool(batt.get("on_ac", True))
    logger.info(f"[eco-guard] {label} | thermal={therm} | mem_pressure={press} | batt={pct}% (AC={ac})")
    if not ac and pct is not None and pct < 30:
        raise RuntimeError(f"Battery below 30% ({pct}%) on battery power — stopping cleanly (progress cached!).")
    sleep_s = base_sleep_s
    if therm == "hot" or press >= 3:
        sleep_s = 75.0
    elif therm == "warm" or press == 2:
        sleep_s = 45.0
    if sleep_s > 0:
        logger.info(f"[eco-guard] Cooling sleep {sleep_s:.0f}s before next heavy step...")
        time.sleep(sleep_s)
    # Double-check once if it was hot
    if therm == "hot":
        st2 = get_eco_status_payload()
        if st2.get("thermal_status") == "hot":
            logger.warning("[eco-guard] Still hot — extra 60s cool-down pause...")
            time.sleep(60.0)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    p = FONT_BOLD if bold else FONT_REG
    if p.is_file():
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size=size)


def stage_images() -> list[Path]:
    """Generate all 8 consistent anime stills sequentially under eco_4gb with cooling pauses."""
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, spec in enumerate(SHOT_SPECS):
        out_p = VIS_DIR / f"{spec['id']}.png"
        if idx > 0 and not out_p.is_file():
            _check_thermal_and_cooldown(f"before {spec['id']}", base_sleep_s=24.0)
        refs = [str(VIS_DIR / f"{spec['ref_id']}.png")] if spec.get("ref_id") else None
        p = generate_still_mlx(
            spec["prompt"],
            out_p,
            seed=spec["seed"],
            width=GEN_W,
            height=GEN_H,
            steps=4,
            quantize=4,
            model="flux2-klein-4b",
            edit_refs=refs,
            vae_tile_size=256,
            timeout=900.0,
        )
        saved.append(p)
        logger.info(f"[images] {idx + 1}/{len(SHOT_SPECS)} ready: {p.name}")

    # Build a crisp 4x2 labeled contact sheet for immediate visual QA
    cols, rows = 4, 2
    tw, th = 360, 640
    sheet = Image.new("RGB", (cols * tw, rows * th), (12, 16, 28))
    d = ImageDraw.Draw(sheet)
    f = _font(26, bold=True)
    for i, spec in enumerate(SHOT_SPECS):
        p = VIS_DIR / f"{spec['id']}.png"
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * tw, r * th))
        d.rectangle((c * tw, r * th, c * tw + tw, r * th + 38), fill=(12, 16, 28))
        d.text((c * tw + 12, r * th + 6), spec["id"], font=f, fill=(245, 190, 96))
    sheet_p = PROJ_DIR / "raw_8_sheet.jpg"
    sheet.save(sheet_p, quality=92)
    logger.success(f"[images] Contact sheet ready: {sheet_p}")
    return saved


def _apply_radio_fx(wav: np.ndarray, sr: int, *, child_lift: bool = False) -> np.ndarray:
    """Warm orbital radio bandpass + subtle crackle (clearly distinguishes Earth transmissions!)."""
    x = wav.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    # Gentle pitch warmth for young brother (simple resample ratio ~1.10)
    if child_lift and len(x) > 100:
        new_len = int(len(x) / 1.09)
        idx = np.linspace(0, len(x) - 1, new_len, dtype=np.float32)
        x = np.interp(idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)
    # FFT bandpass 290Hz..3600Hz for clean cinematic radio texture (still ultra-clear!)
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    lo = 340.0 if child_lift else 240.0
    hi = 3700.0
    mask = (1.0 / (1.0 + (lo / np.maximum(freqs, 1.0)) ** 4)) * (1.0 / (1.0 + (freqs / hi) ** 5))
    y = np.fft.irfft(spec * mask, n=n).astype(np.float32)
    # Gentle saturation + whisper-light vinyl/radio air
    y = np.tanh(y * 1.35) * 0.88
    rng = np.random.default_rng(19)
    crackle = rng.standard_normal(n).astype(np.float32) * 0.004
    y = y + crackle
    peak = float(np.max(np.abs(y))) + 1e-6
    return (y / peak * float(np.max(np.abs(x)) + 1e-6) * 0.96).astype(np.float32)


def _fft_reverb_stereo(sig: np.ndarray, sr: int, decay_s: float = 2.6, wet: float = 0.28) -> np.ndarray:
    """Lush concert-hall / cathedral FFT stereo reverb (pure NumPy, Interstellar space!)."""
    rng = np.random.default_rng(314)
    ir_n = int(decay_s * sr)
    t = np.arange(ir_n, dtype=np.float32) / sr
    env = np.exp(-t * (4.5 / decay_s))
    ir_l = rng.standard_normal(ir_n).astype(np.float32) * env
    ir_r = rng.standard_normal(ir_n).astype(np.float32) * env
    # Soft low-pass smoothing on IR tail
    k = np.ones(11, dtype=np.float32) / 11.0
    ir_l = np.convolve(ir_l, k, mode="same")
    ir_r = np.convolve(ir_r, k, mode="same")

    n_fft = 1 << int(math.ceil(math.log2(len(sig) + ir_n)))
    S = np.fft.rfft(sig, n=n_fft)
    rl = np.fft.irfft(S * np.fft.rfft(ir_l, n=n_fft), n=n_fft)[: len(sig)]
    rr = np.fft.irfft(S * np.fft.rfft(ir_r, n=n_fft), n=n_fft)[: len(sig)]
    norm = float(max(np.max(np.abs(rl)), np.max(np.abs(rr)), 1e-6))
    sig_norm = float(np.max(np.abs(sig)) + 1e-6)
    rl = (rl / norm) * sig_norm
    rr = (rr / norm) * sig_norm
    out_l = sig * (1.0 - wet) + rl * wet
    out_r = sig * (1.0 - wet) + rr * wet
    return np.stack([out_l, out_r], axis=1).astype(np.float32)


def _synth_interstellar_score(out_wav: Path, timeline: list[dict], total_s: float, sr: int = AUDIO_SAMPLE_RATE) -> Path:
    """Original emotional organ/cello pad + relativistic clock ticks + radio ambience shimmer."""
    n = int(round((total_s + 0.4) * sr))
    t = np.arange(n, dtype=np.float32) / sr
    mono = np.zeros(n, dtype=np.float32)

    # Emotional chord progression (Dm -> F -> C -> G -> Dm -> Bb -> F -> Dmajor add9 luminous finale!)
    chords = [
        (146.83, 220.00, 261.63, 349.23),  # Dm7
        (174.61, 220.00, 261.63, 349.23),  # F
        (130.81, 196.00, 261.63, 329.63),  # C
        (146.83, 196.00, 246.94, 293.66),  # G/D
        (146.83, 220.00, 293.66, 349.23),  # Dm
        (116.54, 174.61, 233.08, 293.66),  # Bb
        (174.61, 261.63, 329.63, 440.00),  # Fmaj7
        (146.83, 220.00, 293.66, 369.99),  # D major resolution!
    ]
    for sc, ch in zip(timeline, chords):
        i0 = max(0, int(sc["start"] * sr))
        i1 = min(n, int((sc["end"] + 1.2) * sr))
        blen = i1 - i0
        if blen <= 0:
            continue
        bt = np.arange(blen, dtype=np.float32) / sr
        fi = min(blen // 3, int(0.85 * sr))
        fo = min(blen // 2, int(1.6 * sr))
        env = np.ones(blen, dtype=np.float32)
        env[:fi] = np.linspace(0.0, 1.0, fi) ** 1.4
        env[-fo:] = np.linspace(1.0, 0.0, fo) ** 1.2
        swell = 1.35 if sc["id"] in ("s6", "s7") else (1.15 if sc["id"] == "s5" else 0.90)
        pad = np.zeros(blen, dtype=np.float32)
        for fi_hz in ch:
            pad += 0.22 * np.sin(2 * np.pi * fi_hz * bt)
            pad += 0.08 * np.sin(2 * np.pi * fi_hz * 2.002 * bt)  # warm organ chorus
            pad += 0.04 * np.sin(2 * np.pi * fi_hz * 0.5 * bt)    # deep sub-cello foundation
        # Soft pulsing shimmer arpeggio on s2, s5, s7 (gentle Interstellar motion!)
        if sc["id"] in ("s2", "s5", "s7", "s8"):
            arp = np.zeros(blen, dtype=np.float32)
            step = 0.55 if sc["id"] == "s5" else 0.78
            ak = 0
            while ak * step < blen / sr:
                ai = int(ak * step * sr)
                alen = min(blen - ai, int(0.95 * sr))
                if alen > 16:
                    at = np.arange(alen, dtype=np.float32) / sr
                    hz = ch[(ak % len(ch))] * 2.0
                    arp[ai : ai + alen] += 0.14 * np.exp(-at * 3.8) * np.sin(2 * np.pi * hz * at)
                ak += 1
            pad += arp
        mono[i0:i1] += pad * env * (0.095 * swell)

    # Relativistic Clock Ticks (1.0 Hz calm -> faster during s5 dilation -> slow breath in s7-s8!)
    tick_t = 0.12
    while tick_t < total_s - 0.15:
        cur_sc = next((s for s in timeline if s["start"] <= tick_t < s["end"]), timeline[-1])
        idx = int(tick_t * sr)
        blen = min(n - idx, int(0.055 * sr))
        if blen > 8:
            bt = np.arange(blen, dtype=np.float32) / sr
            freq = 1280.0 if (int(round(tick_t * 2)) % 2 == 0) else 980.0
            gain = 0.22 if cur_sc["id"] == "s5" else (0.14 if cur_sc["id"] in ("s1", "s8") else 0.08)
            click = gain * np.exp(-bt * 90.0) * np.sin(2 * np.pi * freq * bt)
            mono[idx : idx + blen] += click
        if cur_sc["id"] == "s5":
            tick_t += 0.50
        elif cur_sc["id"] in ("s7", "s8"):
            tick_t += 1.25
        else:
            tick_t += 1.00

    stereo = _fft_reverb_stereo(mono, sr, decay_s=2.4, wet=0.34)
    # Seamless loop cross-fade edges (very short 0.12s so ambient bed loops without a click!)
    fade = min(int(0.18 * sr), n // 8)
    stereo[:fade] *= np.linspace(0.35, 1.0, fade, dtype=np.float32)[:, None]
    stereo[-fade:] *= np.linspace(1.0, 0.35, fade, dtype=np.float32)[:, None]
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = stereo / peak * 0.72
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")
    return out_wav


def _format_earth_age(yrs: float) -> str:
    y = int(yrs)
    m = int((yrs - y) * 12) % 12
    return f"+{y:02d} YRS {m:02d} MOS"


def _format_ship_clock(sec: float) -> str:
    s = int(max(0, sec))
    return f"00:{s // 60:02d}:{s % 60:02d}"


def _draw_hud_and_finish(
    base_mp4: Path,
    out_mp4: Path,
    sc: dict,
    duration_s: float,
    eco,
) -> Path:
    """Overlay crisp Twin-Clock time-dilation HUD, subtle golden dust motes, halation bloom & letterbox."""
    ffmpeg = resolve_ffmpeg()
    n_frames = max(1, int(round(duration_s * FPS)))
    vf = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},format=rgb24"
    dec_cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(base_mp4), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], eco)
    dec = subprocess.run(dec_cmd, env=build_eco_env(eco), capture_output=True, check=False, timeout=180)
    if dec.returncode != 0 or not dec.stdout:
        raise RuntimeError(f"Decode failed for {base_mp4}: {dec.stderr.decode('utf-8','ignore')[-500:]}")
    stride = WIDTH * HEIGHT * 3
    avail = len(dec.stdout) // stride
    frames = np.frombuffer(dec.stdout[: avail * stride], dtype=np.uint8).reshape(avail, HEIGHT, WIDTH, 3)

    hud = sc.get("hud")
    lb_target = float(sc.get("letterbox", 0.0))
    bloom_s = float(sc.get("bloom", 0.16))
    rng = np.random.default_rng(abs(hash(sc["id"])) % 9999)
    n_motes = 34 if sc.get("dust") else 0
    mx = rng.uniform(0, WIDTH, n_motes)
    my = rng.uniform(0, HEIGHT, n_motes)
    mspd = rng.uniform(18, 46, n_motes)
    mrad = rng.uniform(2, 6, n_motes)
    malpha = rng.uniform(45, 130, n_motes)
    rain_flag = bool(sc.get("rain", False))
    n_rain = 68 if rain_flag else 0
    rx0 = rng.uniform(0, WIDTH + 120, n_rain)
    ry0 = rng.uniform(0, HEIGHT, n_rain)
    rspd = rng.uniform(1150, 1700, n_rain)
    rlen = rng.uniform(32, 72, n_rain)

    f_lbl = _font(20, bold=True)
    f_val = _font(27, bold=True)
    f_tag = _font(21, bold=True)

    enc_cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ], eco)
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t = i / FPS
            u = i / max(1, n_frames - 1)
            rgb = frames[min(i, avail - 1)].copy()

            # Soft anime golden halation bloom
            if bloom_s > 0.01:
                small = Image.fromarray(rgb).resize((WIDTH // 4, HEIGHT // 4), Image.Resampling.BILINEAR)
                arr = np.asarray(small, dtype=np.float32)
                lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
                mask = np.clip((lum - 160.0) / 95.0, 0.0, 1.0)[..., None]
                glow_im = Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6))
                glow = np.asarray(glow_im.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)
                rgb = np.clip(rgb.astype(np.float32) + glow * bloom_s, 0, 255).astype(np.uint8)

            # Atmospheric overlay (golden dust motes + optional twilight rain + Twin-Clock HUD)
            canvas = Image.fromarray(rgb, mode="RGB").convert("RGBA")
            ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)

            for k in range(n_motes):
                px = (mx[k] + math.sin(t * 0.7 + k) * 26.0) % WIDTH
                py = (my[k] - t * mspd[k]) % HEIGHT
                r = mrad[k]
                a = int(malpha[k] * (0.65 + 0.35 * math.sin(t * 2.4 + k)))
                od.ellipse((px - r, py - r, px + r, py + r), fill=(255, 224, 152, a))

            if rain_flag:
                for k in range(n_rain):
                    px = (rx0[k] - t * 140.0) % (WIDTH + 100) - 50
                    py = (ry0[k] + t * rspd[k]) % (HEIGHT + 120) - 60
                    od.line([(px, py), (px - rlen[k] * 0.14, py + rlen[k])], fill=(212, 225, 255, 72), width=2)

            if hud:
                ship_s = hud["ship_start"] + (hud["ship_end"] - hud["ship_start"]) * u
                earth_y = hud["earth_yrs_start"] + (hud["earth_yrs_end"] - hud["earth_yrs_start"]) * u
                # Tasteful translucent dark-indigo glass pill in top safe zone (y=124..216)
                od.rounded_rectangle((62, 124, 514, 214), radius=20, fill=(10, 14, 28, 178), outline=(245, 186, 86, 130), width=2)
                od.text((86, 136), "SHIP CLOCK", font=f_lbl, fill=(168, 192, 232, 235))
                od.text((86, 162), _format_ship_clock(ship_s), font=f_val, fill=(246, 248, 255, 255))

                od.rounded_rectangle((566, 124, 1018, 214), radius=20, fill=(10, 14, 28, 178), outline=(245, 160, 62, 195), width=2)
                od.text((590, 136), "EARTH TIME", font=f_lbl, fill=(245, 186, 86, 245))
                od.text((590, 162), _format_earth_age(earth_y), font=f_val, fill=(255, 212, 122, 255))

                # Subtle radio waveform tag on Brother's Earth transmissions
                if hud["mode"] in ("radio_boy", "radio_man"):
                    tag_lbl = "EARTH RELAY · +3 YRS" if hud["mode"] == "radio_boy" else "EARTH RELAY · +23 YRS"
                    od.rounded_rectangle((62, 232, 428, 274), radius=14, fill=(10, 14, 28, 170), outline=(245, 160, 62, 160), width=2)
                    od.text((86, 240), tag_lbl, font=f_tag, fill=(255, 210, 118, 245))
                    # Animated tiny equalizer bars
                    for b in range(7):
                        bh = 6 + int(16 * abs(math.sin(t * (7.5 + b * 1.9) + b)))
                        bx = 342 + b * 10
                        od.rounded_rectangle((bx, 253 - bh // 2, bx + 5, 253 + bh // 2), radius=2, fill=(245, 178, 72, 240))

            # Subtle warm vignette / cinematic depth
            canvas.alpha_composite(ov)
            out_rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8).copy()

            # Smooth letterbox bars for emotional climax beats
            if lb_target > 0.01:
                ease = math.sin(min(1.0, u * 1.6) * math.pi * 0.5) if sc["id"] == "s5" else 1.0
                bar_h = int(112 * lb_target * ease)
                if bar_h > 0:
                    out_rgb[:bar_h, :, :] = 6
                    out_rgb[-bar_h:, :, :] = 6

            # Brief delicate black fade-in on s1 start (0.3s) & very gentle warm dim on s8 loop tail
            if sc["id"] == "s1" and t < 0.30:
                out_rgb = (out_rgb.astype(np.float32) * (t / 0.30)).astype(np.uint8)
            elif sc["id"] == "s8" and (duration_s - t) < 0.25:
                f_out = max(0.35, (duration_s - t) / 0.25)
                out_rgb = (out_rgb.astype(np.float32) * f_out).astype(np.uint8)

            proc.stdin.write(out_rgb.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg HUD finish failed for {sc['id']}: {err[-600:]}")
    return out_mp4


def _render_cover_jpg(src_png: Path, out_jpg: Path) -> Path:
    im = Image.open(src_png).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Soft top/bottom dark sapphire gradient scrim for effortless mobile legibility
    for y in range(0, 420):
        a = int(170 * (1.0 - y / 420.0) ** 1.4)
        od.line([(0, y), (WIDTH, y)], fill=(8, 12, 26, a))
    for y in range(HEIGHT - 440, HEIGHT):
        a = int(185 * ((y - (HEIGHT - 440)) / 440.0) ** 1.3)
        od.line([(0, y), (WIDTH, y)], fill=(8, 12, 26, a))
    f_big = _font(88, bold=True)
    f_sm = _font(32, bold=True)
    t1, t2 = "ONE HOUR.", "SEVEN YEARS."
    for text, y, col in ((t1, 150, (255, 250, 240, 255)), (t2, 248, (255, 198, 92, 255))):
        bb = od.textbbox((0, 0), text, font=f_big)
        od.text(((WIDTH - (bb[2] - bb[0])) // 2, y), text, font=f_big, fill=col, stroke_width=4, stroke_fill=(10, 14, 28, 230))
    sub = "A TIME-DILATION ANIME SHORT"
    sb = od.textbbox((0, 0), sub, font=f_sm)
    od.text(((WIDTH - (sb[2] - sb[0])) // 2, HEIGHT - 180), sub, font=f_sm, fill=(224, 232, 248, 240))
    base = im.convert("RGBA")
    base.alpha_composite(ov)
    base.convert("RGB").save(out_jpg, quality=94)
    return out_jpg


def stage_assemble() -> dict:
    """Synthesize 3-voice narration, Interstellar score, 2.5D depth parallax, HUD, captions, QA & package."""
    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize each speaker separately (clean zero-overlap turns!)
    by_voice: dict[tuple[str, float], list[dict]] = {}
    for sc in SCENES:
        key = (sc["voice_id"], float(sc["speed"]))
        by_voice.setdefault(key, []).append(
            {"id": sc["id"], "narration": sc["narration"], "speed": sc["speed"], "pause_after": sc["pause_after"]}
        )
    for (vid, spd), segs in by_voice.items():
        lang = "b" if vid.startswith("b") else "a"
        prof = VoiceProfile(name=f"ohr_{vid}", provider="kokoro", voice_id=vid, speed=spd, lang_code=lang)
        logger.info(f"[tts] Synthesizing {len(segs)} line(s) with Kokoro voice={vid} (lang={lang})...")
        synthesize_project_segments(segs, prof, AUDIO_DIR, device="mps")
        _check_thermal_and_cooldown(f"after TTS {vid}", base_sleep_s=6.0)

    # 2. Apply radio EQ to Earth brother transmissions & lock exact 30 FPS timeline
    cursor = 0.0
    timeline: list[dict] = []
    padded_wavs: list[Path] = []
    for sc in SCENES:
        sid = sc["id"]
        wav_in = AUDIO_DIR / f"{sid}.wav"
        data, sr = sf.read(str(wav_in), dtype="float32")
        if sc.get("radio"):
            data = _apply_radio_fx(data, sr, child_lift=(sc["speaker"] == "boy"))
            wav_proc = AUDIO_DIR / f"{sid}_radio.wav"
            sf.write(str(wav_proc), data, sr, subtype="PCM_16")
            wav_in = wav_proc
        raw_dur = probe_duration(wav_in, ffprobe)
        # Ensure s2/s5 breathe cinematically
        min_dur = 7.4 if sid == "s5" else (6.6 if sid == "s2" else (5.0 if sid == "s7" else 0.0))
        target_dur = max(raw_dur, min_dur)
        frames = max(1, math.ceil(target_dur * FPS))
        exact_dur = frames / FPS
        wav_48 = AUDIO_DIR / f"{sid}_48.wav"
        subprocess.run(
            wrap_command([
                ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(wav_in), "-af", "apad", "-t", f"{exact_dur:.6f}",
                "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_48),
            ], eco),
            env=build_eco_env(eco), check=True, timeout=60,
        )
        padded_wavs.append(wav_48)
        timeline.append({**sc, "start": cursor, "duration": exact_dur, "end": cursor + exact_dur})
        cursor += exact_dur
    total_dur = cursor
    logger.info(f"[timeline] Total planned duration: {total_dur:.2f}s across {len(timeline)} scenes")

    # Concat voice_full.wav + save script.txt
    (PROJ_DIR / "script.txt").write_text(
        "\n\n".join(f"[{s['speaker'].upper()}] {s['narration']}" for s in timeline) + "\n", encoding="utf-8"
    )
    a_list = AUDIO_DIR / "a.txt"
    a_list.write_text("".join(f"file '{p.resolve()}'\n" for p in padded_wavs), encoding="utf-8")
    voice_full = AUDIO_DIR / "voice_full.wav"
    subprocess.run(
        wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(voice_full)], eco),
        env=build_eco_env(eco), check=True, timeout=60,
    )

    # 3. Synthesize original Interstellar-style emotional organ/tick score
    score_wav = _synth_interstellar_score(AUDIO_DIR / "score_full.wav", timeline, total_dur)

    # 4. Whisper word-level subtitles (warm cream + amber highlight, opaque dark-indigo pill!)
    aligned = [{"id": s["id"], "wav_path": str(AUDIO_DIR / f"{s['id']}_48.wav"), "start": s["start"], "duration": s["duration"]} for s in timeline]
    words = align_segments_words(aligned, model_size="tiny.en", device="cpu", compute_type="int8")
    srt_p = PROJ_DIR / "subtitles.srt"
    ass_p = PROJ_DIR / "subtitles.ass"
    write_srt_and_ass(words, srt_p, ass_p, PROJ_DIR / "alignment.json", width=WIDTH, height=HEIGHT, font_name="DM Sans", font_size=50, keywords=KEYWORDS, style="pill")
    ass_txt = ass_p.read_text(encoding="utf-8")
    ass_txt = (
        ass_txt
        .replace("Myra", "Mira")
        .replace(",360,1", ",245,1")
        .replace("&H0064D5FF", "&H005AC6FF")
        .replace("&H50080E14,&H50080E14,1,0,0,0,100,100,0.5,0,3,18,0", "&H001E1712,&H001E1712,1,0,0,0,100,100,0.4,0,3,14,0")
    )
    ass_p.write_text(ass_txt, encoding="utf-8")
    srt_p.write_text(srt_p.read_text(encoding="utf-8").replace("Myra", "Mira"), encoding="utf-8")

    # 5. Render 2.5D Depth Parallax clips (Depth-Anything-V2-Small MPS) + HUD/bloom/dust finishing
    finished_clips: list[Path] = []
    for idx, sc in enumerate(timeline):
        sid = sc["id"]
        img_p = VIS_DIR / f"{sc['visual']}.png"
        para_mp4 = CLIPS_DIR / f"{sid}_para.mp4"
        fin_mp4 = CLIPS_DIR / f"{sid}_hud.mp4"
        if not para_mp4.is_file():
            if idx > 0:
                _check_thermal_and_cooldown(f"before parallax {sid}", base_sleep_s=8.0)
            logger.info(f"[parallax] {sid} ({sc['duration']:.2f}s, motion={sc['motion']})...")
            p_cmd = wrap_command([
                str(MFLUX_PY), "-m", "creatoros.depth_parallax",
                "--image", str(img_p),
                "--out", str(para_mp4),
                "--mode", "clip",
                "--duration", f"{sc['duration']:.4f}",
                "--width", str(WIDTH),
                "--height", str(HEIGHT),
                "--fps", str(FPS),
                "--motion", sc["motion"],
            ], eco)
            res = subprocess.run(p_cmd, env=build_eco_env(eco), cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=300, check=False)
            if res.returncode != 0 or not para_mp4.is_file():
                raise RuntimeError(f"Parallax failed for {sid}: {res.stderr[-800:]}")
        logger.info(f"[hud] Finishing {sid} (Twin-Clock HUD + dust + halation)...")
        _draw_hud_and_finish(para_mp4, fin_mp4, sc, sc["duration"], eco)
        finished_clips.append(fin_mp4)

    # 6. Concatenate all scenes + mux ducked score + burned-in DM Sans amber captions + -14 LUFS!
    v_list = CLIPS_DIR / "v.txt"
    v_list.write_text("".join(f"file '{p.resolve()}'\n" for p in finished_clips), encoding="utf-8")
    raw_concat = PROJ_DIR / "video_concat.mp4"
    subprocess.run(
        wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(raw_concat)], eco),
        env=build_eco_env(eco), check=True, timeout=120,
    )

    final_mp4 = PROJ_DIR / "final.mp4"
    tmp_mp4 = PROJ_DIR / "final.tmp.mp4"
    ass_esc = str(ass_p.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fdir_esc = str((ROOT_DIR / "research" / "witlap" / "src" / "fonts").resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fc = (
        f"[1:a]volume=0.52,aresample={AUDIO_SAMPLE_RATE}[bgm];"
        f"[0:a]asplit=2[vox_sc][vox_mix];"
        f"[bgm][vox_sc]sidechaincompress=threshold=0.020:ratio=3.2:attack=45:release=380:makeup=1.0[bgm_d];"
        f"[vox_mix][bgm_d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout];"
        f"[2:v]ass='{ass_esc}':fontsdir='{fdir_esc}',{BT709_VIDEO_FILTER},format=yuv420p[vout]"
    )
    mux = subprocess.run(
        wrap_command([
            ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", str(voice_full), "-i", str(score_wav), "-i", str(raw_concat),
            "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(tmp_mp4),
        ], eco),
        env=build_eco_env(eco), capture_output=True, text=True, timeout=300, check=False,
    )
    if mux.returncode != 0:
        raise RuntimeError(f"Final mux failed: {mux.stderr[-1200:]}")
    os.replace(tmp_mp4, final_mp4)
    raw_concat.unlink(missing_ok=True)

    cover_jpg = _render_cover_jpg(VIS_DIR / "s7_mira_smile.png", PROJ_DIR / "cover_hook.jpg")
    qa = run_qa(final_mp4, expected_width=WIDTH, expected_height=HEIGHT, expected_fps=FPS, min_duration=45.0, max_duration=90.0)

    # Extract 4x2 visual QA sheet from the finished MP4
    sheet_jpg = PROJ_DIR / "final_sheet.jpg"
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(final_mp4),
        "-vf", f"fps={8.0 / max(1.0, qa['format_duration_s']):.4f},scale=360:-1,tile=4x2",
        "-frames:v", "1", str(sheet_jpg),
    ], check=False, timeout=60)

    # Write packaging.json + packaging.md (seamless loop verifier if available!)
    pkg = {
        "project": PROJECT,
        "title_options": [
            "I Left for 1 Hour. He Aged 23 Years. (Time Dilation Anime Short)",
            "She Forgot Which Clock They Were Using...",
            "One Hour on the Ring",
        ],
        "youtube_description": (
            "\"I promised my little brother I'd call him in one hour. I forgot to ask which clock we were using.\"\n\n"
            "An original 100% locally rendered cosmic anime short inspired by gravitational time dilation — "
            "three distinct voices, custom organ & clockwork score, and 2.5D depth parallax rendered cool & silent on Apple Silicon.\n\n"
            "#AnimeShort #SciFi #Interstellar #TimeDilation #OriginalStory #Shorts"
        ),
        "instagram_caption": (
            "She promised to call him in one hour. She forgot to ask which clock they were using.\n\n"
            "Watch the Earth clock in the corner.\n\n"
            "Original anime short crafted 100% locally on MacBook Air M4.\n"
            "#AnimeShort #SciFiShort #TimeDilation #EmotionalStory #SpaceArt #Reels"
        ),
        "cover_hook": str(cover_jpg),
        "final_mp4": str(final_mp4),
        "qa": qa,
        "timeline": [{"id": s["id"], "speaker": s["speaker"], "start": round(s["start"], 2), "duration": round(s["duration"], 2)} for s in timeline],
    }
    (PROJ_DIR / "packaging.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
    (PROJ_DIR / "render_metadata.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
    logger.success(f"[one_hour_ring] FINAL READY: {final_mp4} | {qa['format_duration_s']}s | {qa['file_size_mb']} MB | LUFS={qa['integrated_lufs']} | QA={qa['passed']}")
    return pkg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["images", "assemble", "all"], required=True)
    args = p.parse_args()

    prev = load_active_eco_profile().id
    save_active_eco_profile("eco_4gb")
    logger.info(f"[eco] Switched {prev} -> eco_4gb (4.0 GB cap, E-cores, nice 20, thermal guard)")
    try:
        if args.stage in ("images", "all"):
            stage_images()
        if args.stage in ("assemble", "all"):
            res = stage_assemble()
            print(json.dumps(res["qa"], indent=2))
    finally:
        save_active_eco_profile(prev)
        logger.info(f"[eco] Restored profile -> {prev}")


if __name__ == "__main__":
    main()

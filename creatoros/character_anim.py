"""Audio-driven 2D layered horror character animator (30 FPS rawvideo piped to FFmpeg).

Pure Python (Pillow + NumPy) — zero downloads, zero GPU required, deterministic & repeatable.
Drives mouth openness/shape, jaw drop, head tilt, micro-nods, breathing, blinking, and
atmospheric dust/lighting directly from the actual Kokoro WAV waveform.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw, ImageFilter

from creatoros.config import BT709_VIDEO_FILTER, resolve_ffmpeg


def _analyze_audio_envelope(wav_path: Path, fps: int, total_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame speech openness (0..1) and brightness/vowel ratio (0..1)."""
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    hop = sr / fps
    rms = np.zeros(total_frames, dtype=np.float32)
    zcr = np.zeros(total_frames, dtype=np.float32)
    for i in range(total_frames):
        s0 = int(i * hop)
        s1 = min(len(wav), int((i + 1) * hop))
        if s1 <= s0:
            continue
        frame = wav[s0:s1]
        rms[i] = math.sqrt(float(np.mean(frame * frame)) + 1e-12)
        if len(frame) > 1:
            zcr[i] = float(np.mean(frame[:-1] * frame[1:] < 0))

    # Normalize RMS robustly against 95th percentile so loud peaks don't crush quiet speech
    p95 = float(np.percentile(rms[rms > 0.004], 95)) if np.any(rms > 0.004) else 0.1
    norm = np.clip((rms - 0.012) / max(p95 * 0.92, 0.02), 0.0, 1.0)
    # Power curve for crisp plosive closures & natural wide vowels
    norm = norm ** 0.72

    # Smooth attack (fast open) / slightly softer release (natural jaw close)
    smooth = np.zeros_like(norm)
    val = 0.0
    for i, target in enumerate(norm):
        rate = 0.58 if target > val else 0.36
        val = val + rate * (target - val)
        smooth[i] = val

    # Smooth ZCR for subtle mouth-width variation (wide 'ee/s' vs round 'oo/oh')
    z_norm = np.clip((zcr - 0.04) / 0.16, 0.0, 1.0)
    z_smooth = np.convolve(z_norm, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    return smooth, z_smooth


def _make_background_layer(
    w: int, h: int, theme: str, seed: int = 1
) -> tuple[np.ndarray, Image.Image]:
    """Pre-render static dark cinematic background & mirror frame once per scene."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    if theme == "crimson_twist":
        top, bot = (18, 4, 8), (6, 2, 5)
        glow_col = (210, 22, 34)
        tint = (22, 8, 12)
        cracked = True
    elif theme == "cold_hall":
        top, bot = (8, 12, 22), (10, 14, 24)
        glow_col = (58, 108, 152)
        tint = (16, 28, 42)
        cracked = False
    else:  # "dark_storyteller"
        top, bot = (10, 9, 16), (14, 8, 12)
        glow_col = (128, 36, 48)
        tint = (18, 18, 28)
        cracked = False

    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[:, :, c] = top[c] * (1.0 - y) + bot[c] * y

    # Radial backlight halo behind head
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.36) ** 2)
    halo = (np.clip(1.0 - dist / (w * 0.72), 0.0, 1.0) ** 2.2) * 0.42
    for c in range(3):
        arr[:, :, c] += glow_col[c] * halo

    # Subtle vignette
    nx = (xx - w * 0.5) / (w * 0.56)
    ny = (yy - h * 0.46) / (h * 0.58)
    vig = np.clip(1.0 - 0.70 * ((nx * nx + ny * ny) ** 1.7), 0.16, 1.0)[:, :, None]
    arr = np.clip(arr * vig, 0, 255).astype(np.uint8)
    bg = Image.fromarray(arr, mode="RGB").convert("RGBA")

    # Ornate dark mirror frame
    frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(frame)
    mx0, my0, mx1, my1 = int(w * 0.10), int(h * 0.12), int(w * 0.90), int(h * 0.70)
    d.rounded_rectangle([mx0 - 20, my0 - 20, mx1 + 20, my1 + 20], radius=38, fill=(4, 4, 7, 210))
    d.rounded_rectangle([mx0 - 14, my0 - 14, mx1 + 14, my1 + 14], radius=32, outline=(74, 62, 58, 245), width=16)
    d.rounded_rectangle([mx0 - 6, my0 - 6, mx1 + 6, my1 + 6], radius=26, outline=(126, 102, 88, 185), width=3)
    d.rounded_rectangle([mx0, my0, mx1, my1], radius=22, fill=(tint[0], tint[1], tint[2], 145))

    # Diagonal glass sheen
    sheen = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.polygon([(mx0 + 30, my0), (mx0 + 185, my0), (mx0 + 10, my0 + 540), (mx0, my0 + 380)], fill=(195, 220, 245, 22))
    bg = Image.alpha_composite(bg, frame)
    bg = Image.alpha_composite(bg, sheen.filter(ImageFilter.GaussianBlur(9)))

    # Overlay layer (drawn ON TOP of the character for depth — glass cracks & dust anchors)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if cracked:
        od = ImageDraw.Draw(overlay)
        ox, oy = int(w * 0.5 + 35), int(h * 0.34)
        for ray in range(8):
            ang = (ray / 8.0) * 2.0 * math.pi + float(rng.uniform(-0.18, 0.18))
            px, py = float(ox), float(oy)
            for s in range(int(rng.integers(5, 9))):
                ln = float(rng.uniform(45, 96))
                ang += float(rng.uniform(-0.28, 0.28))
                nxp = max(mx0 + 5, min(mx1 - 5, px + math.cos(ang) * ln))
                nyp = max(my0 + 5, min(my1 - 5, py + math.sin(ang) * ln))
                od.line([(px, py), (nxp, nyp)], fill=(230, 238, 248, max(55, 195 - s * 18)), width=3 if s < 3 else 2)
                px, py = nxp, nyp

    return np.asarray(bg, dtype=np.uint8), overlay


def _draw_animated_character(
    canvas: Image.Image,
    *,
    cx: float,
    cy: float,
    scale: float,
    mouth_open: float,
    mouth_width_mod: float,
    blink_amount: float,  # 0 = wide open, 1 = fully closed
    head_tilt_deg: float,
    breath_y: float,
    accent_rgb: tuple[int, int, int],
    skin_rgb: tuple[int, int, int],
    rim_rgb: tuple[int, int, int],
    eerie_mode: bool = False,
) -> None:
    """Draw articulated layered bust (torso, neck, tilted head, jaw, lips, eyes, brows)."""
    w, h = canvas.size
    # 1. Torso & shoulders (moves gently with breathing only — grounded!)
    torso = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(torso)
    sy = cy + 250 * scale + breath_y * 0.75
    coat_col = (16, 18, 26, 255) if not eerie_mode else (14, 8, 12, 255)
    shirt_col = (28, 30, 42, 255) if not eerie_mode else (28, 12, 16, 255)
    # Coat shoulders
    td.polygon(
        [
            (cx - 335 * scale, h + 10),
            (cx - 295 * scale, sy + 55 * scale),
            (cx - 195 * scale, sy - 22 * scale),
            (cx - 65 * scale, sy - 42 * scale),
            (cx + 65 * scale, sy - 42 * scale),
            (cx + 195 * scale, sy - 22 * scale),
            (cx + 295 * scale, sy + 55 * scale),
            (cx + 335 * scale, h + 10),
        ],
        fill=coat_col,
    )
    # Subtle rim light on shoulders
    td.line([(cx - 295 * scale, sy + 55 * scale), (cx - 195 * scale, sy - 22 * scale), (cx - 65 * scale, sy - 42 * scale)], fill=(*rim_rgb, 110), width=5)
    td.line([(cx + 65 * scale, sy - 42 * scale), (cx + 195 * scale, sy - 22 * scale), (cx + 295 * scale, sy + 55 * scale)], fill=(*rim_rgb, 95), width=4)
    # Collar V-neck shadow
    td.polygon(
        [(cx - 72 * scale, sy - 42 * scale), (cx, sy + 145 * scale), (cx + 72 * scale, sy - 42 * scale)],
        fill=shirt_col,
    )
    # Lapels
    td.polygon(
        [(cx - 72 * scale, sy - 42 * scale), (cx - 118 * scale, sy + 42 * scale), (cx - 12 * scale, sy + 165 * scale), (cx, sy + 145 * scale)],
        fill=(22, 24, 34, 255),
    )
    td.polygon(
        [(cx + 72 * scale, sy - 42 * scale), (cx + 118 * scale, sy + 42 * scale), (cx + 12 * scale, sy + 165 * scale), (cx, sy + 145 * scale)],
        fill=(22, 24, 34, 255),
    )
    # Neck
    td.rectangle([cx - 56 * scale, cy + 122 * scale + breath_y, cx + 56 * scale, sy + 40 * scale], fill=(skin_rgb[0] - 28, skin_rgb[1] - 28, skin_rgb[2] - 26, 255))
    # Under-chin cast shadow on neck
    td.ellipse([cx - 64 * scale, cy + 128 * scale + breath_y, cx + 64 * scale, cy + 206 * scale + breath_y], fill=(6, 5, 10, 145))
    canvas.alpha_composite(torso)

    # 2. Head layer (drawn centered on a local sprite so rotation is super fast & crisp!)
    hs = int(680 * scale)
    head = Image.new("RGBA", (hs, hs), (0, 0, 0, 0))
    hd = ImageDraw.Draw(head)
    hcx, hcy = hs * 0.5, hs * 0.48
    jaw_drop = mouth_open * 24.0 * scale

    # Back hair / hood silhouette
    hd.ellipse([hcx - 178 * scale, hcy - 210 * scale, hcx + 178 * scale, hcy + 145 * scale], fill=(12, 11, 16, 255))

    # Ears
    for side in (-1, 1):
        ex = hcx + side * 144 * scale
        hd.ellipse([ex - 20 * scale, hcy - 18 * scale, ex + 20 * scale, hcy + 46 * scale], fill=(skin_rgb[0] - 18, skin_rgb[1] - 18, skin_rgb[2] - 16, 255))

    # Upper skull / cheekbones
    hd.ellipse([hcx - 142 * scale, hcy - 172 * scale, hcx + 142 * scale, hcy + 115 * scale], fill=(*skin_rgb, 255))

    # Articulated lower jaw (actually moves down when speaking!)
    hd.polygon(
        [
            (hcx - 126 * scale, hcy + 18 * scale),
            (hcx + 126 * scale, hcy + 18 * scale),
            (hcx + 96 * scale, hcy + 132 * scale + jaw_drop),
            (hcx + 42 * scale, hcy + 172 * scale + jaw_drop),
            (hcx - 42 * scale, hcy + 172 * scale + jaw_drop),
            (hcx - 96 * scale, hcy + 132 * scale + jaw_drop),
        ],
        fill=(*skin_rgb, 255),
    )

    # Rim lighting on cheek edges for dramatic depth
    hd.arc([hcx - 144 * scale, hcy - 172 * scale, hcx + 144 * scale, hcy + 152 * scale + jaw_drop * 0.5], start=125, end=235, fill=(*rim_rgb, 130), width=6)
    hd.arc([hcx - 144 * scale, hcy - 172 * scale, hcx + 144 * scale, hcy + 152 * scale + jaw_drop * 0.5], start=305, end=50, fill=(*rim_rgb, 80), width=4)

    # Swept dark hair over forehead
    hd.polygon(
        [
            (hcx - 156 * scale, hcy - 52 * scale),
            (hcx - 148 * scale, hcy - 150 * scale),
            (hcx - 82 * scale, hcy - 208 * scale),
            (hcx + 18 * scale, hcy - 216 * scale),
            (hcx + 118 * scale, hcy - 182 * scale),
            (hcx + 156 * scale, hcy - 105 * scale),
            (hcx + 146 * scale, hcy - 40 * scale),
            (hcx + 116 * scale, hcy - 98 * scale),
            (hcx + 42 * scale, hcy - 122 * scale),
            (hcx - 48 * scale, hcy - 110 * scale),
            (hcx - 122 * scale, hcy - 88 * scale),
        ],
        fill=(11, 10, 15, 255),
    )

    # Dramatic eye socket shadows
    eye_y = hcy - 16 * scale
    sock_layer = Image.new("RGBA", (hs, hs), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sock_layer)
    for side in (-1, 1):
        ex = hcx + side * 56 * scale
        sd.ellipse([ex - 42 * scale, eye_y - 30 * scale, ex + 42 * scale, eye_y + 28 * scale], fill=(8, 6, 12, 118))
    head = Image.alpha_composite(head, sock_layer.filter(ImageFilter.GaussianBlur(10)))
    hd = ImageDraw.Draw(head)

    # Eyes (real blinking curve + subtle glow in eerie mode!)
    open_factor = max(0.06, 1.0 - blink_amount)
    eye_h = (22.0 if eerie_mode else 16.0) * scale * open_factor
    eye_w = 30.0 * scale
    for side in (-1, 1):
        ex = hcx + side * 56 * scale
        if open_factor > 0.14:
            sclera = (242, 232, 228, 255) if eerie_mode else (222, 224, 230, 245)
            hd.ellipse([ex - eye_w, eye_y - eye_h, ex + eye_w, eye_y + eye_h], fill=sclera)
            iris_r = (9.5 if eerie_mode else 11.5) * scale
            iris_col = (225, 42, 48, 255) if eerie_mode else (66, 94, 120, 255)
            hd.ellipse([ex - iris_r, eye_y - min(iris_r, eye_h * 0.92), ex + iris_r, eye_y + min(iris_r, eye_h * 0.92)], fill=iris_col)
            pup_r = (4.5 if eerie_mode else 5.5) * scale
            hd.ellipse([ex - pup_r, eye_y - min(pup_r, eye_h * 0.85), ex + pup_r, eye_y + min(pup_r, eye_h * 0.85)], fill=(6, 4, 8, 255))
            # Crisp catchlight dot
            hd.ellipse([ex - 4 * scale, eye_y - min(6 * scale, eye_h * 0.65), ex + 1 * scale, eye_y - min(1 * scale, eye_h * 0.25)], fill=(255, 250, 245, 220))
        else:
            # Closed eyelid crease
            hd.arc([ex - eye_w, eye_y - 6 * scale, ex + eye_w, eye_y + 10 * scale], start=10, end=170, fill=(22, 18, 22, 245), width=max(2, int(4 * scale)))

    # Expressive eyebrows (lowered tense brow; raises slightly on loud speech or twist!)
    brow_lift = (mouth_open * 6.0 + (7.0 if eerie_mode else 0.0)) * scale
    for side in (-1, 1):
        bx0 = hcx + side * 22 * scale
        bx1 = hcx + side * 90 * scale
        by0 = eye_y - 34 * scale - brow_lift + (6 * scale if eerie_mode else 0)
        by1 = eye_y - 42 * scale - brow_lift - (4 * scale if eerie_mode else 0)
        hd.line([(bx0, by0), (bx1, by1)], fill=(14, 12, 18, 245), width=max(3, int(9 * scale)))

    # Subtle nose bridge & nostril shadow
    hd.line([(hcx, hcy - 10 * scale), (hcx - 4 * scale, hcy + 40 * scale)], fill=(skin_rgb[0] - 32, skin_rgb[1] - 34, skin_rgb[2] - 30, 175), width=max(2, int(4 * scale)))
    hd.polygon(
        [(hcx - 18 * scale, hcy + 44 * scale), (hcx, hcy + 52 * scale), (hcx + 18 * scale, hcy + 44 * scale), (hcx + 8 * scale, hcy + 40 * scale), (hcx - 8 * scale, hcy + 40 * scale)],
        fill=(skin_rgb[0] - 40, skin_rgb[1] - 42, skin_rgb[2] - 38, 170),
    )

    # Articulated Mouth (moves up/down & widens/rounds based on real WAV RMS + ZCR!)
    my = hcy + 94 * scale + jaw_drop * 0.42
    mw = (46.0 + 18.0 * mouth_width_mod + (16.0 if eerie_mode else 0.0)) * scale
    mh = (2.5 + mouth_open * 34.0) * scale

    if mouth_open < 0.06:
        # Closed lips
        curve = 5 * scale if eerie_mode else 0
        hd.line(
            [(hcx - mw, my - curve), (hcx, my + (4 * scale if eerie_mode else 2 * scale)), (hcx + mw, my - curve)],
            fill=(28, 16, 20, 245),
            width=max(2, int(5 * scale)),
        )
    else:
        # Dark interior mouth cavity
        hd.ellipse([hcx - mw, my - mh * 0.55, hcx + mw, my + mh * 0.95], fill=(16, 4, 8, 255))
        # Subtle upper teeth strip when mouth opens past slight part
        if mouth_open > 0.18:
            tw = mw * 0.72
            th = min(mh * 0.34, 9.0 * scale)
            hd.rounded_rectangle(
                [hcx - tw, my - mh * 0.48, hcx + tw, my - mh * 0.48 + th],
                radius=max(1, int(3 * scale)),
                fill=(218, 212, 202, 235),
            )
        # Subtle tongue hint on wide vowels
        if mouth_open > 0.42:
            hd.ellipse([hcx - mw * 0.48, my + mh * 0.25, hcx + mw * 0.48, my + mh * 0.92], fill=(112, 36, 44, 230))
        # Outer lip outline
        hd.ellipse([hcx - mw, my - mh * 0.55, hcx + mw, my + mh * 0.95], outline=(*accent_rgb, 185), width=max(2, int(3 * scale)))

    # Rotate head smoothly around base of skull for natural nodding / tilt
    rotated = head.rotate(head_tilt_deg, resample=Image.Resampling.BICUBIC, expand=False)
    paste_x = int(cx - hs * 0.5)
    paste_y = int(cy - hs * 0.48 + breath_y)
    canvas.alpha_composite(rotated, dest=(paste_x, paste_y))


def render_animated_character_clip(
    wav_path: Path,
    out_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    theme: str = "dark_storyteller",
    eerie_mode: bool = False,
    freeze_blink: bool = False,
    log_file: Path | None = None,
) -> float:
    """Stream 30 FPS animated character frames directly into FFmpeg (tiny RAM, ultra-fast)."""
    ffmpeg = resolve_ffmpeg()
    info = sf.info(str(wav_path))
    duration_s = info.duration
    total_frames = max(1, math.ceil(duration_s * fps))
    exact_dur = total_frames / fps

    mouth_env, zcr_env = _analyze_audio_envelope(wav_path, fps, total_frames)
    bg_arr, overlay_img = _make_background_layer(width, height, theme=theme, seed=314 if eerie_mode else 42)
    base_bg = Image.fromarray(bg_arr, mode="RGBA")

    # Precompute drifting dust/ash motes (deterministic)
    rng = np.random.default_rng(77 if eerie_mode else 19)
    n_motes = 28
    mote_x = rng.uniform(0, width, n_motes)
    mote_y = rng.uniform(0, height, n_motes)
    mote_vy = rng.uniform(-42, -18, n_motes)
    mote_vx = rng.uniform(-9, 9, n_motes)
    mote_r = rng.uniform(1.5, 4.2, n_motes)
    mote_a = rng.uniform(35, 115, n_motes)

    # Pre-plan natural blink windows (disabled during "didn't blink" twist!)
    blink_times = [] if freeze_blink else [t for t in (2.3, 5.4, 8.7) if t < exact_dur - 0.5]

    if eerie_mode:
        skin_rgb = (104, 96, 102)
        rim_rgb = (225, 48, 56)
        accent_rgb = (140, 34, 42)
    elif theme == "cold_hall":
        skin_rgb = (118, 122, 134)
        rim_rgb = (105, 165, 210)
        accent_rgb = (68, 48, 58)
    else:
        skin_rgb = (128, 118, 120)
        rim_rgb = (195, 78, 86)
        accent_rgb = (90, 44, 52)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    logger.info(f"Rendering animated character clip: {out_mp4.name} ({exact_dur:.2f}s, {total_frames} frames, theme={theme}, eerie={eerie_mode})")
    stderr_lines: list[str] = []
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f in range(total_frames):
            t = f / fps
            m_open = float(mouth_env[f])
            m_w = float(zcr_env[f])

            # Compute natural blink curve (fast close, brief hold, smooth open)
            blink = 0.0
            for bt in blink_times:
                dt = t - bt
                if 0.0 <= dt <= 0.22:
                    blink = max(blink, math.sin(math.pi * dt / 0.22) ** 0.7)

            # Organic breathing & speech-driven head tilt/nod
            breath_y = math.sin(2.0 * math.pi * 0.27 * t) * 7.5
            tilt = math.sin(2.0 * math.pi * 0.16 * t) * 2.2
            if eerie_mode:
                # Slowly leans into a chilling head tilt over the twist scene
                tilt += -7.5 * min(1.0, t / max(exact_dur * 0.75, 1.0))
            tilt += m_open * math.sin(t * 6.5) * 1.6

            # Scale subtly pushes in over the scene (camera dolly-in!)
            zoom_base = 1.0 + (0.09 if eerie_mode else 0.05) * (t / max(exact_dur, 0.1))
            char_scale = 1.24 * zoom_base

            canvas = base_bg.copy()
            _draw_animated_character(
                canvas,
                cx=width * 0.5,
                cy=height * 0.37 + breath_y * 0.4,
                scale=char_scale,
                mouth_open=m_open,
                mouth_width_mod=m_w,
                blink_amount=blink,
                head_tilt_deg=tilt,
                breath_y=breath_y,
                accent_rgb=accent_rgb,
                skin_rgb=skin_rgb,
                rim_rgb=rim_rgb,
                eerie_mode=eerie_mode,
            )

            # Glass cracks / depth overlay
            canvas.alpha_composite(overlay_img)

            # Floating atmospheric dust / ash motes
            mote_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            md = ImageDraw.Draw(mote_layer)
            mcol = (240, 120, 120) if eerie_mode else (195, 210, 225)
            for idx in range(n_motes):
                mx = (mote_x[idx] + mote_vx[idx] * t) % width
                my = (mote_y[idx] + mote_vy[idx] * t) % height
                mr = mote_r[idx]
                md.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(*mcol, int(mote_a[idx])))
            canvas.alpha_composite(mote_layer)

            # Fade-in / fade-out 0.30s directly in Python (avoids extra FFmpeg re-encode!)
            fade_alpha = 1.0
            if t < 0.30:
                fade_alpha = t / 0.30
            elif exact_dur - t < 0.30:
                fade_alpha = max(0.0, (exact_dur - t) / 0.30)

            rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
            if fade_alpha < 0.999:
                rgb = (rgb.astype(np.float32) * fade_alpha).astype(np.uint8)

            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if log_file is not None:
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(f"\n[character_anim] {out_mp4.name} rc={rc}\n{err}\n")
        if rc != 0:
            raise RuntimeError(f"FFmpeg character animation failed ({rc}): {err[-1000:]}")

    tmp_mp4.replace(out_mp4)
    return exact_dur

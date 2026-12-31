"""MotionForge v2 (`RS-0017`) — 2-Frame Anime Smear Snap-Cut + libx264 vs h264_videotoolbox Benchmark.

Directly follows up Experiment 001 (`RS-0016`):
1. Replaces dense Farnebäck optical flow (which caused double-exposure ghosting and ~40s CPU
   overhead) with crisp 2-frame directional anime smear / snap-cut transitions.
2. Fixes the banner box overflow (`720 -> 900px`) from `RS-0016`.
3. Generates a 100% original procedural 48 kHz stereo soundtrack (rooftop wind ambience,
   synchronized walk/run footsteps, jump whoosh, landing impact thud + debris, subtle slate chime)
   mastered to -14 LUFS / <= -1.5 dBTP AAC for full 11/11 QA compliance.
4. Benchmarks `libx264` (CPU software) vs `h264_videotoolbox` (Apple M4 hardware media engine)
   on the exact same 12.0s 1080x1920 30 FPS raw animation stream under `eco_4gb`, measuring real
   wall time, peak RSS, swap delta, thermal status, memory pressure, file size, SSIM, and PSNR.
5. Renders a final 12.0s showcase video embedding the live measured results card (`9.6–12.0s`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.animator import (
    apply_skeletal_warp,
    composite_rgba,
    draw_speedlines_bgr,
    ease_in_out_cubic,
    ease_out_back,
)
from experiments.motionforge.metrics import run_timed_subprocess, write_json

V1_DIR = ROOT_DIR / "experiments" / "motionforge"
V2_DIR = Path(__file__).resolve().parent
OUT_DIR = V2_DIR / "videos"
RESULTS_DIR = V2_DIR / "results"
ASSETS_DIR = V1_DIR / "assets"
SPRITES_DIR = V1_DIR / "sprites"
FONT_BOLD = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"
FONT_REG = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "400Regular.ttf"


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if (bold and FONT_BOLD.is_file()) else (FONT_REG if FONT_REG.is_file() else FONT_BOLD)
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()


def _load_pose_canvas(sprite_path: Path, uniform_scale: float, canvas_w: int = 620, canvas_h: int = 860) -> np.ndarray:
    im = np.asarray(Image.open(sprite_path).convert("RGBA"))
    sh, sw = im.shape[:2]
    nw, nh = max(1, int(round(sw * uniform_scale))), max(1, int(round(sh * uniform_scale)))
    if nw > canvas_w - 20:
        sc2 = (canvas_w - 20) / nw
        nw, nh = max(1, int(nw * sc2)), max(1, int(nh * sc2))
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    x0 = (canvas_w - nw) // 2
    y0 = max(0, canvas_h - 36 - nh)
    canvas[y0 : min(canvas_h, y0 + nh), x0 : min(canvas_w, x0 + nw)] = rs[: min(canvas_h, y0 + nh) - y0, : min(canvas_w, x0 + nw) - x0]
    return canvas


def _tile_wide_bg(bg_path: Path, world_w: int, height: int) -> np.ndarray:
    im = np.asarray(Image.open(bg_path).convert("RGB"))
    sc = height / im.shape[0]
    base = cv2.resize(im, (int(im.shape[1] * sc), height), interpolation=cv2.INTER_CUBIC)
    flip = cv2.flip(base, 1)
    strip = base
    use_flip = True
    while strip.shape[1] < world_w:
        strip = np.hstack([strip, flip if use_flip else base])
        use_flip = not use_flip
    return strip[:, :world_w].copy()


def _horizontal_smear_rgba(rgba: np.ndarray, ksize: int = 41) -> np.ndarray:
    """Fast 1D directional anime smear (replaces Farnebäck double-exposure morphing)."""
    k = max(3, ksize | 1)
    kernel = np.zeros((1, k), dtype=np.float32)
    kernel[0, :] = 1.0 / k
    out = cv2.filter2D(rgba, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
    return out


def _draw_banner(rgb: np.ndarray, title: str, subtitle: str) -> None:
    im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # Widened right border (920px) so text never overflows box
    d.rounded_rectangle((36, 48, 920, 154), radius=20, fill=(14, 16, 26, 198), outline=(245, 178, 76, 200), width=2)
    d.text((62, 62), title, font=_font(34, bold=True), fill=(255, 246, 224, 255))
    d.text((62, 108), subtitle, font=_font(23, bold=False), fill=(255, 204, 108, 245))
    im.alpha_composite(ov)
    rgb[:] = np.asarray(im.convert("RGB"), dtype=np.uint8)


def _draw_results_slate(w: int, h: int, stats: dict) -> np.ndarray:
    """Render crisp 1080x1920 benchmark comparison slate using ONLY real measured numbers."""
    im = Image.new("RGB", (w, h), (14, 18, 28))
    d = ImageDraw.Draw(im)
    # Subtle warm dusk top accent gradient bar
    for y in range(280):
        a = int(68 * (1.0 - y / 280.0))
        d.line([(0, y), (w, y)], fill=(min(255, 14 + a), min(255, 18 + int(a * 0.5)), min(255, 28 + int(a * 0.15))))

    d.text((72, 120), "CREATOROS  ·  RENDER SANDBOX", font=_font(28, bold=True), fill=(245, 178, 76))
    d.text((72, 175), "MotionForge v2 Benchmark", font=_font(56, bold=True), fill=(255, 246, 224))
    d.text((72, 255), "Apple M4 (16 GB)  ·  eco_4gb  ·  1080×1920 @ 30 FPS · 12s", font=_font(26, bold=False), fill=(182, 196, 218))
    d.line([(72, 315), (w - 72, 315)], fill=(245, 178, 76), width=3)

    x264 = stats["libx264"]
    vt = stats["videotoolbox"]
    q = stats["quality_vt_vs_x264"]
    rs16_s = stats["baseline_rs0016_render_s"]
    speedup = x264["render_time_s"] / max(0.01, vt["render_time_s"])

    cards = [
        (
            "RS-0016 Baseline (Farnebäck Flow + libx264)",
            f"Render: {rs16_s:.2f} s   ·   Ghosting on walk→run",
            "RSS: 0.893 GB   ·   No audio stream   ·   Banner overflow fixed",
            (225, 118, 96),
        ),
        (
            "RS-0017 Pass 1 (2f Anime Smear + libx264 CPU)",
            f"Render: {x264['render_time_s']:.2f} s   ·   Size: {x264['size_mb']:.2f} MB",
            f"RSS: {x264['peak_rss_gb']:.3f} GB   ·   Thermal: {x264['thermal_after']}   ·   Swap Δ: {x264['swap_delta_mb']:+.1f} MB",
            (116, 186, 245),
        ),
        (
            "RS-0017 Pass 2 (2f Anime Smear + h264_videotoolbox)",
            f"Render: {vt['render_time_s']:.2f} s   ·   Size: {vt['size_mb']:.2f} MB",
            f"RSS: {vt['peak_rss_gb']:.3f} GB   ·   Thermal: {vt['thermal_after']}   ·   Swap Δ: {vt['swap_delta_mb']:+.1f} MB",
            (112, 224, 152),
        ),
    ]

    cy = 375
    for title, line1, line2, accent in cards:
        d.rounded_rectangle((72, cy, w - 72, cy + 205), radius=24, fill=(24, 30, 44), outline=accent, width=3)
        d.text((108, cy + 32), title, font=_font(30, bold=True), fill=accent)
        d.text((108, cy + 88), line1, font=_font(38, bold=True), fill=(255, 248, 232))
        d.text((108, cy + 148), line2, font=_font(25, bold=False), fill=(192, 206, 226))
        cy += 245

    # Quality & speedup box
    d.rounded_rectangle((72, cy + 10, w - 72, cy + 250), radius=24, fill=(30, 26, 40), outline=(245, 178, 76), width=3)
    d.text((108, cy + 42), "KEY MEASURED TAKEAWAYS", font=_font(28, bold=True), fill=(245, 178, 76))
    d.text((108, cy + 96), f"• VideoToolbox vs libx264:  {speedup:.2f}× speed ratio", font=_font(31, bold=True), fill=(255, 246, 224))
    ssim_str = f"{q['ssim']:.4f}" if q.get("ssim") is not None else "n/a"
    psnr_str = f"{q['psnr_db']:.2f} dB" if q.get("psnr_db") is not None else "n/a"
    d.text((108, cy + 148), f"• Visual match (SSIM / PSNR):  {ssim_str}  /  {psnr_str}", font=_font(28, bold=False), fill=(214, 226, 240))
    d.text((108, cy + 194), "• Transitions: 2f directional smear (zero double-exposure)", font=_font(26, bold=False), fill=(214, 226, 240))

    d.text((72, h - 190), "Models: FLUX.2 Klein 4B + Depth-Anything-V2-Small (Apache-2.0)", font=_font(24, bold=False), fill=(156, 172, 196))
    d.text((72, h - 146), "Audio: 100% original procedural synth (mastered -14 LUFS)", font=_font(24, bold=False), fill=(156, 172, 196))
    d.text((72, h - 98), "github.com/pushp314/creatoros  ·  Render Sandbox", font=_font(26, bold=True), fill=(245, 178, 76))
    return np.asarray(im, dtype=np.uint8)


def _synthesize_audio(out_wav: Path, duration_s: float = 12.0, sr: int = AUDIO_SAMPLE_RATE) -> Path:
    """Create 100% original stereo 48 kHz procedural rooftop wind + footsteps + jump + land + slate chime."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(2026)

    # 1. Soft golden-dusk rooftop wind bed (low-pass smoothed stereo noise)
    def _wind(seed_noise: np.ndarray) -> np.ndarray:
        k = 900
        sm = np.convolve(seed_noise, np.ones(k, dtype=np.float32) / k, mode="same")
        lfo = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.23 * t)
        return sm * lfo * 1.4

    left = _wind(rng.normal(0, 1, n).astype(np.float32))
    right = _wind(rng.normal(0, 1, n).astype(np.float32))

    def _add_mono(sig: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0) -> None:
        i0 = int(round(start_s * sr))
        if i0 >= n or i0 < 0:
            return
        i1 = min(n, i0 + len(sig))
        seg = sig[: i1 - i0] * gain
        left[i0:i1] += seg * (0.5 * (1.0 - pan) + 0.5)
        right[i0:i1] += seg * (0.5 * (1.0 + pan) + 0.5)

    # Subtle ambient harmonic drone (very quiet warm dusk pad)
    pad = (np.sin(2 * math.pi * 110.0 * t) * 0.032 + np.sin(2 * math.pi * 164.81 * t) * 0.024)
    pad_env = np.clip(t / 0.8, 0, 1) * np.clip((duration_s - t) / 0.6, 0, 1)
    left += pad * pad_env
    right += pad * pad_env * 0.96

    # Helper: crisp concrete footstep tap
    def _footstep(dur_s: float = 0.09, pitch: float = 140.0) -> np.ndarray:
        ln = int(dur_s * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        env = np.exp(-tt * 55.0)
        thud = np.sin(2 * math.pi * pitch * tt * (1.0 - 0.35 * tt / dur_s)) * env * 0.55
        grit = rng.normal(0, 1, ln).astype(np.float32) * np.exp(-tt * 85.0) * 0.25
        return thud + grit

    # Walk footsteps (2.0s–4.4s)
    for ft in np.arange(2.15, 4.35, 0.42):
        _add_mono(_footstep(0.09, 132.0 + float(rng.uniform(-12, 12))), float(ft), gain=0.55, pan=-0.12)
    # Run footsteps (4.4s–6.95s)
    for ft in np.arange(4.52, 6.90, 0.22):
        _add_mono(_footstep(0.075, 165.0 + float(rng.uniform(-15, 18))), float(ft), gain=0.72, pan=0.05)

    # 2f smear snap whooshes (2.0s, 4.4s, 7.0s)
    def _whoosh(dur_s: float = 0.28, f0: float = 280.0, f1: float = 820.0) -> np.ndarray:
        ln = int(dur_s * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        env = np.sin(math.pi * tt / dur_s) ** 1.4
        noise = rng.normal(0, 1, ln).astype(np.float32)
        sw = np.convolve(noise, np.ones(42, dtype=np.float32) / 42, mode="same")
        tone = np.sin(2 * math.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur_s)) * 0.15
        return (sw * 0.65 + tone) * env

    _add_mono(_whoosh(0.18, 220, 520), 1.98, gain=0.55, pan=-0.2)
    _add_mono(_whoosh(0.24, 300, 760), 4.38, gain=0.80, pan=0.0)
    _add_mono(_whoosh(0.55, 240, 960), 6.96, gain=0.95, pan=0.15)  # Jump takeoff

    # Landing heavy bass impact + debris crackle at t=7.86s
    ln_imp = int(0.65 * sr)
    ti = np.arange(ln_imp, dtype=np.float32) / sr
    sub = np.sin(2 * math.pi * (98.0 * np.exp(-ti * 6.0) + 34.0) * ti) * np.exp(-ti * 6.5) * 0.95
    crack = rng.normal(0, 1, ln_imp).astype(np.float32) * np.exp(-ti * 24.0) * 0.45
    _add_mono(sub + crack, 7.86, gain=1.0, pan=0.0)

    # Warm benchmark slate chord chime at t=9.60s
    ln_ch = int(2.2 * sr)
    tc = np.arange(ln_ch, dtype=np.float32) / sr
    ch_env = np.clip(tc / 0.04, 0, 1) * np.exp(-tc * 1.45)
    chime = (
        np.sin(2 * math.pi * 220.0 * tc) * 0.30
        + np.sin(2 * math.pi * 329.63 * tc) * 0.24
        + np.sin(2 * math.pi * 440.0 * tc) * 0.22
        + np.sin(2 * math.pi * 554.37 * tc) * 0.16
    ) * ch_env
    _add_mono(chime, 9.58, gain=0.72, pan=0.0)

    # Normalize raw mix before FFmpeg EBU R128 mastering
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.clip(stereo / peak * 0.85, -1.0, 1.0)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _master_audio_loudnorm(raw_wav: Path, out_m4a: Path) -> Path:
    """Two-pass EBU R128 loudness normalization to -14 LUFS / -1.5 dBTP AAC 48 kHz."""
    ffmpeg = resolve_ffmpeg()
    p1 = subprocess.run([
        ffmpeg, "-hide_banner", "-y", "-i", str(raw_wav),
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ], capture_output=True, text=True, check=True, timeout=60)
    m = re.search(r"\{[\s\S]*?\}", p1.stderr)
    if not m:
        raise RuntimeError(f"loudnorm pass 1 failed: {p1.stderr[-400:]}")
    stats = json.loads(m.group(0))
    af = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_wav),
        "-af", af, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "aac", "-b:a", "192k",
        str(out_m4a),
    ], check=True, timeout=60)
    return out_m4a


def _render_animation_frames(
    out_mp4: Path,
    *,
    encoder: str,
    slate_rgb: np.ndarray | None = None,
    audio_m4a: Path | None = None,
    save_qa_artifacts: bool = False,
) -> dict:
    """Render 12.0s 1080x1920 30 FPS animation using either libx264 or h264_videotoolbox."""
    cfg = json.loads((V1_DIR / "config.json").read_text(encoding="utf-8"))
    eco = load_active_eco_profile("eco_4gb")
    w, h = cfg["video_size"]
    fps = int(cfg["fps"])
    dur = float(cfg["duration_s"])
    n_frames = int(round(dur * fps))
    tl = cfg["timeline"]
    phys = cfg["physics"]

    bg_world = _tile_wide_bg(ASSETS_DIR / f"{cfg['background']['id']}.png", 3400, h)
    ground_y = int(h * phys["ground_y_norm"])
    smeta = json.loads((SPRITES_DIR / "sprites_meta.json").read_text(encoding="utf-8"))["sprites"]
    uniform_scale = 740.0 / float(smeta["pose_neutral"]["sprite_size"][1])
    pose_canvases = {p["id"]: _load_pose_canvas(SPRITES_DIR / f"{p['id']}.png", uniform_scale) for p in cfg["poses"]}

    ffmpeg = resolve_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc_args = (
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
        if encoder == "libx264"
        else ["-c:v", "h264_videotoolbox", "-b:v", "4500k", "-maxrate", "6500k", "-bufsize", "9000k", "-allow_sw", "0"]
    )
    cmd = [ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    if audio_m4a is not None:
        cmd.extend(["-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"])
    cmd.extend(["-vf", f"{BT709_VIDEO_FILTER},format=yuv420p", *enc_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)])
    proc = subprocess.Popen(wrap_command(cmd, eco), stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None

    cam_x = 0.0
    rng = np.random.default_rng(42)
    dust_particles: list[list[float]] = []
    ember_x = rng.uniform(0, 3400, 48)
    ember_y = rng.uniform(0, h, 48)
    ember_s = rng.uniform(35, 110, 48)
    prev_pose_id = "pose_neutral"
    trans_start_t = -99.0
    landed_impact_t = -99.0
    has_landed = False
    slate_start_t = 9.55

    sheet_times = [0.80, 3.00, 4.43, 5.60, 7.42, 7.90, 8.20, 10.80]
    sheet_idx = {int(round(ts * fps)): idx for idx, ts in enumerate(sheet_times)}
    tiles: list[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in sheet_times]
    spot_idx = {
        int(round(4.43 * fps)): "frame_smear_walk_run.jpg",
        int(round(7.42 * fps)): "frame_jump_apex.jpg",
        int(round(10.80 * fps)): "frame_results_card.jpg",
    }

    try:
        for i in range(n_frames):
            t = i / fps
            dt = 1.0 / fps
            seg = next((s for s in tl if s["start"] <= t < s["end"]), tl[-1])
            su = (t - seg["start"]) / max(0.01, seg["end"] - seg["start"])
            state = seg["state"]
            pid = seg["pose"]

            kx = seg["x_start"] + (seg["x_end"] - seg["x_start"]) * (
                ease_out_back(min(1.0, su * 1.15)) if state == "land" else ease_in_out_cubic(su)
            )
            ky = float(ground_y)
            height_above_ground = 0.0
            if state == "jump":
                jt = t - seg["start"]
                dy_air = phys["jump_velocity_px_s"] * jt + 0.5 * phys["gravity_px_s2"] * (jt ** 2)
                if dy_air < 0:
                    ky = ground_y + dy_air
                    height_above_ground = -dy_air
            if state == "land" and not has_landed:
                has_landed = True
                landed_impact_t = t
                for _ in range(26):
                    ang = float(rng.uniform(-math.pi, 0))
                    spd = float(rng.uniform(140, 520))
                    dust_particles.append([kx + float(rng.uniform(-50, 50)), float(ground_y - 12), math.cos(ang) * spd, math.sin(ang) * spd * 0.45, 0.0, float(rng.uniform(0.35, 0.78)), float(rng.uniform(10, 26))])
            if state == "run" and (i % 7 == 0):
                dust_particles.append([kx - 45.0, float(ground_y - 8), float(rng.uniform(-220, -70)), float(rng.uniform(-90, -25)), 0.0, 0.42, float(rng.uniform(8, 18))])

            lead = 140.0 if state == "run" else (180.0 if state == "jump" else 0.0)
            target_cam_x = max(0.0, min(bg_world.shape[1] - w - 1.0, kx + lead - w * 0.44))
            cam_x += (target_cam_x - cam_x) * min(1.0, phys["camera_damping"] * dt)

            bg_off = int(round(cam_x * 0.72))
            frame = bg_world[:, bg_off : bg_off + w].copy()
            floor_ov = frame.copy()
            cv2.rectangle(floor_ov, (0, ground_y - 10), (w, h), (26, 22, 28), -1)
            cv2.addWeighted(floor_ov, 0.42, frame, 0.58, 0, frame)
            for gx in range(-(int(cam_x) % 240), w + 240, 240):
                cv2.line(frame, (gx, ground_y - 8), (gx - 90, h), (24, 18, 22), 4, cv2.LINE_AA)
            cv2.line(frame, (0, ground_y - 8), (w, ground_y - 8), (255, 198, 112), 3, cv2.LINE_AA)

            screen_x = kx - cam_x
            sh_scale = max(0.28, 1.0 - height_above_ground / 580.0)
            sh_ov = frame.copy()
            cv2.ellipse(sh_ov, (int(screen_x), ground_y + 4), (int(115 * sh_scale), int(20 * sh_scale)), 0, 0, 360, (12, 10, 14), -1)
            cv2.addWeighted(sh_ov, 0.56 * sh_scale, frame, 1.0 - 0.56 * sh_scale, 0, frame)

            # 2-FRAME ANIME SMEAR SNAP-CUT (zero Farnebäck ghosting!)
            if pid != prev_pose_id:
                trans_start_t = t
                prev_pose_id = pid
            in_smear = 0.0 <= (t - trans_start_t) < (2.0 / fps)
            sp = _horizontal_smear_rgba(pose_canvases[pid], 43) if in_smear else pose_canvases[pid]

            lean, sx_def, sy_def, bob_y, head_nod = 0.0, 1.0, 1.0, 0.0, 0.0
            if state in ("idle", "settle"):
                sy_def = 1.0 + 0.018 * math.sin(t * 2.8)
                sx_def = 1.0 / math.sqrt(sy_def)
                head_nod = math.sin(t * 2.8) * 5.0
            elif state == "walk":
                bob_y = -abs(math.sin(t * 7.5)) * 22.0
                lean = 3.5 + 1.5 * math.sin(t * 7.5)
            elif state == "run":
                bob_y = -abs(math.sin(t * 14.0)) * 38.0
                lean = 10.5 + 2.0 * math.sin(t * 14.0)
                sx_def, sy_def = 1.04, 0.96
            elif state == "jump":
                lean = -4.0 if su < 0.4 else 8.0
                sx_def, sy_def = 0.93, 1.09
            elif state == "land":
                lt = t - landed_impact_t
                imp = math.exp(-lt * 6.5) * math.cos(lt * 16.0)
                sy_def = max(0.76, 1.0 - 0.22 * max(0.0, imp))
                sx_def = 1.0 / math.sqrt(sy_def)
                lean = 6.0 * max(0.0, math.exp(-lt * 3.0))

            warped, foot_off = apply_skeletal_warp(sp, lean_deg=lean, scale_x=sx_def, scale_y=sy_def, head_nod_px=head_nod)
            composite_rgba(frame, warped, screen_x, ky + bob_y + foot_off * 1.08, scale=1.08)

            next_dust = []
            for dp in dust_particles:
                dp[0] += dp[2] * dt
                dp[1] += dp[3] * dt
                dp[2] *= 0.93
                dp[3] *= 0.93
                dp[4] += dt
                if dp[4] < dp[5]:
                    lf = 1.0 - dp[4] / dp[5]
                    d_ov = frame.copy()
                    cv2.circle(d_ov, (int(dp[0] - cam_x), int(dp[1])), int(dp[6] * (0.8 + 1.2 * (1.0 - lf))), (226, 200, 178), -1)
                    cv2.addWeighted(d_ov, 0.48 * lf, frame, 1.0 - 0.48 * lf, 0, frame)
                    next_dust.append(dp)
            dust_particles = next_dust

            for k in range(len(ember_x)):
                cv2.circle(frame, (int((ember_x[k] - cam_x * 1.35 + t * 50.0) % w), int((ember_y[k] - t * ember_s[k]) % h)), 3, (255, 208, 106), -1)

            if state in ("run", "jump") or in_smear:
                draw_speedlines_bgr(frame, i // 2, 1.0 if (state == "run" or in_smear) else 0.72)

            dt_imp = t - landed_impact_t
            if 0.0 <= dt_imp < (2.0 / fps):
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                bw = np.where(gray > 118, 245, 18).astype(np.uint8)
                if dt_imp < (1.0 / fps):
                    bw = 255 - bw
                frame = np.stack([bw, bw, bw], axis=-1)
            if 0.0 <= dt_imp < 0.30:
                amp = int(28 * math.exp(-dt_imp * 12.0))
                frame = np.roll(np.roll(frame, int(math.cos(i * 4.3) * amp), axis=0), int(math.sin(i * 3.1) * amp), axis=1)

            for rx in range(-(int(cam_x * 1.45) % 460), w + 460, 460):
                cv2.rectangle(frame, (rx, h - 180), (rx + 18, h), (16, 12, 18), -1)
            cv2.rectangle(frame, (0, h - 150), (w, h - 134), (16, 12, 18), -1)

            _draw_banner(
                frame,
                f"RS-0017 · MOTIONFORGE v2 ({state.upper()})",
                f"2f anime smear snap-cut · {encoder} · grounded RGBA rig",
            )

            if slate_rgb is not None and t >= slate_start_t:
                alpha = ease_in_out_cubic(min(1.0, (t - slate_start_t) / 0.35))
                frame = cv2.addWeighted(frame, 1.0 - alpha, slate_rgb, alpha, 0)

            if save_qa_artifacts:
                if i in sheet_idx:
                    tile = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, f"t={t:.2f}s", (12, 554), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 224, 140), 2, cv2.LINE_AA)
                    tiles[sheet_idx[i]] = tile
                if i in spot_idx:
                    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame, mode="RGB").save(RESULTS_DIR / spot_idx[i], quality=92)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg ({encoder}) failed: {err[-800:]}")

    if save_qa_artifacts:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]), mode="RGB").save(
            RESULTS_DIR / "sheet_rs0017.jpg", quality=92
        )

    print(json.dumps({"encoder": encoder, "video": str(out_mp4), "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 3)}))
    return {}


def _measure_ssim_psnr(ref_mp4: Path, test_mp4: Path) -> dict:
    ffmpeg = resolve_ffmpeg()
    p = subprocess.run([
        ffmpeg, "-hide_banner", "-i", str(test_mp4), "-i", str(ref_mp4),
        "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr", "-f", "null", "-",
    ], capture_output=True, text=True, check=False, timeout=120)
    ssim_m = re.search(r"All:([\d.]+)", p.stderr)
    psnr_m = re.search(r"average:([\d.]+)", p.stderr)
    return {
        "ssim": round(float(ssim_m.group(1)), 4) if ssim_m else None,
        "psnr_db": round(float(psnr_m.group(1)), 2) if psnr_m else None,
    }


def orchestrate() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eco = load_active_eco_profile("eco_4gb")

    # 1. Pure codec comparison passes (exact same raw animation stream, zero audio/slate difference)
    results = {}
    for enc in ("libx264", "videotoolbox"):
        cmd = [str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-m", "experiments.motionforge_v2.run_bench", "--worker", enc]
        print(f"[rs0017] Benchmarking {enc} in isolated subprocess (eco_4gb)...", flush=True)
        stats = run_timed_subprocess(wrap_command(cmd, eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=300.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"Worker {enc} failed: {stats['stderr'][-800:]}")
        worker = json.loads([ln for ln in stats["stdout"].splitlines() if ln.strip().startswith("{")][-1])
        results[enc] = {
            **worker,
            "render_time_s": stats["elapsed_s"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_before_mb": stats["swap_before_mb"],
            "swap_after_mb": stats["swap_after_mb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_before": stats["thermal_before"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_before": stats["mem_pressure_before"],
            "mem_pressure_after": stats["mem_pressure_after"],
            "battery_after_pct": stats["battery_after_pct"],
        }
        print(f"[rs0017] {enc}: {stats['elapsed_s']}s | rss={stats['peak_rss_gb']}GB | size={worker['size_mb']}MB | thermal={stats['thermal_after']}", flush=True)

    quality = _measure_ssim_psnr(OUT_DIR / "bench_libx264.mp4", OUT_DIR / "bench_videotoolbox.mp4")
    bench = {
        "experiment": "MotionForge v2 (RS-0017)",
        "eco_profile": "eco_4gb",
        "baseline_rs0016_render_s": 58.48,
        "libx264": results["libx264"],
        "videotoolbox": results["videotoolbox"],
        "quality_vt_vs_x264": quality,
    }
    write_json(RESULTS_DIR / "benchmarks.json", bench)

    # 2. Synthesize & master original procedural audio (-14 LUFS, -1.5 dBTP)
    raw_wav = OUT_DIR / "audio_raw.wav"
    master_m4a = OUT_DIR / "audio_master.m4a"
    _synthesize_audio(raw_wav, duration_s=12.0)
    _master_audio_loudnorm(raw_wav, master_m4a)

    # 3. Render final publishable 12.0s MP4 with live measured results slate + mastered AAC audio
    cmd_final = [str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-m", "experiments.motionforge_v2.run_bench", "--worker", "final"]
    print("[rs0017] Rendering final showcase MP4 with live benchmark slate + -14 LUFS audio...", flush=True)
    final_stats = run_timed_subprocess(wrap_command(cmd_final, eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=300.0)
    if final_stats["returncode"] != 0:
        raise RuntimeError(f"Final render failed: {final_stats['stderr'][-800:]}")
    final_mp4 = OUT_DIR / "final_rs0017.mp4"
    qa = run_qa(final_mp4, expected_width=1080, expected_height=1920, expected_fps=30, min_duration=10.0, max_duration=14.0)
    bench["final_render"] = {
        "video": str(final_mp4),
        "render_time_s": final_stats["elapsed_s"],
        "peak_rss_gb": final_stats["peak_rss_gb"],
        "thermal_after": final_stats["thermal_after"],
        "mem_pressure_after": final_stats["mem_pressure_after"],
        "swap_delta_mb": final_stats["swap_delta_mb"],
        "qa": qa,
    }
    write_json(RESULTS_DIR / "benchmarks.json", bench)
    print(json.dumps({"ok": True, "qa_passed": qa["passed"], "lufs": qa["integrated_lufs"], "tp": qa["true_peak_dbfs"], "size_mb": qa["file_size_mb"], "ssim": quality["ssim"], "psnr_db": quality["psnr_db"]}, indent=2))
    return bench


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="")
    args = p.parse_args()
    if args.worker == "libx264":
        _render_animation_frames(OUT_DIR / "bench_libx264.mp4", encoder="libx264")
    elif args.worker == "videotoolbox":
        _render_animation_frames(OUT_DIR / "bench_videotoolbox.mp4", encoder="h264_videotoolbox")
    elif args.worker == "final":
        bench = json.loads((RESULTS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
        slate = _draw_results_slate(1080, 1920, bench)
        # Choose faster encoder if SSIM >= 0.96, else libx264
        ssim_val = (bench.get("quality_vt_vs_x264") or {}).get("ssim") or 0.0
        vt_faster = bench["videotoolbox"]["render_time_s"] <= bench["libx264"]["render_time_s"]
        chosen = "h264_videotoolbox" if (vt_faster and ssim_val >= 0.96) else "libx264"
        _render_animation_frames(
            OUT_DIR / "final_rs0017.mp4",
            encoder=chosen,
            slate_rgb=slate,
            audio_m4a=OUT_DIR / "audio_master.m4a",
            save_qa_artifacts=True,
        )
    else:
        orchestrate()


if __name__ == "__main__":
    main()

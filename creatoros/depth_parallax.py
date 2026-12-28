"""2.5D Depth Parallax + Depth-Split Rain Demo Generator (runs inside .venv-mflux).

Uses Depth-Anything-V2-Small-hf (~99 MB, Apache 2.0) on Apple MPS + OpenCV sub-pixel remap
to turn a flat anime still into a real 3D gliding camera shot with:
- Foreground character shifting faster than background city skyline
- Rain streaks layered BOTH behind AND in front of the foreground subject!
- Side-by-side comparison MP4: FLAT ZOOM (old) vs. 2.5D DEPTH PARALLAX (new)!
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
FFMPEG = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def estimate_depth(image_path: Path) -> np.ndarray:
    """Return normalized float32 depth map (0.0=far, 1.0=close) at image resolution."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[depth] Loading {DEPTH_MODEL_ID} on {device}...", flush=True)
    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(device).eval()

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.predicted_depth
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy()

    d_min, d_max = float(pred.min()), float(pred.max())
    depth = (pred - d_min) / max(1e-6, d_max - d_min)
    # Soft blur suppresses jagged edge stretching during 3D warp
    depth = cv2.GaussianBlur(depth.astype(np.float32), (25, 25), 0)
    print(f"[depth] Estimated depth in {time.perf_counter() - t0:.2f}s ({w}x{h})", flush=True)
    return depth


def _draw_rain_layer(frame: np.ndarray, t: float, streaks: np.ndarray, alpha: float, thickness: int) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for sx, sy, spd, length in streaks:
        x = int((sx + t * 70) % (w + 40) - 20)
        y = int((sy + t * spd) % (h + 120) - 60)
        x2 = int(x - length * 0.14)
        y2 = int(y + length)
        cv2.line(overlay, (x, y), (x2, y2), (245, 225, 195), thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def render_comparison(
    image_path: Path,
    out_mp4: Path,
    *,
    duration_s: float = 3.5,
    fps: int = 30,
    panel_w: int = 540,
    panel_h: int = 960,
) -> Path:
    """Render side-by-side 1080x960 MP4: LEFT = Flat 2D Zoom, RIGHT = 2.5D Depth Parallax + Layered Rain."""
    src_bgr = cv2.imread(str(image_path))
    if src_bgr is None:
        raise FileNotFoundError(image_path)
    src_bgr = cv2.resize(src_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    depth = estimate_depth(image_path)
    depth = cv2.resize(depth, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

    # Save visual depth map preview alongside video
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    depth_vis = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(out_mp4.parent / "depth_map.jpg"), depth_vis)

    # Soft foreground mask so background rain passes BEHIND the hero!
    fg_mask = np.clip((depth - 0.52) / 0.18, 0.0, 1.0)[:, :, None]

    rng = np.random.default_rng(42)
    bg_rain = np.column_stack([rng.uniform(0, panel_w, 55), rng.uniform(0, panel_h, 55), rng.uniform(550, 820, 55), rng.uniform(18, 34, 55)])
    fg_rain = np.column_stack([rng.uniform(0, panel_w, 28), rng.uniform(0, panel_h, 28), rng.uniform(950, 1300, 28), rng.uniform(34, 62, 28)])

    yy, xx = np.mgrid[0:panel_h, 0:panel_w].astype(np.float32)
    cx, cy = panel_w * 0.5, panel_h * 0.45
    n_frames = int(duration_s * fps)

    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{panel_w * 2}x{panel_h}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            u = i / max(1, n_frames - 1)
            t = i / fps
            # LEFT: Old flat 2D zoom
            z_flat = 1.0 + 0.12 * u
            cw, ch = int(panel_w / z_flat), int(panel_h / z_flat)
            x0, y0 = (panel_w - cw) // 2, int((panel_h - ch) * 0.42)
            left = cv2.resize(src_bgr[y0 : y0 + ch, x0 : x0 + cw], (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
            _draw_rain_layer(left, t, fg_rain, 0.25, 1)

            # RIGHT: 2.5D Depth Parallax (smooth subtle dolly + forward depth push, zero cheek wiggle!)
            pan_x = np.sin(u * np.pi * 2.0) * 10.0
            push_z = 0.08 * u
            base_zoom = 1.10  # slight safety crop hides edge stretching
            scale_map = base_zoom + push_z * (0.55 + 0.65 * depth)
            map_x = cx + (xx - cx) / scale_map - pan_x * (depth - 0.35)
            map_y = cy + (yy - cy) / scale_map - np.cos(u * np.pi * 2.0) * 4.0 * (depth - 0.35)

            warped = cv2.remap(src_bgr, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            warped_mask = cv2.remap(fg_mask[:, :, 0], map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[:, :, None]

            # Layer 1: Background rain drifts BEHIND the hero!
            bg_with_rain = warped.copy()
            _draw_rain_layer(bg_with_rain, t, bg_rain, 0.32, 1)
            right = (warped * warped_mask + bg_with_rain * (1.0 - warped_mask)).astype(np.uint8)
            # Layer 2: Closer fast rain streaks drift IN FRONT of the hero!
            _draw_rain_layer(right, t, fg_rain, 0.34, 2)

            # Crisp labels
            cv2.rectangle(left, (16, 18), (275, 62), (10, 12, 18), -1)
            cv2.putText(left, "BEFORE: FLAT ZOOM", (28, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (200, 205, 220), 2, cv2.LINE_AA)
            cv2.rectangle(right, (16, 18), (345, 62), (10, 12, 18), -1)
            cv2.putText(right, "AFTER: 2.5D PARALLAX", (28, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (100, 235, 255), 2, cv2.LINE_AA)

            both = np.concatenate([left, right], axis=1)
            cv2.line(both, (panel_w, 0), (panel_w, panel_h), (255, 255, 255), 2)
            proc.stdin.write(both.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg parallax failed: {err}")
    print(f"[parallax] Saved demo: {out_mp4}", flush=True)
    return out_mp4


def render_parallax_clip(
    image_path: Path,
    out_mp4: Path,
    duration_s: float,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    motion: str = "zoom_in_fast",
    rain: bool = False,
    shake: bool = False,
    flicker: bool = False,
    impact_flash: bool = False,
    work_scale: float = 0.5,
) -> Path:
    """Render a full 1080x1920 30 FPS 2.5D depth-parallax shot (low compute, smooth 3D shift)."""
    src_full = cv2.imread(str(image_path))
    if src_full is None:
        raise FileNotFoundError(image_path)
    src_full = cv2.resize(src_full, (width, height), interpolation=cv2.INTER_CUBIC)
    depth = estimate_depth(image_path)
    depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)

    # Soft foreground mask so far rain passes behind the hero
    fg_mask = np.clip((depth - 0.50) / 0.20, 0.0, 1.0)[:, :, None].astype(np.float32)

    rng = np.random.default_rng(abs(hash(image_path.name)) % 9999)
    bg_rain = np.column_stack([rng.uniform(0, width, 60), rng.uniform(0, height, 60), rng.uniform(900, 1300, 60), rng.uniform(28, 52, 60)])
    fg_rain = np.column_stack([rng.uniform(0, width, 30), rng.uniform(0, height, 30), rng.uniform(1450, 1950, 30), rng.uniform(46, 84, 30)])

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.5, height * 0.45
    n_frames = max(1, int(round(duration_s * fps)))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            u = i / max(1, n_frames - 1)
            t = i / fps
            if motion == "zoom_out_slow":
                base_z = 1.16 - 0.08 * u
                pan_x = np.sin(u * np.pi) * 14.0
                pan_y = -6.0 * u
            elif motion == "pan_down":
                base_z = 1.12
                pan_x = np.sin(u * np.pi) * 10.0
                pan_y = (u - 0.5) * 26.0
            elif motion == "snap_zoom":
                eased = 1.0 - (1.0 - min(1.0, u * 1.4)) ** 3
                base_z = 1.08 + 0.14 * eased
                pan_x = np.sin(u * np.pi * 2.0) * 12.0
                pan_y = -10.0 * eased
            else:  # zoom_in_fast
                base_z = 1.08 + 0.09 * u
                pan_x = np.sin(u * np.pi * 2.0) * 16.0
                pan_y = -np.cos(u * np.pi * 2.0) * 6.0

            sx = float(np.sin(t * 48.0) * 6.0) if shake else 0.0
            sy = float(np.cos(t * 39.0) * 5.0) if shake else 0.0

            scale_map = base_z + 0.05 * (depth - 0.4)
            map_x = cx + (xx - cx) / scale_map - pan_x * (depth - 0.35) + sx
            map_y = cy + (yy - cy) / scale_map - pan_y * (depth - 0.35) + sy

            warped = cv2.remap(src_full, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if rain:
                wmask = cv2.remap(fg_mask[:, :, 0], map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[:, :, None]
                bg_r = warped.copy()
                _draw_rain_layer(bg_r, t, bg_rain, 0.28, 1)
                frame = (warped * wmask + bg_r * (1.0 - wmask)).astype(np.uint8)
                _draw_rain_layer(frame, t, fg_rain, 0.30, 2)
            else:
                frame = warped

            if flicker and (i % 13 in (0, 1)):
                frame = cv2.convertScaleAbs(frame, alpha=0.72, beta=0)
            if impact_flash and i < 2:
                frame = cv2.addWeighted(frame, 0.45, np.full_like(frame, 245), 0.55, 0)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg parallax clip failed: {err}")
    return out_mp4


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", default="compare", choices=["compare", "clip"])
    p.add_argument("--duration", type=float, default=3.0)
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--motion", default="zoom_in_fast")
    p.add_argument("--rain", action="store_true")
    p.add_argument("--shake", action="store_true")
    p.add_argument("--flicker", action="store_true")
    p.add_argument("--impact-flash", action="store_true")
    args = p.parse_args()
    if args.mode == "clip":
        render_parallax_clip(
            args.image, args.out, args.duration,
            width=args.width, height=args.height, fps=args.fps,
            motion=args.motion, rain=args.rain, shake=args.shake,
            flicker=args.flicker, impact_flash=args.impact_flash,
        )
    else:
        render_comparison(args.image, args.out)


if __name__ == "__main__":
    main()

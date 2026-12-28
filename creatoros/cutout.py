"""Foreground cutout compositing (BiRefNet_lite-ONNX, MIT) + Kinetic Text-Behind-Hero.

Runs directly inside `.venv-core` via `onnxruntime` (zero PyTorch needed!).
- Downloads/uses `onnx-community/BiRefNet_lite-ONNX` (~224 MB fp32, MIT, ungated)
- Caches crisp RGBA cutouts by image SHA-1 under `assets/cutouts/` for 0s reuse
- Renders 1080x1920 30 FPS multi-plane clips:
    1. Blurred atmospheric background drifting slowly
    2. Far rain streaks
    3. Bold kinetic title text BEHIND the hero (glow + elastic pop-in!)
    4. Sharp BiRefNet foreground hero cutout shifting faster (true 2.5D separation!)
    5. Foreground fast rain + optional flicker / 2-frame impact flash
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from creatoros.config import BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg

BIREFNET_REPO = "onnx-community/BiRefNet_lite-ONNX"
BIREFNET_FILES = ("onnx/model.onnx", "onnx/model_fp16.onnx")
CUTOUT_CACHE_DIR = ROOT_DIR / "assets" / "cutouts"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"

_ort_session = None
_ort_dtype = np.float32


def _find_cached_file() -> str | None:
    folder = HF_HUB / f"models--{BIREFNET_REPO.replace('/', '--')}" / "snapshots"
    if not folder.is_dir():
        return None
    for fname in BIREFNET_FILES:
        if any((p / fname).is_file() for p in folder.iterdir()):
            return fname
    return None


def is_birefnet_cached() -> bool:
    return _find_cached_file() is not None


def _get_session():
    global _ort_session, _ort_dtype
    if _ort_session is not None:
        return _ort_session
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    fname = _find_cached_file() or BIREFNET_FILES[1]
    model_path = hf_hub_download(BIREFNET_REPO, fname, local_files_only=is_birefnet_cached())
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # CPUExecutionProvider on Apple Silicon uses accelerated NEON/AMX kernels reliably
    _ort_session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_type = _ort_session.get_inputs()[0].type
    _ort_dtype = np.float16 if "float16" in inp_type else np.float32
    return _ort_session


def is_depth_fallback_cached() -> bool:
    folder = HF_HUB / "models--depth-anything--Depth-Anything-V2-Small-hf" / "snapshots"
    return folder.is_dir() and any(folder.iterdir())


def is_cutout_ready() -> bool:
    return is_birefnet_cached() or is_depth_fallback_cached()


def _extract_via_depth_fallback(image_path: Path, out_png: Path) -> Path:
    """Offline Apache-2.0 fallback using cached Depth-Anything-V2-Small-hf on Apple MPS."""
    mflux_py = ROOT_DIR / ".venv-mflux" / "bin" / "python"
    code = (
        "import sys, cv2, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image, ImageFilter\n"
        "from creatoros.depth_parallax import estimate_depth\n"
        "src_p, dst_p = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "d = estimate_depth(src_p)\n"
        "# Adaptive foreground threshold + morphological hole-fill keeps faces 100% solid opaque\n"
        "thr = float(np.clip(np.percentile(d, 46), 0.30, 0.54))\n"
        "raw = np.clip((d - thr) / 0.055, 0.0, 1.0)\n"
        "mask_u8 = (raw * 255.0).astype(np.uint8)\n"
        "k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))\n"
        "mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)\n"
        "mask_u8 = cv2.GaussianBlur(mask_u8, (5, 5), 0)\n"
        "img = Image.open(src_p).convert('RGBA')\n"
        "alpha = Image.fromarray(mask_u8, mode='L').resize(img.size, Image.Resampling.BICUBIC)\n"
        "img.putalpha(alpha)\n"
        "img.save(dst_p, format='PNG')\n"
    )
    import os
    res = subprocess.run(
        [str(mflux_py), "-c", code, str(image_path), str(out_png)],
        cwd=str(ROOT_DIR), env={**os.environ, "HF_HUB_DISABLE_XET": "1"},
        capture_output=True, text=True, timeout=90, check=False,
    )
    if res.returncode != 0 or not out_png.is_file():
        raise RuntimeError(f"Depth cutout fallback failed: {res.stderr[-500:]}")
    return out_png


def extract_foreground_rgba(image_path: Path, *, force: bool = False) -> Path:
    """Extract cached RGBA foreground cutout (BiRefNet-lite ONNX if cached, else local Depth-Anything MPS)."""
    CUTOUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data = image_path.read_bytes()
    sha = hashlib.sha1(data).hexdigest()[:14]
    use_biref = is_birefnet_cached()
    prefix = "biref" if use_biref else "depthfg"
    out_png = CUTOUT_CACHE_DIR / f"{prefix}_{sha}.png"
    if not force and out_png.is_file() and out_png.stat().st_size > 2000:
        return out_png

    if not use_biref:
        if not is_depth_fallback_cached():
            raise RuntimeError("Neither BiRefNet-lite ONNX nor Depth-Anything-V2-Small is cached locally.")
        t0 = time.perf_counter()
        _extract_via_depth_fallback(image_path, out_png)
        logger.info(f"[cutout] Depth-Anything fallback extracted {image_path.name} -> {out_png.name} in {time.perf_counter() - t0:.2f}s")
        return out_png

    t0 = time.perf_counter()
    session = _get_session()
    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size

    inp = session.get_inputs()[0]
    shape = inp.shape
    ih = int(shape[2]) if isinstance(shape[2], int) else 1024
    iw = int(shape[3]) if isinstance(shape[3], int) else 1024

    resized = img.resize((iw, ih), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = ((arr - mean) / std).transpose(2, 0, 1)[None, :, :, :].astype(_ort_dtype)

    logits = session.run(None, {inp.name: arr})[0].astype(np.float32)
    # Clip logits before exp to avoid overflow warnings
    logits = np.clip(logits, -30.0, 30.0)
    mask = 1.0 / (1.0 + np.exp(-logits))
    alpha_u8 = np.clip(mask[0, 0] * 255.0, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.BICUBIC)
    # Soft micro-feather suppresses stair-stepping on anime ink lines
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=0.8))

    rgba = img.convert("RGBA")
    rgba.putalpha(alpha_img)
    rgba.save(out_png, format="PNG")
    logger.info(f"[cutout] BiRefNet extracted {image_path.name} -> {out_png.name} in {time.perf_counter() - t0:.2f}s")
    return out_png


def _load_title_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/SFNSDisplay.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _parse_hex_rgb(val: str | None) -> tuple[int, int, int]:
    s = (val or "#38bdf8").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return (56, 189, 248)


def _cover_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    sr = img.width / img.height
    tr = target_w / target_h
    if sr > tr:
        nh = target_h
        nw = int(round(target_h * sr))
    else:
        nw = target_w
        nh = int(round(target_w / sr))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (nw - target_w) // 2
    oy = (nh - target_h) // 2
    return resized.crop((ox, oy, ox + target_w, oy + target_h))


def _render_text_layer(
    text: str,
    width: int,
    height: int,
    *,
    color_rgb: tuple[int, int, int] = (56, 189, 248),
    y_ratio: float = 0.19,
    scale: float = 1.0,
    alpha_mult: float = 1.0,
) -> Image.Image:
    """Render bold glowing kinetic title text positioned behind the hero's head/shoulders."""
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    clean = text.strip().upper()
    if not clean or alpha_mult <= 0.01:
        return layer

    lines = clean.split("\n")
    if len(lines) == 1 and len(clean) > 10 and " " in clean:
        words = clean.split()
        mid = max(1, len(words) // 2)
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]

    base_size = int(min(220, max(110, (width * 0.90) / max(4, max(len(ln) for ln in lines)) * 1.48)) * scale)
    font = _load_title_font(max(40, base_size))
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    td = ImageDraw.Draw(layer)

    line_h = int(base_size * 1.02)
    total_h = line_h * len(lines)
    y0 = int(height * y_ratio - total_h * 0.5)
    a_fill = int(245 * max(0.0, min(1.0, alpha_mult)))
    a_glow = int(170 * max(0.0, min(1.0, alpha_mult)))

    for i, ln in enumerate(lines):
        bbox = td.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        x = (width - tw) // 2
        y = y0 + i * line_h
        # Soft dark drop + colored outer glow for instant separation on bright or dark anime skies
        gd.text((x, y + 8), ln, font=font, fill=(0, 0, 0, a_glow))
        gd.text((x, y), ln, font=font, fill=(*color_rgb, a_glow))
        td.text((x, y), ln, font=font, fill=(248, 250, 252, a_fill), stroke_width=4, stroke_fill=(*color_rgb, int(a_fill * 0.72)))

    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    return Image.alpha_composite(glow, layer)


def _draw_rain_pil(width: int, height: int, t: float, streaks: np.ndarray, alpha: int, line_w: int) -> Image.Image:
    ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for sx, sy, spd, ln in streaks:
        x = float((sx - t * 140.0) % (width + 120) - 60)
        y = float((sy + t * spd) % (height + 160) - 80)
        d.line([(x, y), (x - ln * 0.14, y + ln)], fill=(210, 235, 255, alpha), width=line_w)
    return ov


def render_cutout_preview(
    image_path: Path,
    out_composite_jpg: Path,
    *,
    title_behind: str = "3:04 AM",
    title_color: str = "#38bdf8",
    width: int = 1080,
    height: int = 1920,
    y_ratio: float = 0.19,
) -> dict:
    """Create both a cached BiRefNet RGBA cutout and a crisp text-behind-hero composite preview."""
    cutout_path = extract_foreground_rgba(image_path)
    src_rgb = _cover_resize(Image.open(image_path).convert("RGB"), width, height)
    fg_rgba = _cover_resize(Image.open(cutout_path).convert("RGBA"), width, height)

    # Subtle depth separation on background so hero & kinetic title pop cleanly
    bg = src_rgb.filter(ImageFilter.GaussianBlur(radius=3.2))
    bg = ImageEnhance.Brightness(bg).enhance(0.76)
    canvas = bg.convert("RGBA")

    # Layer 2: Bold glowing title BEHIND the hero cutout
    txt = _render_text_layer(title_behind, width, height, color_rgb=_parse_hex_rgb(title_color), y_ratio=y_ratio)
    canvas = Image.alpha_composite(canvas, txt)

    # Layer 3: Sharp BiRefNet foreground hero cutout on top!
    canvas = Image.alpha_composite(canvas, fg_rgba)

    out_composite_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_composite_jpg, format="JPEG", quality=92)
    backend_lbl = "MIT (onnx-community/BiRefNet_lite-ONNX)" if is_birefnet_cached() else "Apache-2.0 (Depth-Anything-V2-Small MPS fallback; download BiRefNet in System → Models for hair-fine matting)"
    return {
        "cutout_png": str(cutout_path),
        "composite_jpg": str(out_composite_jpg),
        "title_behind": title_behind,
        "license": backend_lbl,
    }


def render_cutout_title_clip(
    image_path: Path,
    out_mp4: Path,
    duration_s: float,
    *,
    title_behind: str = "",
    title_color: str = "#38bdf8",
    y_ratio: float = 0.19,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    rain: bool = False,
    shake: bool = False,
    flicker: bool = False,
    impact_flash: bool = False,
) -> float:
    """Render a multi-plane 1080x1920 30 FPS shot: bg -> far rain -> text-behind-hero -> BiRefNet hero -> fg rain."""
    ffmpeg = resolve_ffmpeg()
    cutout_path = extract_foreground_rgba(image_path)

    # Pre-scale oversized layers so parallax shifts never reveal black edges
    bg_w, bg_h = int(width * 1.12), int(height * 1.12)
    fg_w, fg_h = int(width * 1.18), int(height * 1.18)

    bg_base = _cover_resize(Image.open(image_path).convert("RGB"), bg_w, bg_h)
    bg_base = ImageEnhance.Brightness(bg_base.filter(ImageFilter.GaussianBlur(radius=2.6))).enhance(0.80)
    fg_base = _cover_resize(Image.open(cutout_path).convert("RGBA"), fg_w, fg_h)

    rng = np.random.default_rng(abs(hash(image_path.name)) % 9999)
    bg_rain = np.column_stack([rng.uniform(0, width, 45), rng.uniform(0, height, 45), rng.uniform(900, 1300, 45), rng.uniform(28, 48, 45)])
    fg_rain = np.column_stack([rng.uniform(0, width, 24), rng.uniform(0, height, 24), rng.uniform(1500, 2050, 24), rng.uniform(44, 80, 24)])

    rgb_col = _parse_hex_rgb(title_color)
    n_frames = max(1, math.ceil(duration_s * fps))
    exact_dur = n_frames / fps

    # Pre-render settled text layer once (saves CPU while animating scale/opacity smoothly on entry!)
    settled_txt = _render_text_layer(title_behind, width, height, color_rgb=rgb_col, y_ratio=y_ratio) if title_behind.strip() else None

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            u = i / max(1, n_frames - 1)
            t = i / fps

            sx = math.sin(t * 36.0) * 6.0 if shake else 0.0
            sy = math.cos(t * 29.0) * 4.5 if shake else 0.0

            # Background drifts slowly (far plane)
            bg_z = 1.0 + 0.05 * u
            bw, bh = int(bg_w / bg_z), int(bg_h / bg_z)
            bx0 = max(0, min(bg_w - bw, int((bg_w - bw) * (0.5 + 0.08 * math.sin(u * math.pi)) + sx * 0.4)))
            by0 = max(0, min(bg_h - bh, int((bg_h - bh) * 0.5 + sy * 0.4)))
            frame = bg_base.crop((bx0, by0, bx0 + bw, by0 + bh)).resize((width, height), Image.Resampling.BILINEAR).convert("RGBA")

            # Layer 2: Far rain BEHIND title & hero
            if rain:
                frame = Image.alpha_composite(frame, _draw_rain_pil(width, height, t, bg_rain, 68, 1))

            # Layer 3: Kinetic text BEHIND the hero cutout (elastic pop-in during first 0.35s)
            if settled_txt is not None:
                entry = min(1.0, t / 0.32)
                eased = 1.0 - (1.0 - entry) ** 3
                t_scale = 0.88 + 0.12 * eased + 0.025 * u
                t_w, t_h = int(width * t_scale), int(height * t_scale)
                scaled_t = settled_txt.resize((t_w, t_h), Image.Resampling.BILINEAR)
                ox, oy = (width - t_w) // 2, int((height - t_h) * y_ratio)
                # Slight alpha fade-in
                if entry < 0.99:
                    a = np.asarray(scaled_t, dtype=np.uint8).copy()
                    a[:, :, 3] = (a[:, :, 3].astype(np.float32) * eased).astype(np.uint8)
                    scaled_t = Image.fromarray(a, mode="RGBA")
                frame.alpha_composite(scaled_t, dest=(ox, oy))

            # Layer 4: Foreground BiRefNet hero cutout moves faster (near plane!)
            fg_z = 1.0 + 0.12 * u
            fw, fh = int(fg_w / fg_z), int(fg_h / fg_z)
            fx0 = max(0, min(fg_w - fw, int((fg_w - fw) * (0.5 - 0.12 * math.sin(u * math.pi)) + sx)))
            fy0 = max(0, min(fg_h - fh, int((fg_h - fh) * 0.48 + sy)))
            fg_crop = fg_base.crop((fx0, fy0, fx0 + fw, fy0 + fh)).resize((width, height), Image.Resampling.BILINEAR)
            frame = Image.alpha_composite(frame, fg_crop)

            # Layer 5: Fast close rain in front of hero
            if rain:
                frame = Image.alpha_composite(frame, _draw_rain_pil(width, height, t, fg_rain, 86, 2))

            rgb = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            if flicker and (i % 15 in (0, 1)):
                rgb = np.clip(rgb.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
            if impact_flash and i < 2:
                rgb = np.clip(rgb.astype(np.float32) * 0.45 + 245.0 * 0.55, 0, 255).astype(np.uint8)
            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"Cutout clip FFmpeg failed: {err[-1000:]}")
    tmp_mp4.replace(out_mp4)
    return exact_dur

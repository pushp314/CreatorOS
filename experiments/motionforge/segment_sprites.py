"""Lightweight cached-only transparent RGBA sprite extraction (runs inside .venv-mflux).

Uses:
1. Border-seeded floodfill background keying on the flat pale studio backdrop (#F4F6F9)
   combined with local Lab color distance (zero green-screen spill!).
2. Refinement via cached `Depth-Anything-V2-Small-hf` (Apache 2.0, 95 MB, MPS) to eliminate
   stray background islands inside enclosed gaps (between arms/legs/scarf).
3. Crisp morphological edge cleanup + white-halo ink decontamination + tight alpha crop
   preserving exact ground-foot baseline (`foot_y`) metadata across all 5 poses!
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
EXP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXP_DIR / "assets"
SPRITES_DIR = EXP_DIR / "sprites"
RESULTS_DIR = EXP_DIR / "results"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def _load_depth_model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(device).eval()
    return proc, model, device


def _estimate_depth_norm(img_rgb: np.ndarray, proc, model, device: str) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    inp = proc(images=Image.fromarray(img_rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        pred = model(**inp).predicted_depth
    up = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False).squeeze().cpu().numpy()
    mn, mx = float(up.min()), float(up.max())
    return ((up - mn) / max(1e-6, mx - mn)).astype(np.float32)


def _extract_rgba(img_rgb: np.ndarray, depth_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample border ring median to learn exact generated studio background color
    border = np.concatenate([
        lab[0:10, :, :].reshape(-1, 3),
        lab[-10:, :, :].reshape(-1, 3),
        lab[:, 0:10, :].reshape(-1, 3),
        lab[:, -10:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)

    # Seeded floodfill from all 4 edges catches contiguous background without eating white shoe soles!
    bg_candidate = (dist < 18.0).astype(np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    filled = bg_candidate.copy()
    for sx in range(0, w, 8):
        if filled[0, sx] == 1:
            cv2.floodFill(filled, ff_mask, (sx, 0), 2)
        if filled[h - 1, sx] == 1:
            cv2.floodFill(filled, ff_mask, (sx, h - 1), 2)
    for sy in range(0, h, 8):
        if filled[sy, 0] == 1:
            cv2.floodFill(filled, ff_mask, (0, sy), 2)
        if filled[sy, w - 1] == 1:
            cv2.floodFill(filled, ff_mask, (w - 1, sy), 2)

    exterior_bg = (filled == 2).astype(np.uint8)

    # Interior enclosed gaps (between arms/torso/legs): bright neutral flat bg AND far depth
    interior_gap = ((dist < 11.5) & (depth_norm < 0.34)).astype(np.uint8)
    bg_mask = np.clip(exterior_bg | interior_gap, 0, 1).astype(np.uint8)
    fg = (1 - bg_mask).astype(np.uint8)

    # Keep largest connected component (+ nearby fragments like scarf tip!)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros_like(fg)
        max_a = int(areas.max())
        for lid in range(1, num_l):
            if stats[lid, cv2.CC_STAT_AREA] >= max(450, int(max_a * 0.015)):
                keep[labels == lid] = 1
        fg = keep

    # Crisp edge refinement + slight 1px erosion to remove white studio halo on ink lines
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_small)
    alpha = cv2.GaussianBlur((fg_clean * 255).astype(np.uint8), (3, 3), 0.7)

    # Decontaminate edge pixels slightly toward ink-dark if blended with pale background
    edge = (alpha > 10) & (alpha < 240)
    out_rgb = img_rgb.copy().astype(np.float32)
    a_f = (alpha.astype(np.float32) / 255.0)[..., None]
    out_rgb[edge] = np.clip(
        (out_rgb[edge] - (1.0 - a_f[edge]) * 242.0) / np.maximum(0.35, a_f[edge]),
        0, 255,
    )
    rgba = np.dstack([out_rgb.astype(np.uint8), alpha])

    # Compute tight bbox & exact foot baseline
    ys, xs = np.where(alpha > 32)
    if len(xs) == 0:
        raise RuntimeError("Empty sprite alpha mask!")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    # Pad 10px around sprite safely
    px0, py0 = max(0, x0 - 10), max(0, y0 - 10)
    px1, py1 = min(w, x1 + 10), min(h, y1 + 10)
    cropped = rgba[py0:py1, px0:px1]
    coverage_pct = round(float((alpha > 32).mean() * 100.0), 2)
    meta = {
        "orig_size": [w, h],
        "crop_bbox": [px0, py0, px1, py1],
        "sprite_size": [int(cropped.shape[1]), int(cropped.shape[0])],
        "foot_y_in_crop": int(y1 - py0),
        "fg_coverage_pct": coverage_pct,
        "bg_lab_median": [round(float(v), 1) for v in bg_med],
    }
    return cropped, alpha, meta


def _checker_bg(w: int, h: int, tile: int = 24) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    c = ((xx // tile) + (yy // tile)) % 2
    bg = np.where(c[..., None] == 0, np.array([218, 222, 228]), np.array([170, 176, 184])).astype(np.uint8)
    return bg


def main() -> None:
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc, model, device = _load_depth_model()
    sprites_meta: dict[str, dict] = {}
    qa_tiles: list[Image.Image] = []

    for pose in cfg["poses"]:
        pid = pose["id"]
        src_p = ASSETS_DIR / f"{pid}.png"
        rgb = np.asarray(Image.open(src_p).convert("RGB"))
        depth = _estimate_depth_norm(rgb, proc, model, device)
        cropped_rgba, full_alpha, meta = _extract_rgba(rgb, depth)

        out_sp = SPRITES_DIR / f"{pid}.png"
        out_mk = SPRITES_DIR / f"mask_{pid}.png"
        Image.fromarray(cropped_rgba, mode="RGBA").save(out_sp)
        Image.fromarray(full_alpha, mode="L").save(out_mk)
        meta["sprite_file"] = str(out_sp)
        sprites_meta[pid] = meta
        print(f"[sprite] {pid}: {meta['sprite_size'][0]}x{meta['sprite_size'][1]} fg={meta['fg_coverage_pct']}%", flush=True)

        # Render checkerboard composite tile for visual inspection
        tw, th = 320, 480
        chk = _checker_bg(tw, th)
        sp_im = Image.fromarray(cropped_rgba, mode="RGBA")
        scale = min((tw - 24) / sp_im.width, (th - 56) / sp_im.height)
        nw, nh = max(1, int(sp_im.width * scale)), max(1, int(sp_im.height * scale))
        sp_rs = sp_im.resize((nw, nh), Image.Resampling.LANCZOS)
        tile = Image.fromarray(chk, mode="RGB").convert("RGBA")
        tile.alpha_composite(sp_rs, dest=((tw - nw) // 2, th - nh - 16))
        d = ImageDraw.Draw(tile)
        d.rectangle((0, 0, tw, 32), fill=(18, 20, 26, 230))
        d.text((10, 9), f"{pid} ({meta['fg_coverage_pct']}%)", fill=(255, 206, 102, 255))
        qa_tiles.append(tile.convert("RGB"))

    sheet = Image.new("RGB", (len(qa_tiles) * 320, 480), (20, 22, 28))
    for i, tl in enumerate(qa_tiles):
        sheet.paste(tl, (i * 320, 0))
    sheet.save(RESULTS_DIR / "sprites_qa_sheet.jpg", quality=92)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {"device": device, "model": DEPTH_MODEL_ID, "elapsed_s": elapsed, "sprites": sprites_meta}
    (SPRITES_DIR / "sprites_meta.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[sprite] DONE in {elapsed}s -> {RESULTS_DIR / 'sprites_qa_sheet.jpg'}", flush=True)


if __name__ == "__main__":
    main()

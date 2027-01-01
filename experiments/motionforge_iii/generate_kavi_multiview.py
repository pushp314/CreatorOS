"""EXP-26: Generate & Extract Multi-View Turnaround Assets for Kavi (front, side, rear).

Uses cached `mflux-community/flux2-klein-4b-mflux-q4` (`Apache-2.0`) `edit` mode sequentially
under `eco_4gb` with thermal/battery safety checks, then keys flat studio backdrops cleanly using
border-seeded Lab floodfill + cached `Depth-Anything-V2-Small-hf` (Apache-2.0).

Records exact prompts, seeds, model ID, MLX peak GB, kernel RSS GB, swap delta, SHA-256,
and cross-view palette/proportion identity consistency metrics.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import ROOT_DIR
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.generate_assets import _SHIM_CODE, _cool_wait
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge.segment_sprites import _estimate_depth_norm, _extract_rgba, _load_depth_model
from experiments.motionforge_ii.compositor import get_font

MF3_DIR = Path(__file__).resolve().parent
MV_DIR = MF3_DIR / "assets" / "multiview"
RESULTS_DIR = MF3_DIR / "results"
REF_IMG = ROOT_DIR / "experiments" / "motionforge" / "assets" / "pose_neutral.png"
MFLUX_PY = ROOT_DIR / ".venv-mflux" / "bin" / "python"

STYLE_LOCK = (
    "exact same 2D cel-shaded anime boy character as reference image, teal-blue zip jacket #1D737D, "
    "coral-peach scarf #F49880 around neck, dark charcoal pants #4F5157, dark navy sneakers #1F2A3B, "
    "spiky dark brown-black hair, crisp black ink outlines, full body head to toe completely visible with margins, "
    "centered standing neutral pose, flat solid light-grey studio background #F4F6F9, no shadow on ground, no text, no watermark"
)

VIEW_SPECS = [
    ("front", 3101, f"STRICT FRONT VIEW facing straight toward the camera, symmetric shoulders and feet, arms relaxed slightly away from sides. {STYLE_LOCK}"),
    ("side", 3102, f"STRICT PURE SIDE PROFILE VIEW facing right, right shoulder and right leg nearest camera, clear nose and chin profile, arms relaxed slightly at sides. {STYLE_LOCK}"),
    ("rear", 3103, f"STRICT BACK REAR VIEW facing directly away from the camera, back of head and hair, back of teal jacket and coral scarf tails hanging down center back. {STYLE_LOCK}"),
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _hsv_hist_corr(a_rgba: np.ndarray, b_rgba: np.ndarray) -> float:
    def _h(rgba: np.ndarray) -> np.ndarray:
        mask = (rgba[:, :, 3] > 180).astype(np.uint8) * 255
        hsv = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist
    return round(float(cv2.compareHist(_h(a_rgba), _h(b_rgba), cv2.HISTCMP_CORREL)), 4)


def _mean_fg_rgb(rgba: np.ndarray) -> list[float]:
    fg = rgba[:, :, 3] > 200
    if not np.any(fg):
        return [0.0, 0.0, 0.0]
    vals = rgba[fg, :3].astype(np.float64).mean(axis=0)
    return [round(float(v), 1) for v in vals]


def main() -> None:
    eco_id = "eco_4gb"
    eco = load_active_eco_profile(eco_id)
    MV_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = MV_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not REF_IMG.is_file():
        raise FileNotFoundError(f"Missing reference sprite: {REF_IMG}")

    manifest_path = MV_DIR / "multiview_manifest.json"
    gen_records: dict = {}

    for view, seed, prompt in VIEW_SPECS:
        raw_out = raw_dir / f"kavi_{view}_raw.png"
        if raw_out.is_file() and raw_out.stat().st_size > 20_000:
            print(f"[mv] Reusing existing raw {raw_out.name}", flush=True)
            gen_records[view] = {"raw_path": str(raw_out.relative_to(ROOT_DIR)), "reused": True, "seed": seed, "prompt": prompt}
            continue
        _cool_wait(f"pre-{view}", 4.0)
        cli_args = [
            "--model", "flux2-klein-4b",
            "--quantize", "4",
            "--low-ram",
            "--vae-tiling",
            "--vae-tile-size", str(min(256, eco.vae_tile_size)),
            "--mlx-cache-limit-gb", str(eco.cache_limit_gb),
            "--steps", "4",
            "--width", "512",
            "--height", "896",
            "--seed", str(seed),
            "--prompt", prompt,
            "--image-paths", str(REF_IMG),
            "--output", str(raw_out),
        ]
        cmd = wrap_command([str(MFLUX_PY), "-c", _SHIM_CODE, "edit", eco_id, *cli_args], eco)
        print(f"[mv] Generating kavi_{view} (flux2-edit q4, 512x896, eco_4gb)...", flush=True)
        stats = run_timed_subprocess(cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=900.0)
        if stats["returncode"] != 0 or not raw_out.is_file():
            raise RuntimeError(f"flux2-edit failed for {view}: {stats['stderr'][-800:]}")
        print(f"[mv] DONE {view} in {stats['elapsed_s']}s | mlx={stats['peak_mlx_gb']}GB | rss={stats['peak_rss_gb']}GB | swapΔ={stats['swap_delta_mb']}MB", flush=True)
        gen_records[view] = {
            "raw_path": str(raw_out.relative_to(ROOT_DIR)),
            "raw_sha256": _sha256(raw_out),
            "reused": False,
            "seed": seed,
            "prompt": prompt,
            "model": "mflux-community/flux2-klein-4b-mflux-q4",
            "mode": "edit",
            "width": 512,
            "height": 896,
            "steps": 4,
            "elapsed_s": stats["elapsed_s"],
            "peak_mlx_gb": stats["peak_mlx_gb"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_after": stats["mem_pressure_after"],
        }

    # Segment all generated views with cached Depth-Anything-V2-Small-hf (Apache-2.0)
    print("[mv] Loading cached Depth-Anything-V2-Small-hf for alpha extraction...", flush=True)
    proc, model, device = _load_depth_model()
    ref_sprite_rgba = np.asarray(Image.open(ROOT_DIR / "experiments" / "motionforge" / "sprites" / "pose_neutral.png").convert("RGBA"))
    seg_records = {}
    view_rgbas = {"three_quarter": ref_sprite_rgba}

    for view, seed, _ in VIEW_SPECS:
        raw_p = raw_dir / f"kavi_{view}_raw.png"
        rgb = np.asarray(Image.open(raw_p).convert("RGB"))
        depth = _estimate_depth_norm(rgb, proc, model, device)
        rgba, mask, stats = _extract_rgba(rgb, depth)
        out_p = MV_DIR / f"kavi_{view}.png"
        mask_p = MV_DIR / f"mask_kavi_{view}.png"
        Image.fromarray(rgba, mode="RGBA").save(out_p)
        Image.fromarray(mask, mode="L").save(mask_p)
        corr = _hsv_hist_corr(ref_sprite_rgba, rgba)
        aspect = round(rgba.shape[1] / max(1, rgba.shape[0]), 3)
        view_rgbas[view] = rgba
        seg_records[view] = {
            "sprite_path": str(out_p.relative_to(ROOT_DIR)),
            "mask_path": str(mask_p.relative_to(ROOT_DIR)),
            "sha256": _sha256(out_p),
            "size": [int(rgba.shape[1]), int(rgba.shape[0])],
            "aspect_ratio": aspect,
            "hsv_corr_vs_3q": corr,
            "mean_fg_rgb": _mean_fg_rgb(rgba),
            "seg_stats": stats,
        }
        print(f"[mv] Segmented {view}: size={rgba.shape[1]}x{rgba.shape[0]} aspect={aspect} hsv_corr_vs_3q={corr}", flush=True)

    # Render clean turnaround sheet (4 views side-by-side over dark slate grid!)
    sheet = Image.new("RGB", (1440, 620), (16, 28, 37))
    draw = ImageDraw.Draw(sheet)
    for gx in range(0, 1440, 60):
        draw.line([(gx, 0), (gx, 620)], fill=(34, 52, 64), width=1)
    for gy in range(0, 620, 60):
        draw.line([(0, gy), (1440, gy)], fill=(34, 52, 64), width=1)
    draw.line([(0, 540), (1440, 540)], fill=(100, 128, 139), width=2)
    draw.text((28, 18), "EXP-26 · KAVI MULTI-VIEW TURNAROUND (FLUX.2 KLEIN 4B EDIT · APACHE-2.0)", font=get_font(22, bold=True), fill=(71, 216, 220))

    order = [("front", "FRONT"), ("three_quarter", "3/4 (BASE)"), ("side", "SIDE"), ("rear", "REAR")]
    for idx, (vkey, label) in enumerate(order):
        rgba = view_rgbas[vkey]
        sc = 450.0 / max(1, rgba.shape[0])
        nw, nh = max(1, int(round(rgba.shape[1] * sc))), int(round(rgba.shape[0] * sc))
        pil_v = Image.fromarray(rgba, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
        cx = 180 + idx * 360
        sheet.paste(pil_v, (cx - nw // 2, 540 - nh), pil_v)
        corr_txt = "1.000 (ref)" if vkey == "three_quarter" else f"HSV {seg_records[vkey]['hsv_corr_vs_3q']:.3f}"
        draw.text((cx - 88, 556), label, font=get_font(18, bold=True), fill=(255, 189, 89))
        draw.text((cx - 88, 582), corr_txt, font=get_font(15, bold=False), fill=(145, 176, 188))

    sheet_path = RESULTS_DIR / "multiview_turnaround_EXP26.jpg"
    sheet.save(sheet_path, quality=92)
    manifest = {
        "experiment": "EXP-26",
        "model": "mflux-community/flux2-klein-4b-mflux-q4",
        "license": "Apache-2.0",
        "reference_sprite": str(REF_IMG.relative_to(ROOT_DIR)),
        "turnaround_sheet": str(sheet_path.relative_to(ROOT_DIR)),
        "generation": gen_records,
        "segmentation": seg_records,
        "ref_mean_fg_rgb": _mean_fg_rgb(ref_sprite_rgba),
        "ref_aspect_ratio": round(ref_sprite_rgba.shape[1] / max(1, ref_sprite_rgba.shape[0]), 3),
    }
    write_json(manifest_path, manifest)
    print(f"[mv] Saved sheet={sheet_path.name} and manifest={manifest_path.name}", flush=True)


if __name__ == "__main__":
    main()

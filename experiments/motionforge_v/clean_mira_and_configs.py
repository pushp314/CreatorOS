"""Flood-fill remove Mira's white sticker halo cleanly & write exact face rig JSONs."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MF5_DIR = Path(__file__).resolve().parent
ASSETS = MF5_DIR / "assets"
CONFIGS = MF5_DIR / "configs"


def _strip_white_halo(src_path: Path, dst_path: Path) -> dict:
    """Remove exterior white sticker blobs (area > 250 px) while preserving tiny eye sclera!"""
    rgba = np.asarray(Image.open(src_path).convert("RGBA"), dtype=np.uint8).copy()
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].astype(np.int32)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    lum = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) // 1000
    # Bright neutral white sticker pixels (far brighter than Mira's warm cream scarf!)
    white_blob = ((rgba[:, :, 3] >= 40) & (lum >= 232) & (chroma <= 22)).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(white_blob, connectivity=8)
    kill = np.zeros((h, w), dtype=bool)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 200:
            kill |= (labels == lbl)
    # Also remove 1px pale grey anti-aliased fringe strictly bordering background or killed white halo
    new_alpha = rgba[:, :, 3].copy()
    new_alpha[kill] = 0
    bg_now = (new_alpha < 40).astype(np.uint8)
    adj_bg = cv2.dilate(bg_now, np.ones((3, 3), np.uint8), iterations=1) > 0
    fringe = adj_bg & (new_alpha >= 40) & (lum >= 165) & (chroma <= 28)
    new_alpha[fringe] = 0
    # Drop isolated faint outer cutout specks bordering alpha=0
    adj2 = cv2.dilate((new_alpha < 40).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    new_alpha[adj2 & (new_alpha < 140)] = 0
    removed = int(np.sum((rgba[:, :, 3] >= 40) & (new_alpha < 40)))
    rgba[:, :, 3] = new_alpha
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_path)
    return {"src": src_path.name, "dst": dst_path.name, "size": [w, h], "white_halo_px_removed": removed}


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    r1 = _strip_white_halo(ASSETS / "mira_head.png", ASSETS / "mira_head_clean.png")
    r2 = _strip_white_halo(
        MF5_DIR.parent / "motionforge_iv" / "assets" / "mira" / "mira_neutral.png",
        ASSETS / "mira_neutral_clean.png",
    )
    print("[clean]", r1, r2)

    # Exact anchors visually measured from grid_kavi_head.png (164x170, facing RIGHT)
    (CONFIGS / "kavi_face.json").write_text(json.dumps({
        "character_id": "kavi",
        "display_name": "Kavi",
        "head_image_path": "experiments/motionforge_ii/parts/head.png",
        "facing_sign": 1,
        "eye_l": [0.555, 0.545],
        "eye_r": [0.735, 0.555],
        "brow_l": [0.540, 0.452],
        "brow_r": [0.720, 0.460],
        "mouth": [0.660, 0.722],
        "cheek_l": [0.500, 0.640],
        "cheek_r": [0.730, 0.650],
        "eye_r_norm_l": 0.068,
        "eye_r_norm_r": 0.044,
        "eye_h_norm": 0.056,
        "mouth_width_norm": 0.145,
        "jaw_y_range": [0.735, 0.855],
        "skin_rgb": [254, 231, 210],
        "hair_rgb": [22, 26, 36],
        "iris_rgb": [228, 152, 24],
        "capabilities": {"brows": True, "eyelids": True, "pupils": True, "mouth": True, "jaw_warp": True, "cheek_blush": True, "head_pose": True},
    }, indent=2) + "\n", encoding="utf-8")

    # Exact anchors visually measured from grid_mira_head.png (190x196, facing LEFT)
    (CONFIGS / "mira_face.json").write_text(json.dumps({
        "character_id": "mira",
        "display_name": "Mira",
        "head_image_path": "experiments/motionforge_v/assets/mira_head_clean.png",
        "facing_sign": -1,
        "eye_l": [0.275, 0.525],
        "eye_r": [0.458, 0.520],
        "brow_l": [0.260, 0.432],
        "brow_r": [0.452, 0.435],
        "mouth": [0.358, 0.700],
        "cheek_l": [0.255, 0.618],
        "cheek_r": [0.470, 0.618],
        "eye_r_norm_l": 0.042,
        "eye_r_norm_r": 0.064,
        "eye_h_norm": 0.054,
        "mouth_width_norm": 0.140,
        "jaw_y_range": [0.720, 0.815],
        "skin_rgb": [248, 224, 206],
        "hair_rgb": [82, 34, 38],
        "iris_rgb": [192, 128, 32],
        "capabilities": {"brows": True, "eyelids": True, "pupils": True, "mouth": True, "jaw_warp": True, "cheek_blush": True, "head_pose": True},
    }, indent=2) + "\n", encoding="utf-8")
    print("[configs] Wrote kavi_face.json and mira_face.json")


if __name__ == "__main__":
    main()

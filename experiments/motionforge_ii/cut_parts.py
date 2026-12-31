"""Cut Kavi's Apache-2.0 `pose_neutral.png` (342x859 RGBA) into 13 articulated body-part sprites.

Removes the baked floating coral scarf tail on the viewer's left so the live Verlet scarf ribbon
drives secondary cloth motion cleanly with zero double-scarfing, and adds color-matched rounded
joint end-caps so elbow/knee/hip/shoulder rotations never expose gaps!

Saves:
- `experiments/motionforge_ii/parts/*.png`
- `experiments/motionforge_ii/parts/parts_meta.json`
- `experiments/motionforge_ii/results/parts_qa_sheet.jpg`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
SRC_SPRITE = ROOT / "experiments" / "motionforge" / "sprites" / "pose_neutral.png"
OUT_DIR = Path(__file__).resolve().parent / "parts"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _crop_part(
    rgba: np.ndarray,
    mask_bool: np.ndarray,
    pivot_xy: Tuple[float, float],
    tip_xy: Tuple[float, float],
    *,
    cap_radius: int = 0,
    cap_color: Tuple[int, int, int] | None = None,
    pad: int = 12,
    cap_at_tip: bool = False,
) -> tuple[np.ndarray, dict]:
    """Extract masked part RGBA cropped around tight bbox, optionally adding rounded joint end-cap."""
    h, w = rgba.shape[:2]
    part = np.zeros_like(rgba)
    part[mask_bool] = rgba[mask_bool]

    if cap_radius > 0 and cap_color is not None:
        cap = np.zeros_like(rgba)
        # Draw filled rounded cap + subtle dark ink outline behind cut edge
        px, py = int(round(pivot_xy[0])), int(round(pivot_xy[1]))
        cv2.circle(cap, (px, py), cap_radius, (*cap_color, 255), -1, cv2.LINE_AA)
        if cap_at_tip:
            tx, ty = int(round(tip_xy[0])), int(round(tip_xy[1]))
            cv2.circle(cap, (tx, ty), max(4, cap_radius - 2), (*cap_color, 255), -1, cv2.LINE_AA)
        # Place cap BEHIND actual sprite pixels so original cel shading stays untouched
        fg_a = part[..., 3:4].astype(np.float32) / 255.0
        merged_rgb = part[..., :3].astype(np.float32) * fg_a + cap[..., :3].astype(np.float32) * (1.0 - fg_a)
        merged_a = np.maximum(part[..., 3], cap[..., 3])
        part = np.dstack([np.clip(merged_rgb, 0, 255).astype(np.uint8), merged_a])

    ys, xs = np.where(part[..., 3] > 20)
    if ys.size == 0:
        raise RuntimeError(f"Empty mask for part at pivot {pivot_xy}")
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    cropped = part[y0:y1, x0:x1]

    # Measure natural sprite axis vector from pivot -> tip in local cropped coords
    local_pivot = [round(pivot_xy[0] - x0, 2), round(pivot_xy[1] - y0, 2)]
    local_tip = [round(tip_xy[0] - x0, 2), round(tip_xy[1] - y0, 2)]
    dx = tip_xy[0] - pivot_xy[0]
    dy = tip_xy[1] - pivot_xy[1]
    import math
    rest_angle_deg = round(math.degrees(math.atan2(dy, dx)), 2)
    rest_len = round(math.hypot(dx, dy), 2)
    return cropped, {
        "size": [int(cropped.shape[1]), int(cropped.shape[0])],
        "pivot_px": local_pivot,
        "tip_px": local_tip,
        "rest_angle_deg": rest_angle_deg,
        "rest_len_px": rest_len,
    }


def _median_rgb(rgba: np.ndarray, mask_bool: np.ndarray) -> Tuple[int, int, int]:
    pts = rgba[mask_bool & (rgba[..., 3] > 200)][..., :3]
    if pts.size == 0:
        return (80, 90, 100)
    med = np.median(pts, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = True
    return m


def _poly_mask(h: int, w: int, pts: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1)
    return m.astype(bool)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    im = np.asarray(Image.open(SRC_SPRITE).convert("RGBA"))
    h, w = im.shape[:2]

    # Identify and remove the baked floating coral scarf tail on the viewer's left
    r, g, b, a = im[..., 0].astype(np.int16), im[..., 1].astype(np.int16), im[..., 2].astype(np.int16), im[..., 3]
    scarf_coral = (r - b > 45) & (r > 155) & (g < 195) & (a > 20)
    tail_zone = _poly_mask(h, w, [(0, 200), (112, 200), (105, 290), (80, 365), (0, 365)])
    # Also strip thin dark outline attached to the scarf tail
    tail_dil = cv2.dilate((scarf_coral & tail_zone).astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1).astype(bool)
    clean_body = im.copy()
    clean_body[tail_dil & tail_zone, 3] = 0

    # Sample authentic flat cel colors from Kavi's outfit for seamless joint caps
    jacket_col = _median_rgb(clean_body, _rect_mask(h, w, 145, 220, 175, 290))
    pants_col = _median_rgb(clean_body, _rect_mask(h, w, 140, 520, 170, 620))
    skin_col = _median_rgb(clean_body, _rect_mask(h, w, 180, 88, 210, 118))
    shoe_col = _median_rgb(clean_body, _rect_mask(h, w, 120, 795, 160, 825))

    # Exact pixel-grid polygon masks verified against `experiments/motionforge_ii_grid_tmp.jpg`
    part_specs = {
        "head": (
            _poly_mask(h, w, [(110, 0), (266, 0), (266, 134), (218, 146), (170, 146), (132, 128)]),
            (192.0, 142.0), (192.0, 28.0), 14, skin_col, False,
        ),
        "torso": (
            _poly_mask(h, w, [(118, 144), (256, 144), (274, 212), (262, 320), (262, 444), (240, 476), (196, 480), (126, 466), (118, 340), (114, 212)]),
            (192.0, 442.0), (192.0, 146.0), 22, pants_col, False,
        ),
        "upper_arm_l": (
            _poly_mask(h, w, [(100, 196), (136, 196), (132, 322), (82, 322)]),
            (120.0, 206.0), (104.0, 314.0), 18, jacket_col, True,
        ),
        "lower_arm_l": (
            _poly_mask(h, w, [(80, 306), (126, 306), (120, 412), (72, 412)]),
            (104.0, 314.0), (96.0, 404.0), 15, jacket_col, True,
        ),
        "hand_l": (
            _poly_mask(h, w, [(76, 402), (117, 402), (117, 478), (76, 478)]),
            (96.0, 408.0), (98.0, 468.0), 11, skin_col, False,
        ),
        "upper_arm_r": (
            _poly_mask(h, w, [(250, 196), (296, 196), (308, 322), (256, 322)]),
            (262.0, 206.0), (284.0, 314.0), 18, jacket_col, True,
        ),
        "lower_arm_r": (
            _poly_mask(h, w, [(262, 306), (314, 306), (320, 412), (268, 412)]),
            (284.0, 314.0), (292.0, 404.0), 15, jacket_col, True,
        ),
        "hand_r": (
            _poly_mask(h, w, [(275, 402), (316, 402), (316, 478), (275, 478)]),
            (294.0, 408.0), (294.0, 468.0), 11, skin_col, False,
        ),
        "upper_leg_l": (
            _poly_mask(h, w, [(118, 434), (198, 434), (198, 608), (110, 608)]),
            (156.0, 444.0), (150.0, 600.0), 26, pants_col, True,
        ),
        "lower_leg_l": (
            _poly_mask(h, w, [(106, 594), (188, 594), (182, 774), (110, 774)]),
            (150.0, 600.0), (146.0, 766.0), 22, pants_col, True,
        ),
        "foot_l": (
            _poly_mask(h, w, [(62, 756), (184, 756), (184, 855), (62, 855)]),
            (146.0, 766.0), (74.0, 816.0), 14, shoe_col, False,
        ),
        "upper_leg_r": (
            _poly_mask(h, w, [(196, 434), (270, 434), (286, 608), (206, 608)]),
            (234.0, 444.0), (244.0, 600.0), 26, pants_col, True,
        ),
        "lower_leg_r": (
            _poly_mask(h, w, [(208, 594), (288, 594), (294, 774), (220, 774)]),
            (244.0, 600.0), (252.0, 766.0), 22, pants_col, True,
        ),
        "foot_r": (
            _poly_mask(h, w, [(220, 756), (340, 756), (340, 858), (220, 858)]),
            (252.0, 766.0), (328.0, 822.0), 14, shoe_col, False,
        ),
    }
    foot_l_flip_needed = True

    meta: dict = {
        "source_sprite": str(SRC_SPRITE.relative_to(ROOT)),
        "source_size": [w, h],
        "colors": {
            "jacket": list(jacket_col),
            "pants": list(pants_col),
            "skin": list(skin_col),
            "shoe": list(shoe_col),
            "scarf": [244, 152, 128],
        },
        "parts": {},
    }

    qa_tiles: list[Image.Image] = []
    for name, (mask, piv, tip, cap_r, cap_c, cap_tip) in part_specs.items():
        cropped, pmeta = _crop_part(clean_body, mask, piv, tip, cap_radius=cap_r, cap_color=cap_c, cap_at_tip=cap_tip)
        if name == "foot_l" and foot_l_flip_needed:
            import math
            cw = cropped.shape[1]
            cropped = cv2.flip(cropped, 1)
            # Subtle 9% depth darkening on rear/back foot
            cropped[..., :3] = np.clip(cropped[..., :3].astype(np.float32) * 0.91, 0, 255).astype(np.uint8)
            pmeta["pivot_px"][0] = round(cw - 1 - pmeta["pivot_px"][0], 2)
            pmeta["tip_px"][0] = round(cw - 1 - pmeta["tip_px"][0], 2)
            dx = pmeta["tip_px"][0] - pmeta["pivot_px"][0]
            dy = pmeta["tip_px"][1] - pmeta["pivot_px"][1]
            pmeta["rest_angle_deg"] = round(math.degrees(math.atan2(dy, dx)), 2)
        Image.fromarray(cropped, mode="RGBA").save(OUT_DIR / f"{name}.png")
        meta["parts"][name] = pmeta

        # Build QA tile over dark checkerboard so transparency & joint caps are clearly visible
        tw, th = 220, 220
        yy, xx = np.mgrid[0:th, 0:tw]
        ch = (((xx // 16) + (yy // 16)) % 2)[..., None]
        bg = np.where(ch == 0, np.array([56, 62, 74]), np.array([40, 46, 56])).astype(np.uint8)
        tile = Image.fromarray(bg, mode="RGB").convert("RGBA")
        sp = Image.fromarray(cropped, mode="RGBA")
        sc = min((tw - 24) / max(1, sp.width), (th - 44) / max(1, sp.height))
        sp_r = sp.resize((max(1, int(sp.width * sc)), max(1, int(sp.height * sc))), Image.Resampling.LANCZOS)
        ox, oy = (tw - sp_r.width) // 2, (th - 28 - sp_r.height) // 2 + 24
        tile.alpha_composite(sp_r, (ox, oy))
        d = ImageDraw.Draw(tile)
        # Mark pivot (green) and tip (amber)
        px = ox + pmeta["pivot_px"][0] * sc
        py = oy + pmeta["pivot_px"][1] * sc
        tx = ox + pmeta["tip_px"][0] * sc
        ty = oy + pmeta["tip_px"][1] * sc
        d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(80, 240, 120, 255))
        d.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=(255, 190, 60, 255))
        d.text((8, 6), name, fill=(245, 240, 220, 255))
        qa_tiles.append(tile.convert("RGB"))

    (OUT_DIR / "parts_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Assemble 5x3 QA contact sheet
    cols, rows = 5, 3
    sheet = Image.new("RGB", (cols * 220, rows * 220), (24, 28, 36))
    for i, tile in enumerate(qa_tiles):
        sheet.paste(tile, ((i % cols) * 220, (i // cols) * 220))
    sheet.save(RESULTS_DIR / "parts_qa_sheet.jpg", quality=92)
    print(f"Cut {len(part_specs)} parts -> {OUT_DIR}")
    print(f"QA sheet -> {RESULTS_DIR / 'parts_qa_sheet.jpg'}")


if __name__ == "__main__":
    main()

"""EXP-41: Reusable Character-Agnostic Facial Rig & 2D Deformation Engine (`facial_rig.py`).

Combines Approach B (parameterized layered cel overlays for brows, eyelids, pupils, blush,
and 9 viseme mouths) with lightweight localized jaw/cheek affine displacement below the
cheekbones (zero eye/hair smearing, 100% locked base character identity!).

Works with ANY `FacialRigConfig` JSON (Kavi, Mira, or future CreatorOS characters).
Keep `cv2` lazy-imported inside render functions so `.venv-core` tests stay green!
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from creatoros.config import ROOT_DIR

Vec2 = Tuple[float, float]
RGB = Tuple[int, int, int]
MF5_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = MF5_DIR / "configs"


@dataclass
class FacialRigConfig:
    character_id: str
    display_name: str
    head_image_path: str
    facing_sign: int  # +1 facing right (Kavi), -1 facing left (Mira)
    eye_l: Vec2
    eye_r: Vec2
    brow_l: Vec2
    brow_r: Vec2
    mouth: Vec2
    cheek_l: Vec2
    cheek_r: Vec2
    eye_r_norm_l: float
    eye_r_norm_r: float
    eye_h_norm: float
    mouth_width_norm: float
    jaw_y_range: Vec2
    skin_rgb: RGB
    hair_rgb: RGB
    iris_rgb: RGB
    capabilities: Dict[str, bool] = field(default_factory=lambda: {
        "brows": True, "eyelids": True, "pupils": True,
        "mouth": True, "jaw_warp": True, "cheek_blush": True, "head_pose": True,
    })

    def resolve_head_path(self) -> Path:
        return ROOT_DIR / self.head_image_path

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path_or_id: str | Path) -> "FacialRigConfig":
        p = Path(path_or_id)
        if not p.is_file():
            p = CONFIGS_DIR / f"{path_or_id}_face.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            character_id=cfg["character_id"],
            display_name=cfg["display_name"],
            head_image_path=cfg["head_image_path"],
            facing_sign=int(cfg["facing_sign"]),
            eye_l=tuple(cfg["eye_l"]),
            eye_r=tuple(cfg["eye_r"]),
            brow_l=tuple(cfg["brow_l"]),
            brow_r=tuple(cfg["brow_r"]),
            mouth=tuple(cfg["mouth"]),
            cheek_l=tuple(cfg["cheek_l"]),
            cheek_r=tuple(cfg["cheek_r"]),
            eye_r_norm_l=float(cfg["eye_r_norm_l"]),
            eye_r_norm_r=float(cfg["eye_r_norm_r"]),
            eye_h_norm=float(cfg["eye_h_norm"]),
            mouth_width_norm=float(cfg["mouth_width_norm"]),
            jaw_y_range=tuple(cfg["jaw_y_range"]),
            skin_rgb=tuple(cfg["skin_rgb"]),
            hair_rgb=tuple(cfg["hair_rgb"]),
            iris_rgb=tuple(cfg["iris_rgb"]),
            capabilities=dict(cfg.get("capabilities", {})),
        )


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass
class FacialController:
    """14+ independent facial control channels (strictly bounded!)."""
    brow_l_y: float = 0.0        # -1 (high raised) .. +1 (low furrowed)
    brow_l_tilt: float = 0.0     # degrees (-28..+28)
    brow_r_y: float = 0.0
    brow_r_tilt: float = 0.0
    lid_upper_l: float = 0.0     # 0 (open) .. 1 (fully closed blink)
    lid_upper_r: float = 0.0
    lid_lower_l: float = 0.0     # 0 (flat) .. 1 (happy cheek squint)
    lid_lower_r: float = 0.0
    eye_open_l: float = 1.0      # 0.72 .. 1.32
    eye_open_r: float = 1.0
    pupil_x: float = 0.0         # -1 .. +1
    pupil_y: float = 0.0         # -1 .. +1
    mouth_open: float = 0.0      # 0 .. 1
    mouth_width: float = 1.0     # 0.45 .. 1.35
    mouth_curve: float = 0.0     # -1 (frown) .. +1 (smile)
    jaw_drop: float = 0.0        # 0 .. 1 (localized lower-face warp)
    cheek_blush: float = 0.0     # 0 .. 1
    cheek_lift: float = 0.0      # 0 .. 1
    head_yaw_deg: float = 0.0    # -18 .. +18 (subtle fake-3D shift)
    head_roll_deg: float = 0.0   # -16 .. +16 (tilt)
    head_pitch_deg: float = 0.0  # -12 .. +12 (nod)
    viseme: str = "X"            # X, MBP, FV, TH, EE, AA, OH, OO, LT
    expression_label: str = "neutral"

    def clamped(self) -> "FacialController":
        return FacialController(
            brow_l_y=_clamp(self.brow_l_y, -1.0, 1.0),
            brow_l_tilt=_clamp(self.brow_l_tilt, -28.0, 28.0),
            brow_r_y=_clamp(self.brow_r_y, -1.0, 1.0),
            brow_r_tilt=_clamp(self.brow_r_tilt, -28.0, 28.0),
            lid_upper_l=_clamp(self.lid_upper_l, 0.0, 1.0),
            lid_upper_r=_clamp(self.lid_upper_r, 0.0, 1.0),
            lid_lower_l=_clamp(self.lid_lower_l, 0.0, 1.0),
            lid_lower_r=_clamp(self.lid_lower_r, 0.0, 1.0),
            eye_open_l=_clamp(self.eye_open_l, 0.72, 1.32),
            eye_open_r=_clamp(self.eye_open_r, 0.72, 1.32),
            pupil_x=_clamp(self.pupil_x, -1.0, 1.0),
            pupil_y=_clamp(self.pupil_y, -1.0, 1.0),
            mouth_open=_clamp(self.mouth_open, 0.0, 1.0),
            mouth_width=_clamp(self.mouth_width, 0.45, 1.35),
            mouth_curve=_clamp(self.mouth_curve, -1.0, 1.0),
            jaw_drop=_clamp(self.jaw_drop, 0.0, 1.0),
            cheek_blush=_clamp(self.cheek_blush, 0.0, 1.0),
            cheek_lift=_clamp(self.cheek_lift, 0.0, 1.0),
            head_yaw_deg=_clamp(self.head_yaw_deg, -18.0, 18.0),
            head_roll_deg=_clamp(self.head_roll_deg, -16.0, 16.0),
            head_pitch_deg=_clamp(self.head_pitch_deg, -12.0, 12.0),
            viseme=self.viseme,
            expression_label=self.expression_label,
        )

    def numeric_vector(self) -> np.ndarray:
        return np.array([
            self.brow_l_y, self.brow_l_tilt / 28.0, self.brow_r_y, self.brow_r_tilt / 28.0,
            self.lid_upper_l, self.lid_upper_r, self.lid_lower_l, self.lid_lower_r,
            (self.eye_open_l - 1.0) / 0.32, (self.eye_open_r - 1.0) / 0.32,
            self.pupil_x, self.pupil_y, self.mouth_open, self.mouth_width - 1.0,
            self.mouth_curve, self.jaw_drop, self.cheek_blush, self.cheek_lift,
            self.head_yaw_deg / 18.0, self.head_roll_deg / 16.0, self.head_pitch_deg / 12.0,
        ], dtype=np.float32)

    def max_diff(self, other: "FacialController") -> float:
        return float(np.max(np.abs(self.numeric_vector() - other.numeric_vector())))


def lerp_controller(a: FacialController, b: FacialController, t: float) -> FacialController:
    u = _clamp(t, 0.0, 1.0)
    def _l(x: float, y: float) -> float:
        return x + (y - x) * u
    return FacialController(
        brow_l_y=_l(a.brow_l_y, b.brow_l_y), brow_l_tilt=_l(a.brow_l_tilt, b.brow_l_tilt),
        brow_r_y=_l(a.brow_r_y, b.brow_r_y), brow_r_tilt=_l(a.brow_r_tilt, b.brow_r_tilt),
        lid_upper_l=_l(a.lid_upper_l, b.lid_upper_l), lid_upper_r=_l(a.lid_upper_r, b.lid_upper_r),
        lid_lower_l=_l(a.lid_lower_l, b.lid_lower_l), lid_lower_r=_l(a.lid_lower_r, b.lid_lower_r),
        eye_open_l=_l(a.eye_open_l, b.eye_open_l), eye_open_r=_l(a.eye_open_r, b.eye_open_r),
        pupil_x=_l(a.pupil_x, b.pupil_x), pupil_y=_l(a.pupil_y, b.pupil_y),
        mouth_open=_l(a.mouth_open, b.mouth_open), mouth_width=_l(a.mouth_width, b.mouth_width),
        mouth_curve=_l(a.mouth_curve, b.mouth_curve), jaw_drop=_l(a.jaw_drop, b.jaw_drop),
        cheek_blush=_l(a.cheek_blush, b.cheek_blush), cheek_lift=_l(a.cheek_lift, b.cheek_lift),
        head_yaw_deg=_l(a.head_yaw_deg, b.head_yaw_deg), head_roll_deg=_l(a.head_roll_deg, b.head_roll_deg),
        head_pitch_deg=_l(a.head_pitch_deg, b.head_pitch_deg),
        viseme=b.viseme if u >= 0.5 else a.viseme,
        expression_label=b.expression_label if u >= 0.5 else a.expression_label,
    ).clamped()


def render_face_on_head(
    head_rgba: np.ndarray,
    cfg: FacialRigConfig,
    ctrl: FacialController,
    *,
    mode: str = "hybrid_rig",  # "sprite_switch" | "layered_2d" | "hybrid_rig"
) -> np.ndarray:
    """Render parameterized facial performance onto a COPY of `head_rgba`."""
    import cv2

    c = ctrl.clamped()
    out = np.ascontiguousarray(head_rgba.copy())
    h, w = out.shape[:2]
    orig_rgb = np.ascontiguousarray(out[:, :, :3])
    alpha = out[:, :, 3]
    rgb = orig_rgb.copy()

    skin = tuple(int(v) for v in cfg.skin_rgb)
    hair = tuple(int(v) for v in cfg.hair_rgb)
    iris_col = tuple(int(v) for v in cfg.iris_rgb)
    ink = (26, 22, 30)

    # Strict protection masks so anime hair bangs & background NEVER get painted over!
    is_bright_skin = (alpha > 200) & (orig_rgb[:, :, 0] > 188) & (orig_rgb[:, :, 1] > 152) & (orig_rgb[:, :, 2] > 125)
    is_skin_or_eye = (alpha > 200) & (
        ((orig_rgb[:, :, 0].astype(np.int16) - orig_rgb[:, :, 2].astype(np.int16)) > 14)
        | (orig_rgb.mean(axis=2) > 165)
    )

    # 1. Subtle Cheek Blush (Gaussian soft warmth on skin strictly!)
    if cfg.capabilities.get("cheek_blush", True) and c.cheek_blush > 0.04:
        blush_layer = rgb.astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r_bl = max(6.0, w * 0.075)
        w_map = np.zeros((h, w), dtype=np.float32)
        for (cx_n, cy_n) in (cfg.cheek_l, cfg.cheek_r):
            d2 = ((xx - cx_n * w) / (r_bl * 1.15)) ** 2 + ((yy - cy_n * h) / (r_bl * 0.72)) ** 2
            w_map = np.maximum(w_map, np.exp(-d2 * 1.8))
        w_map *= (c.cheek_blush * 0.44) * is_bright_skin.astype(np.float32)
        blush_rgb = np.array([248.0, 118.0, 128.0], dtype=np.float32)
        blush_layer = blush_layer * (1.0 - w_map[:, :, None]) + blush_rgb * w_map[:, :, None]
        rgb = np.clip(blush_layer, 0, 255).astype(np.uint8)
        if c.cheek_blush > 0.48:
            # Delicate anime blush hatch marks on high blush!
            hatch = rgb.copy()
            for (cx_n, cy_n) in (cfg.cheek_l, cfg.cheek_r):
                cx, cy = int(round(cx_n * w)), int(round(cy_n * h))
                for dx in (-5, 0, 5):
                    cv2.line(hatch, (cx + dx - 1, cy + 3), (cx + dx + 2, cy - 3), (222, 102, 112), 1, cv2.LINE_AA)
            rgb[is_bright_skin] = hatch[is_bright_skin]

    # 2. Eyes: Gaze Pupil Shift + Upper/Lower Eyelids + Asymmetric Blink!
    eye_specs = [
        (cfg.eye_l, cfg.eye_r_norm_l, cfg.brow_l, c.brow_l_y, c.brow_l_tilt, c.lid_upper_l, c.lid_lower_l, c.eye_open_l),
        (cfg.eye_r, cfg.eye_r_norm_r, cfg.brow_r, c.brow_r_y, c.brow_r_tilt, c.lid_upper_r, c.lid_lower_r, c.eye_open_r),
    ]
    eye_layer = rgb.copy()
    for (e_uv, r_norm, _, _, _, u_lid, l_lid, e_open) in eye_specs:
        ex, ey = int(round(e_uv[0] * w)), int(round(e_uv[1] * h))
        rx = max(4, int(round(w * r_norm)))
        ry = max(4, int(round(h * cfg.eye_h_norm * e_open)))
        # Subtle gaze pupil redraw strictly when looking off-center or widening!
        if cfg.capabilities.get("pupils", True) and u_lid < 0.72 and (abs(c.pupil_x) > 0.08 or abs(c.pupil_y) > 0.08 or abs(e_open - 1.0) > 0.12):
            # Clean sclera ellipse inside eye boundary
            cv2.ellipse(eye_layer, (ex, ey), (max(3, rx - 1), max(3, ry - 1)), 0, 0, 360, (250, 250, 252), -1, cv2.LINE_AA)
            px = int(round(ex + c.pupil_x * rx * 0.34))
            py = int(round(ey + c.pupil_y * ry * 0.28))
            ir_x = max(2, int(round(rx * 0.50)))
            ir_y = max(3, int(round(ry * (0.68 if e_open > 1.12 else 0.76))))
            cv2.ellipse(eye_layer, (px, py), (ir_x, ir_y), 0, 0, 360, iris_col, -1, cv2.LINE_AA)
            cv2.ellipse(eye_layer, (px, py - max(1, ir_y // 6)), (max(1, int(ir_x * 0.52)), max(1, int(ir_y * 0.45))), 0, 0, 360, (28, 22, 24), -1, cv2.LINE_AA)
            # Crisp anime specular catchlight
            cv2.circle(eye_layer, (px - max(1, ir_x // 3), py - max(1, ir_y // 3)), max(1, rx // 5), (255, 255, 255), -1, cv2.LINE_AA)
            # Crisp upper lash line
            cv2.ellipse(eye_layer, (ex, ey - int(ry * 0.18)), (rx + 1, max(3, int(ry * 0.85))), 0, 190, 350, ink, max(2, rx // 4), cv2.LINE_AA)

        # Upper eyelid drop (blink / angry / tired / subtle squint!)
        if cfg.capabilities.get("eyelids", True) and u_lid > 0.05:
            lid_bot = int(round((ey - ry * 1.15) + (ry * 2.35) * u_lid))
            cv2.rectangle(eye_layer, (ex - rx - 3, ey - ry - 4), (ex + rx + 3, lid_bot), skin, -1)
            cv2.line(eye_layer, (ex - rx - 1, lid_bot), (ex + rx + 1, lid_bot), ink, max(1, rx // 4), cv2.LINE_AA)
        # Lower eyelid push (gentle happy/amused cheek lift — subtle 1px curve, NEVER covers iris!)
        if cfg.capabilities.get("eyelids", True) and (l_lid > 0.06 or c.cheek_lift > 0.25):
            ll = min(0.60, max(l_lid, c.cheek_lift * 0.42))
            lid_top = int(round((ey + ry * 1.02) - (ry * 0.42) * ll))
            cv2.rectangle(eye_layer, (ex - rx - 1, lid_top), (ex + rx + 1, ey + ry + 3), skin, -1)
            cv2.ellipse(eye_layer, (ex, lid_top + max(2, ry // 4)), (max(3, rx - 1), max(2, int(ry * 0.22))), 0, 200, 340, (90, 62, 60), 1, cv2.LINE_AA)
    rgb[is_skin_or_eye] = eye_layer[is_skin_or_eye]

    # 3. Expressive Eyebrows (cleanly erase original brow strip on skin+brow band, never touching bangs!)
    if cfg.capabilities.get("brows", True) and (
        abs(c.brow_l_y) > 0.04 or abs(c.brow_r_y) > 0.04 or abs(c.brow_l_tilt) > 1.5 or abs(c.brow_r_tilt) > 1.5
    ):
        brow_layer = rgb.copy()
        erase_mask = np.zeros((h, w), dtype=bool)
        for (_, r_norm, b_uv, by_off, btilt, _, _, _) in eye_specs:
            bx = int(round(b_uv[0] * w))
            orig_by = int(round(b_uv[1] * h))
            hl = max(5.0, w * r_norm * 1.05)
            # Small tight box around original painted brow line (below hair spikes!)
            y_lo = max(0, orig_by - max(3, int(h * 0.018)))
            y_hi = min(h, orig_by + max(4, int(h * 0.025)))
            x_lo = max(0, bx - int(hl * 1.15))
            x_hi = min(w, bx + int(hl * 1.15))
            erase_mask[y_lo:y_hi, x_lo:x_hi] = True
            cv2.ellipse(brow_layer, (bx, orig_by), (int(hl * 1.2), max(4, int(h * 0.026))), 0, 0, 360, skin, -1, cv2.LINE_AA)
        # Apply brow erase strictly on bright skin OR tight brow band where non-bang dark brow sits
        rgb[is_bright_skin | (erase_mask & (alpha > 200))] = brow_layer[is_bright_skin | (erase_mask & (alpha > 200))]
        draw_layer = rgb.copy()
        for (_, r_norm, b_uv, by_off, btilt, _, _, _) in eye_specs:
            bx = int(round(b_uv[0] * w))
            by = int(round((b_uv[1] + by_off * 0.036) * h))
            hl = max(5.0, w * r_norm * 0.98)
            ang = math.radians(btilt)
            p0 = (int(round(bx - math.cos(ang) * hl)), int(round(by - math.sin(ang) * hl)))
            p1 = (int(round(bx + math.cos(ang) * hl)), int(round(by + math.sin(ang) * hl)))
            mid = (int(round((p0[0] + p1[0]) * 0.5)), int(round((p0[1] + p1[1]) * 0.5 - max(0.5, -by_off * 2.2))))
            pts = np.array([p0, mid, p1], dtype=np.int32)
            cv2.polylines(draw_layer, [pts], False, hair, max(2, int(w * 0.013)), cv2.LINE_AA)
        rgb[is_bright_skin | (erase_mask & (alpha > 200))] = draw_layer[is_bright_skin | (erase_mask & (alpha > 200))]

    # 4. Viseme / Expression Mouth (9 phonetic shapes + continuous curve/width/open!)
    if cfg.capabilities.get("mouth", True):
        mx, my = int(round(cfg.mouth[0] * w)), int(round(cfg.mouth[1] * h))
        mw = max(10, int(round(w * cfg.mouth_width_norm * c.mouth_width)))
        v = c.viseme if c.mouth_open > 0.04 else "X"
        active = (v != "X") or (abs(c.mouth_curve) > 0.08) or (c.mouth_open > 0.04) or (c.expression_label != "neutral")
        if active:
            # Clear static neutral mouth dash safely on skin!
            clear_layer = rgb.copy()
            cv2.ellipse(clear_layer, (mx, my), (max(10, int(w * cfg.mouth_width_norm * 0.72)), max(6, int(h * 0.032))), 0, 0, 360, skin, -1, cv2.LINE_AA)
            rgb[is_bright_skin] = clear_layer[is_bright_skin]
            if v == "X" or v == "MBP":
                pts = []
                curve_px = c.mouth_curve * mw * 0.22
                for k in range(11):
                    u = (k / 10.0) * 2.0 - 1.0
                    px = mx + int(round(u * mw * 0.48))
                    # Smile pulls corners UP (negative y), center dips slightly down!
                    py = my + int(round((1.0 - u * u) * curve_px * 0.65 - (u * u) * curve_px * 0.35))
                    pts.append([px, py])
                th = max(2, mw // 11) if v == "MBP" else max(2, mw // 13)
                cv2.polylines(rgb, [np.array(pts, dtype=np.int32)], False, ink, th, cv2.LINE_AA)
            else:
                # Shape ratios: (width_mult, height_mult, show_teeth, show_tongue)
                lut = {
                    "FV": (0.78, 0.18, True, False),
                    "TH": (0.72, 0.22, True, True),
                    "LT": (0.68, 0.24, True, True),
                    "EE": (0.88, 0.25, True, False),
                    "AA": (0.76, 0.44, True, True),
                    "OH": (0.54, 0.42, False, True),
                    "OO": (0.36, 0.30, False, False),
                }
                wm, hm, teeth, tongue = lut.get(v, (0.74, 0.32, True, False))
                rx = max(3, int(round(mw * 0.46 * wm)))
                ry = max(2, int(round(mw * hm * (0.45 + 0.56 * c.mouth_open))))
                dy_off = int(round(c.mouth_curve * -2.0))
                cy_m = my + dy_off + int(ry * 0.08)
                cv2.ellipse(rgb, (mx, cy_m), (rx, ry), 0, 0, 360, (74, 34, 42), -1, cv2.LINE_AA)
                if teeth and ry >= 3:
                    cv2.ellipse(rgb, (mx, cy_m - int(ry * 0.36)), (max(2, int(rx * 0.76)), max(1, int(ry * 0.30))), 0, 0, 180, (246, 244, 238), -1, cv2.LINE_AA)
                if tongue and ry >= 4:
                    cv2.ellipse(rgb, (mx, cy_m + int(ry * 0.52)), (max(2, int(rx * 0.58)), max(2, int(ry * 0.34))), 0, 180, 360, (206, 94, 104), -1, cv2.LINE_AA)
                cv2.ellipse(rgb, (mx, cy_m), (rx, ry), 0, 0, 360, ink, 1, cv2.LINE_AA)

    out[:, :, :3] = rgb

    # 5. Lightweight localized jaw/cheek deformation (strictly below cheekbones, mode == "hybrid_rig")!
    if mode == "hybrid_rig" and cfg.capabilities.get("jaw_warp", True) and c.jaw_drop > 0.05:
        jy0, jy1 = cfg.jaw_y_range
        y0_px = int(round(jy0 * h))
        y1_px = int(round(jy1 * h))
        max_shift = c.jaw_drop * h * 0.032
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dy_map = np.zeros((h, w), dtype=np.float32)
        if y1_px > y0_px:
            ramp = np.clip((yy - y0_px) / max(1.0, float(y1_px - y0_px)), 0.0, 1.0)
            # Smooth bell falling off past chin so neck collar stays anchored!
            falloff = np.where(yy <= y1_px, ramp, np.clip(1.0 - (yy - y1_px) / max(1.0, h * 0.09), 0.0, 1.0))
            dy_map = falloff * max_shift
        out = cv2.remap(out, xx, yy - dy_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # 6. Subtle head roll / pitch shift when requested!
    if cfg.capabilities.get("head_pose", True) and (abs(c.head_roll_deg) > 0.2 or abs(c.head_pitch_deg) > 0.2 or abs(c.head_yaw_deg) > 0.4):
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.78), c.head_roll_deg, 1.0)
        M[0, 2] += c.head_yaw_deg * 0.35
        M[1, 2] += c.head_pitch_deg * 0.45
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    return out


def draw_facial_rig_debug(
    canvas_rgb: np.ndarray,
    cfg: FacialRigConfig,
    ctrl: FacialController,
    *,
    ox: int = 48,
    oy: int = 48,
    head_w: int = 360,
) -> None:
    """Draw normalized facial rig overlay + live 14-channel bar gauges onto `canvas_rgb`."""
    import cv2

    head_raw = cv2.imread(str(cfg.resolve_head_path()), cv2.IMREAD_UNCHANGED)
    if head_raw is not None:
        head_rgba = cv2.cvtColor(head_raw, cv2.COLOR_BGRA2RGBA)
        rendered = render_face_on_head(head_rgba, cfg, ctrl, mode="hybrid_rig")
        hh = int(round(head_w * rendered.shape[0] / rendered.shape[1]))
        spr = cv2.resize(rendered, (head_w, hh), interpolation=cv2.INTER_CUBIC)
        a = spr[:, :, 3:4].astype(np.float32) / 255.0
        roi = canvas_rgb[oy : oy + hh, ox : ox + head_w].astype(np.float32)
        canvas_rgb[oy : oy + hh, ox : ox + head_w] = np.clip(spr[:, :, :3].astype(np.float32) * a + roi * (1.0 - a), 0, 255).astype(np.uint8)
        # Overlay anchor vectors!
        for pt, col in [(cfg.eye_l, (71, 216, 220)), (cfg.eye_r, (71, 216, 220)), (cfg.brow_l, (255, 189, 89)), (cfg.brow_r, (255, 189, 89)), (cfg.mouth, (112, 238, 156))]:
            cv2.circle(canvas_rgb, (int(ox + pt[0] * head_w), int(oy + pt[1] * hh)), 5, col, -1, cv2.LINE_AA)
        cv2.line(canvas_rgb, (ox, int(oy + cfg.jaw_y_range[0] * hh)), (ox + head_w, int(oy + cfg.jaw_y_range[0] * hh)), (255, 107, 107), 1, cv2.LINE_AA)

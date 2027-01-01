"""Reusable MotionForge III Drawing & Rendering Helpers (`mf3_render.py`).

Pure OpenCV + Pillow + NumPy. Zero hardcoded Kavi dimensions — works with any `CharacterPack`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.motionforge_ii.compositor import _warp_composite_part, get_font
from experiments.motionforge_ii.rig_core import WorldBone
from experiments.motionforge_iii.character_pack import CharacterPack
from experiments.motionforge_iii.mesh_skin import (
    TriMesh2D,
    build_two_bone_chain_mesh,
    deform_mesh_lbs,
    render_deformed_mesh,
)
from experiments.motionforge_iii.secondary_physics import SecondaryRigPhysics, VerletRibbon
from experiments.motionforge_iii.voice_and_face import FaceState, draw_face_overlay_on_head

PAL = {
    "bg": (16, 28, 37),
    "grid": (38, 59, 72),
    "ground": (100, 128, 139),
    "cyan": (71, 216, 220),
    "amber": (255, 189, 89),
    "muted": (40, 125, 144),
    "green": (112, 238, 156),
    "light": (235, 244, 247),
    "label": (145, 176, 188),
    "ink": (22, 24, 30),
    "scarf": (244, 152, 128),
    "scarf_shade": (196, 108, 92),
    "danger": (255, 107, 107),
}


def draw_grid_bg(w: int, h: int, ground_y: int, scroll_x: float = 0.0, step: int = 96) -> np.ndarray:
    img = np.full((h, w, 3), PAL["bg"], dtype=np.uint8)
    ox = -(int(round(scroll_x)) % step)
    for x in range(ox, w + step, step):
        cv2.line(img, (x, 0), (x, h), PAL["grid"], 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), PAL["grid"], 1)
    cv2.line(img, (0, ground_y), (w, ground_y), PAL["ground"], 4)
    return img


def draw_ribbon(
    img: np.ndarray,
    ribbon: VerletRibbon,
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    color_rgb: Tuple[int, int, int] = (244, 152, 128),
    shade_rgb: Tuple[int, int, int] = (196, 108, 92),
    w_base: float = 20.0,
    w_tip: float = 8.0,
    outline: bool = True,
    draw_nodes: bool = False,
) -> None:
    pts = [(float(ribbon.x[i] - cam_x), float(ribbon.y[i] - cam_y)) for i in range(ribbon.n)]
    for i in range(ribbon.n - 1):
        u = i / max(1, ribbon.n - 1)
        th = max(2, int(round(w_base + (w_tip - w_base) * u)))
        a = (int(round(pts[i][0])), int(round(pts[i][1])))
        b = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
        if outline:
            cv2.line(img, a, b, PAL["ink"], th + 5, cv2.LINE_AA)
        cv2.line(img, a, b, shade_rgb if i % 2 == 1 and u > 0.55 else color_rgb, th, cv2.LINE_AA)
    if draw_nodes:
        for (px, py) in pts:
            cv2.circle(img, (int(round(px)), int(round(py))), 4, PAL["amber"], -1, cv2.LINE_AA)


def build_character_meshes(parts_rgba: Dict[str, np.ndarray], parts_meta: dict) -> Dict[str, TriMesh2D]:
    p = parts_meta["parts"]
    return {
        "leg_l": build_two_bone_chain_mesh("leg_l", parts_rgba["upper_leg_l"], tuple(p["upper_leg_l"]["pivot_px"]), tuple(p["upper_leg_l"]["tip_px"]), parts_rgba["lower_leg_l"], tuple(p["lower_leg_l"]["pivot_px"]), tuple(p["lower_leg_l"]["tip_px"])),
        "leg_r": build_two_bone_chain_mesh("leg_r", parts_rgba["upper_leg_r"], tuple(p["upper_leg_r"]["pivot_px"]), tuple(p["upper_leg_r"]["tip_px"]), parts_rgba["lower_leg_r"], tuple(p["lower_leg_r"]["pivot_px"]), tuple(p["lower_leg_r"]["tip_px"])),
        "arm_l": build_two_bone_chain_mesh("arm_l", parts_rgba["upper_arm_l"], tuple(p["upper_arm_l"]["pivot_px"]), tuple(p["upper_arm_l"]["tip_px"]), parts_rgba["lower_arm_l"], tuple(p["lower_arm_l"]["pivot_px"]), tuple(p["lower_arm_l"]["tip_px"])),
        "arm_r": build_two_bone_chain_mesh("arm_r", parts_rgba["upper_arm_r"], tuple(p["upper_arm_r"]["pivot_px"]), tuple(p["upper_arm_r"]["tip_px"]), parts_rgba["lower_arm_r"], tuple(p["lower_arm_r"]["pivot_px"]), tuple(p["lower_arm_r"]["tip_px"])),
    }


def draw_character_rig(
    img: np.ndarray,
    pack: CharacterPack,
    wb: Dict[str, WorldBone],
    parts_rgba: Dict[str, np.ndarray],
    parts_meta: dict,
    *,
    meshes: Optional[Dict[str, TriMesh2D]] = None,
    mode: str = "lbs",  # "rigid" | "overlap" | "lbs" | "lbs_bulge"
    scale: float = 0.90,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    squash_xy: Tuple[float, float] = (1.0, 1.0),
    facing: int = 1,
    face_state: Optional[FaceState] = None,
    view: str = "three_quarter",
    wireframe: bool = False,
) -> List[dict]:
    """Render articulated character using selectable deformation mode (`rigid`/`overlap`/`lbs`/`lbs_bulge`)."""
    pmeta = parts_meta["parts"]
    mesh_stats: List[dict] = []
    sx_g, sy_g = squash_xy

    def _draw_part(name: str, darken: float = 1.0, src_override: Optional[np.ndarray] = None) -> None:
        if name not in wb or name not in parts_rgba:
            return
        b = wb[name]
        pm = pmeta[name]
        src = src_override if src_override is not None else parts_rgba[name]
        rest_deg = float(pm["rest_angle_deg"])
        rest_len = max(1.0, float(pm["rest_len_px"]))
        # Keep feet flat (src_rot_offset = 0.0) so soles never roll strangely
        if name.startswith("foot_"):
            rot_deg = b.world_deg
        else:
            rot_deg = b.world_deg - rest_deg
        sc_y = scale * (b.length / rest_len) * sy_g
        sc_x = scale * sx_g
        piv = tuple(pm["pivot_px"])
        dst = (b.start[0] - cam_x, b.start[1] - cam_y)
        if facing < 0:
            src = cv2.flip(src, 1)
            piv = (src.shape[1] - piv[0], piv[1])
        if mode == "rigid" and name not in ("head", "torso", "foot_l", "foot_r", "hand_l", "hand_r"):
            # Expose true rigid seam (crop end-cap overlap lightly for honest comparison A!)
            _warp_composite_part(img, src, piv, dst, rot_deg, sc_x * 0.96, sc_y * 0.90, darken=darken)
        else:
            _warp_composite_part(img, src, piv, dst, rot_deg, sc_x, sc_y, darken=darken)

    def _draw_limb_mesh(mkey: str, u_name: str, l_name: str, darken: float) -> None:
        assert meshes is not None and mkey in meshes
        mesh = meshes[mkey]
        bu, bl = wb[u_name], wb[l_name]
        def_v, st = deform_mesh_lbs(
            mesh,
            hip_or_shoulder_xy=bu.start,
            hinge_xy=bl.start,
            bone0_world_deg=bu.world_deg,
            bone1_world_deg=bl.world_deg,
            scale=scale * ((sx_g + sy_g) * 0.5),
            bulge_compensate=(mode == "lbs_bulge"),
        )
        mesh_stats.append({"limb": mkey, **st})
        render_deformed_mesh(img, mesh, def_v, cam_x=cam_x, cam_y=cam_y, darken=darken, draw_wireframe=wireframe)

    use_mesh = mode in ("lbs", "lbs_bulge") and meshes is not None
    # Back limbs
    if use_mesh:
        _draw_limb_mesh("leg_l", "upper_leg_l", "lower_leg_l", 0.90)
    else:
        _draw_part("upper_leg_l", 0.90)
        _draw_part("lower_leg_l", 0.90)
    _draw_part("foot_l", 0.90)
    if use_mesh:
        _draw_limb_mesh("arm_l", "upper_arm_l", "lower_arm_l", 0.88)
    else:
        _draw_part("upper_arm_l", 0.88)
        _draw_part("lower_arm_l", 0.88)
    _draw_part("hand_l", 0.88)

    # Core torso & expressive head
    _draw_part("torso", 1.0)
    head_src = parts_rgba["head"]
    if face_state is not None:
        fa = pack.face_anchors.get(view) or pack.face_anchors.get("three_quarter")
        if fa is not None:
            head_src = draw_face_overlay_on_head(head_src, fa, face_state)
    _draw_part("head", 1.0, src_override=head_src)

    # Front limbs
    if use_mesh:
        _draw_limb_mesh("leg_r", "upper_leg_r", "lower_leg_r", 1.0)
    else:
        _draw_part("upper_leg_r", 1.0)
        _draw_part("lower_leg_r", 1.0)
    _draw_part("foot_r", 1.0)
    if use_mesh:
        _draw_limb_mesh("arm_r", "upper_arm_r", "lower_arm_r", 1.0)
    else:
        _draw_part("upper_arm_r", 1.0)
        _draw_part("lower_arm_r", 1.0)
    _draw_part("hand_r", 1.0)
    return mesh_stats


def draw_pin_markers(
    img: np.ndarray,
    wb: Dict[str, WorldBone],
    contacts: Tuple[bool, bool],
    ground_y: int,
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    lock_l: Optional[float] = None,
    lock_r: Optional[float] = None,
) -> None:
    for side, g, lx in (("foot_l", contacts[0], lock_l), ("foot_r", contacts[1], lock_r)):
        if g and side in wb:
            fx = int(round((lx if lx is not None else wb[side].start[0]) - cam_x))
            gy = int(round(ground_y - cam_y))
            cv2.circle(img, (fx, gy), 13, PAL["green"], 3, cv2.LINE_AA)
            cv2.line(img, (fx - 18, gy), (fx + 18, gy), PAL["green"], 2, cv2.LINE_AA)


def draw_label_pill(
    pil_draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    *,
    color: Tuple[int, int, int] = (71, 216, 220),
    bg: Tuple[int, int, int] = (12, 22, 30),
    size: int = 24,
) -> None:
    f = get_font(size, bold=True)
    bbox = pil_draw.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pil_draw.rounded_rectangle([x, y, x + tw + 28, y + th + 16], radius=12, fill=bg, outline=color, width=2)
    pil_draw.text((x + 14, y + 6), text, font=f, fill=color)

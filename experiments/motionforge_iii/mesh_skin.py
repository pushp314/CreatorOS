"""EXP-27: Lightweight 2D Triangulated Mesh Deformation & Linear Blend Skinning (`mesh_skin.py`).

Pure NumPy + OpenCV piecewise-affine triangle rasterization (zero proprietary runtimes!).
Compares four methods on identical limb geometry & extreme bend angles:
  A: Rigid single-bone sprite rotation (exposed seam gaps on sharp elbow/knee bend!)
  B: Overlapping segmented sprites with rounded joint end-caps (MotionForge II baseline)
  C: Triangulated 2D mesh with Linear Blend Skinning (LBS) across joints (organic bend!)
  D: Volume-preserving bulge-compensated LBS (prevents classic LBS elbow/knee candy-wrapper pinch!)

Also computes real Jacobian distortion telemetry (`min_det`, `max_det`, `inverted_tris`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class TriMesh2D:
    name: str
    src_rgba: np.ndarray
    rest_verts: np.ndarray       # (N, 2) float32 in pixel coords of src_rgba
    tris: np.ndarray             # (M, 3) int32 vertex indices
    weights_bone0: np.ndarray    # (N,) float32 in [0, 1] (bone1 weight = 1 - w0)
    hinge_local_xy: Tuple[float, float]
    length0: float
    length1: float


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_two_bone_chain_mesh(
    name: str,
    rgba_a: np.ndarray,
    pivot_a: Tuple[float, float],
    tip_a: Tuple[float, float],
    rgba_b: np.ndarray,
    pivot_b: Tuple[float, float],
    tip_b: Tuple[float, float],
    *,
    cols: int = 6,
    rows_per_seg: int = 8,
    blend_zone_frac: float = 0.34,
) -> TriMesh2D:
    """Stitch two adjacent limb RGBA sprites into one continuous weighted 2D rest-pose mesh."""
    def _rotate_vertical(src: np.ndarray, piv: Tuple[float, float], tip: Tuple[float, float]) -> Tuple[np.ndarray, float]:
        dx, dy = tip[0] - piv[0], tip[1] - piv[1]
        length = max(20.0, math.hypot(dx, dy))
        ang_deg = math.degrees(math.atan2(dy, dx)) - 90.0  # align bone pointing strictly +Y downward
        # Make canvas centered horizontally around pivot
        cw = max(src.shape[1], int(round(max(piv[0], src.shape[1] - piv[0]) * 2.2)) + 24)
        ch = int(round(length + 90))
        rad = math.radians(-ang_deg)
        c, s = math.cos(rad), math.sin(rad)
        m = np.array([
            [c, -s, cw * 0.5 - (c * piv[0] - s * piv[1])],
            [s, c, 36.0 - (s * piv[0] + c * piv[1])],
        ], dtype=np.float32)
        warped = cv2.warpAffine(src, m, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        return warped, length

    wa, la = _rotate_vertical(rgba_a, pivot_a, tip_a)
    wb, lb = _rotate_vertical(rgba_b, pivot_b, tip_b)
    cw = max(wa.shape[1], wb.shape[1])
    total_h = int(round(36.0 + la + lb + 44.0))
    atlas = np.zeros((total_h, cw, 4), dtype=np.uint8)

    def _alpha_over(dst: np.ndarray, src: np.ndarray, ox: int, oy: int) -> None:
        sh, sw = src.shape[:2]
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(dst.shape[1], ox + sw), min(dst.shape[0], oy + sh)
        if x1 <= x0 or y1 <= y0:
            return
        sp = src[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        dp = dst[y0:y1, x0:x1]
        sa = sp[:, :, 3:4].astype(np.float32) / 255.0
        da = dp[:, :, 3:4].astype(np.float32) / 255.0
        out_a = sa + da * (1.0 - sa)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (sp[:, :, :3].astype(np.float32) * sa + dp[:, :, :3].astype(np.float32) * da * (1.0 - sa)) / safe_a
        dp[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        dp[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    _alpha_over(atlas, wa, (cw - wa.shape[1]) // 2, 0)
    hinge_y = 36.0 + la
    _alpha_over(atlas, wb, (cw - wb.shape[1]) // 2, int(round(hinge_y - 36.0)))

    # Tight non-empty horizontal bounds so triangles concentrate tightly on the limb silhouette
    ys, xs = np.where(atlas[:, :, 3] > 16)
    x_min = max(0.0, float(xs.min()) - 4.0) if len(xs) else 0.0
    x_max = min(float(cw - 1), float(xs.max()) + 4.0) if len(xs) else float(cw - 1)
    y_min = 0.0
    y_max = float(total_h - 1)

    total_rows = rows_per_seg * 2 + 1
    xs_grid = np.linspace(x_min, x_max, cols + 1, dtype=np.float32)
    ys_grid = np.linspace(y_min, y_max, total_rows, dtype=np.float32)
    xv, yv = np.meshgrid(xs_grid, ys_grid)
    verts = np.stack([xv.ravel(), yv.ravel()], axis=1).astype(np.float32)

    # Smooth LBS weights blending smoothly across the hinge zone!
    hz = max(18.0, min(la, lb) * blend_zone_frac)
    w1 = _smoothstep(hinge_y - hz, hinge_y + hz, verts[:, 1])
    w0 = (1.0 - w1).astype(np.float32)

    tris: List[Tuple[int, int, int]] = []
    stride = cols + 1
    for r in range(total_rows - 1):
        for c in range(cols):
            i0 = r * stride + c
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            tris.append((i0, i1, i2))
            tris.append((i1, i3, i2))

    return TriMesh2D(
        name=name,
        src_rgba=atlas,
        rest_verts=verts,
        tris=np.asarray(tris, dtype=np.int32),
        weights_bone0=w0,
        hinge_local_xy=(cw * 0.5, float(hinge_y)),
        length0=float(la),
        length1=float(lb),
    )


def _mat2x3(ang_deg: float, piv: Tuple[float, float], dst: Tuple[float, float], scale: float) -> np.ndarray:
    r = math.radians(ang_deg)
    c, s = math.cos(r) * scale, math.sin(r) * scale
    return np.array([
        [c, -s, dst[0] - (c * piv[0] - s * piv[1])],
        [s, c, dst[1] - (s * piv[0] + c * piv[1])],
    ], dtype=np.float32)


def deform_mesh_lbs(
    mesh: TriMesh2D,
    *,
    hip_or_shoulder_xy: Tuple[float, float],
    hinge_xy: Tuple[float, float],
    bone0_world_deg: float,
    bone1_world_deg: float,
    scale: float = 0.90,
    bulge_compensate: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Deform rest-pose mesh using Linear Blend Skinning (or bulge-compensated variant D!)."""
    # Bone0 rest pivot is (hx, 36.0); Bone1 rest pivot is hinge_local_xy; rest direction is +90 deg
    hx, hy = mesh.hinge_local_xy
    m0 = _mat2x3(bone0_world_deg - 90.0, (hx, 36.0), hip_or_shoulder_xy, scale)
    m1 = _mat2x3(bone1_world_deg - 90.0, (hx, hy), hinge_xy, scale)

    pts = mesh.rest_verts
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    ph = np.hstack([pts, ones])  # (N, 3)
    p0 = ph @ m0.T
    p1 = ph @ m1.T
    w0 = mesh.weights_bone0[:, None]
    w1 = 1.0 - w0
    deformed = w0 * p0 + w1 * p1

    if bulge_compensate:
        # Anatomically sensible joint-bulge (EXP-27 D): push ONLY the outer convex side of the
        # bent hinge slightly outward (zero inner-crease inversion!), preserving limb volume.
        signed_rel = ((bone1_world_deg - bone0_world_deg + 180.0) % 360.0) - 180.0
        bend_frac = min(1.0, abs(signed_rel) / 120.0)
        seam = 4.0 * mesh.weights_bone0 * (1.0 - mesh.weights_bone0)
        mid_r = math.radians((bone0_world_deg + bone1_world_deg) * 0.5)
        perp = np.array([-math.sin(mid_r), math.cos(mid_r)], dtype=np.float32)
        # Convex side is opposite the inner fold direction
        convex_dir = -1.0 if signed_rel > 0.0 else 1.0
        rel_x = (pts[:, 0] - hx)
        outer_mask = np.clip((rel_x * convex_dir) / max(8.0, float(np.max(np.abs(rel_x)))), 0.0, 1.0)
        deformed += (seam * outer_mask * convex_dir * (8.5 * bend_frac * scale))[:, None] * perp[None, :]

    # Compute honest Jacobian area ratios & inverted triangle count
    dets: List[float] = []
    inverted = 0
    for a, b, c in mesh.tris:
        u1 = mesh.rest_verts[b] - mesh.rest_verts[a]
        u2 = mesh.rest_verts[c] - mesh.rest_verts[a]
        v1 = deformed[b] - deformed[a]
        v2 = deformed[c] - deformed[a]
        a_rest = float(u1[0] * u2[1] - u1[1] * u2[0]) * (scale * scale)
        a_def = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(a_rest) > 1e-4:
            ratio = a_def / a_rest
            dets.append(ratio)
            if ratio <= 0.0:
                inverted += 1
    stats = {
        "min_area_ratio": round(min(dets), 3) if dets else 1.0,
        "max_area_ratio": round(max(dets), 3) if dets else 1.0,
        "mean_area_ratio": round(float(np.mean(dets)), 3) if dets else 1.0,
        "inverted_tris": int(inverted),
        "total_tris": int(len(mesh.tris)),
    }
    return deformed.astype(np.float32), stats


def render_deformed_mesh(
    dst_rgb: np.ndarray,
    mesh: TriMesh2D,
    deformed_verts: np.ndarray,
    *,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
    darken: float = 1.0,
    draw_wireframe: bool = False,
    wire_color: Tuple[int, int, int] = (71, 216, 220),
) -> None:
    """Fast piecewise-affine triangle rasterization onto RGB frame with optional wireframe overlay."""
    dh, dw = dst_rgb.shape[:2]
    src = mesh.src_rgba
    sh, sw = src.shape[:2]
    shifted = deformed_verts - np.array([[cam_x, cam_y]], dtype=np.float32)

    for a, b, c in mesh.tris:
        st = mesh.rest_verts[[a, b, c]]
        dt = shifted[[a, b, c]]
        # Skip empty alpha triangles immediately (big speedup!)
        sx0 = max(0, int(math.floor(st[:, 0].min())))
        sy0 = max(0, int(math.floor(st[:, 1].min())))
        sx1 = min(sw, int(math.ceil(st[:, 0].max())) + 1)
        sy1 = min(sh, int(math.ceil(st[:, 1].max())) + 1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        if not np.any(src[sy0:sy1, sx0:sx1, 3] > 8):
            continue

        dx0 = max(0, int(math.floor(dt[:, 0].min())) - 1)
        dy0 = max(0, int(math.floor(dt[:, 1].min())) - 1)
        dx1 = min(dw, int(math.ceil(dt[:, 0].max())) + 2)
        dy1 = min(dh, int(math.ceil(dt[:, 1].max())) + 2)
        if dx1 <= dx0 or dy1 <= dy0:
            continue

        # Check non-degenerate triangle
        area = abs((dt[1, 0] - dt[0, 0]) * (dt[2, 1] - dt[0, 1]) - (dt[2, 0] - dt[0, 0]) * (dt[1, 1] - dt[0, 1]))
        if area < 0.5:
            continue

        st_loc = (st - np.array([[sx0, sy0]], dtype=np.float32)).astype(np.float32)
        dt_loc = (dt - np.array([[dx0, dy0]], dtype=np.float32)).astype(np.float32)
        m = cv2.getAffineTransform(st_loc, dt_loc)
        patch = cv2.warpAffine(
            src[sy0:sy1, sx0:sx1], m, (dx1 - dx0, dy1 - dy0),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        mask = np.zeros((dy1 - dy0, dx1 - dx0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dt_loc).astype(np.int32), 255)
        alpha = (patch[:, :, 3].astype(np.float32) / 255.0) * (mask.astype(np.float32) / 255.0)
        if alpha.max() < 1e-3:
            continue
        rgb = patch[:, :, :3].astype(np.float32) * darken
        roi = dst_rgb[dy0:dy1, dx0:dx1].astype(np.float32)
        a3 = alpha[:, :, None]
        dst_rgb[dy0:dy1, dx0:dx1] = np.clip(rgb * a3 + roi * (1.0 - a3), 0, 255).astype(np.uint8)

    if draw_wireframe:
        pts = np.round(shifted).astype(np.int32)
        for a, b, c in mesh.tris:
            cv2.line(dst_rgb, tuple(pts[a]), tuple(pts[b]), wire_color, 1, cv2.LINE_AA)
            cv2.line(dst_rgb, tuple(pts[b]), tuple(pts[c]), wire_color, 1, cv2.LINE_AA)
            cv2.line(dst_rgb, tuple(pts[c]), tuple(pts[a]), wire_color, 1, cv2.LINE_AA)

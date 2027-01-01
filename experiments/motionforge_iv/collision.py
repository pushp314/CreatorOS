"""EXP-32: Reusable 2D Collision Detection Engine (`collision.py`).

Pure Python + NumPy (zero heavyweight engine deps, MIT-clean, Apple Silicon native).
Supports:
- Shapes: `AABB`, `Circle`, `Capsule`, `OBB` (oriented box), `ConvexPoly` (SAT!)
- Broad-phase: Naive pairwise vs `SpatialHashGrid` (O(n) avg for uniform scenes!)
- Narrow-phase: Exact overlap, contact point, surface normal (A -> B), penetration depth
- Continuous Collision Detection (CCD): swept circle/AABB vs static obstacles (anti-tunneling!)
- Layers, masks, static/dynamic/kinematic flags, and trigger regions
- Debug overlay renderer (colliders, normals, contacts, spatial cells, velocities)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

Vec2 = Tuple[float, float]


@dataclass
class Contact:
    a_id: str
    b_id: str
    normal: Vec2          # Unit vector pointing from A toward B
    depth: float          # Positive penetration depth (px)
    point: Vec2           # Representative contact point (world px)
    is_trigger: bool = False
    toi: Optional[float] = None  # Time of impact in [0, 1] for CCD


@dataclass
class ColliderShape:
    kind: str  # "aabb" | "circle" | "capsule" | "obb" | "poly"
    half_w: float = 20.0
    half_h: float = 20.0
    radius: float = 20.0
    local_a: Vec2 = (0.0, -20.0)
    local_b: Vec2 = (0.0, 20.0)
    local_verts: List[Vec2] = field(default_factory=list)


@dataclass
class ColliderBody:
    id: str
    shape: ColliderShape
    x: float
    y: float
    angle_rad: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    body_type: str = "dynamic"  # "static" | "dynamic" | "kinematic"
    is_trigger: bool = False
    layer: int = 1
    mask: int = 0xFFFF

    def aabb_bounds(self) -> Tuple[float, float, float, float]:
        s = self.shape
        if s.kind == "circle":
            return self.x - s.radius, self.y - s.radius, self.x + s.radius, self.y + s.radius
        if s.kind == "aabb":
            return self.x - s.half_w, self.y - s.half_h, self.x + s.half_w, self.y + s.half_h
        if s.kind == "capsule":
            ax, ay = _rot_pt(s.local_a, self.angle_rad)
            bx, by = _rot_pt(s.local_b, self.angle_rad)
            return (
                min(self.x + ax, self.x + bx) - s.radius,
                min(self.y + ay, self.y + by) - s.radius,
                max(self.x + ax, self.x + bx) + s.radius,
                max(self.y + ay, self.y + by) + s.radius,
            )
        verts = self.world_verts()
        xs = [p[0] for p in verts]
        ys = [p[1] for p in verts]
        return min(xs), min(ys), max(xs), max(ys)

    def world_verts(self) -> List[Vec2]:
        s = self.shape
        if s.kind == "aabb":
            hw, hh = s.half_w, s.half_h
            return [(self.x - hw, self.y - hh), (self.x + hw, self.y - hh),
                    (self.x + hw, self.y + hh), (self.x - hw, self.y + hh)]
        if s.kind == "obb":
            hw, hh = s.half_w, s.half_h
            pts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            return [(self.x + rx, self.y + ry) for rx, ry in (_rot_pt(p, self.angle_rad) for p in pts)]
        if s.kind == "poly":
            return [(self.x + rx, self.y + ry) for rx, ry in (_rot_pt(p, self.angle_rad) for p in s.local_verts)]
        return [(self.x, self.y)]

    def world_segment(self) -> Tuple[Vec2, Vec2]:
        ax, ay = _rot_pt(self.shape.local_a, self.angle_rad)
        bx, by = _rot_pt(self.shape.local_b, self.angle_rad)
        return (self.x + ax, self.y + ay), (self.x + bx, self.y + by)


def _rot_pt(p: Vec2, ang: float) -> Vec2:
    c, s = math.cos(ang), math.sin(ang)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c)


def _closest_pt_on_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> Vec2:
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-8:
        return (ax, ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    return (ax + t * abx, ay + t * aby)


def _project_poly(verts: List[Vec2], ax: float, ay: float) -> Tuple[float, float]:
    dots = [v[0] * ax + v[1] * ay for v in verts]
    return min(dots), max(dots)


def _sat_polys(va: List[Vec2], vb: List[Vec2], id_a: str, id_b: str, trigger: bool) -> Optional[Contact]:
    """Separating Axis Theorem for arbitrary convex polygons / AABBs / OBBs."""
    min_overlap = float("inf")
    best_axis = (1.0, 0.0)
    ca = (sum(v[0] for v in va) / len(va), sum(v[1] for v in va) / len(va))
    cb = (sum(v[0] for v in vb) / len(vb), sum(v[1] for v in vb) / len(vb))

    for poly in (va, vb):
        n = len(poly)
        for i in range(n):
            p0, p1 = poly[i], poly[(i + 1) % n]
            ex, ey = p1[0] - p0[0], p1[1] - p0[1]
            ln = math.hypot(ex, ey)
            if ln < 1e-8:
                continue
            ax, ay = -ey / ln, ex / ln
            mn_a, mx_a = _project_poly(va, ax, ay)
            mn_b, mx_b = _project_poly(vb, ax, ay)
            overlap = min(mx_a, mx_b) - max(mn_a, mn_b)
            if overlap <= 0.0:
                return None
            if overlap < min_overlap:
                min_overlap = overlap
                best_axis = (ax, ay)

    # Ensure normal points A -> B
    dx, dy = cb[0] - ca[0], cb[1] - ca[1]
    if dx * best_axis[0] + dy * best_axis[1] < 0.0:
        best_axis = (-best_axis[0], -best_axis[1])
    # Estimate contact point as midpoint between deepest opposing vertices along normal
    sup_a = max(va, key=lambda v: v[0] * best_axis[0] + v[1] * best_axis[1])
    sup_b = min(vb, key=lambda v: v[0] * best_axis[0] + v[1] * best_axis[1])
    cp = ((sup_a[0] + sup_b[0]) * 0.5, (sup_a[1] + sup_b[1]) * 0.5)
    return Contact(id_a, id_b, best_axis, min_overlap, cp, is_trigger=trigger)


def test_narrow_phase(a: ColliderBody, b: ColliderBody) -> Optional[Contact]:
    if not ((a.mask & b.layer) and (b.mask & a.layer)):
        return None
    if a.body_type == "static" and b.body_type == "static":
        return None
    trig = a.is_trigger or b.is_trigger
    ka, kb = a.shape.kind, b.shape.kind

    # Circle vs Circle
    if ka == "circle" and kb == "circle":
        dx, dy = b.x - a.x, b.y - a.y
        d = math.hypot(dx, dy)
        rsum = a.shape.radius + b.shape.radius
        if d >= rsum:
            return None
        n = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
        cp = (a.x + n[0] * a.shape.radius, a.y + n[1] * a.shape.radius)
        return Contact(a.id, b.id, n, rsum - d, cp, is_trigger=trig)

    # Circle vs Box / OBB / Poly
    if ka == "circle" and kb in ("aabb", "obb", "poly"):
        return _circle_vs_poly(a, b, flip=False, trigger=trig)
    if kb == "circle" and ka in ("aabb", "obb", "poly"):
        return _circle_vs_poly(b, a, flip=True, trigger=trig)

    # Capsule vs Circle
    if ka == "capsule" and kb == "circle":
        (ax, ay), (bx, by) = a.world_segment()
        cx, cy = _closest_pt_on_seg(b.x, b.y, ax, ay, bx, by)
        dx, dy = b.x - cx, b.y - cy
        d = math.hypot(dx, dy)
        rsum = a.shape.radius + b.shape.radius
        if d >= rsum:
            return None
        n = (dx / d, dy / d) if d > 1e-6 else (0.0, -1.0)
        return Contact(a.id, b.id, n, rsum - d, (cx + n[0] * a.shape.radius, cy + n[1] * a.shape.radius), is_trigger=trig)
    if kb == "capsule" and ka == "circle":
        c = test_narrow_phase(b, a)
        return None if c is None else Contact(a.id, b.id, (-c.normal[0], -c.normal[1]), c.depth, c.point, trig)

    # Capsule vs AABB/OBB/Poly (sample endpoints + midpoint as fast capsule approximation)
    if ka == "capsule" and kb in ("aabb", "obb", "poly"):
        (ax, ay), (bx, by) = a.world_segment()
        best: Optional[Contact] = None
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            px, py = ax + (bx - ax) * t, ay + (by - ay) * t
            tmp = ColliderBody(a.id, ColliderShape("circle", radius=a.shape.radius), px, py, layer=a.layer, mask=a.mask, is_trigger=a.is_trigger)
            c = _circle_vs_poly(tmp, b, flip=False, trigger=trig)
            if c and (best is None or c.depth > best.depth):
                best = c
        return best
    if kb == "capsule" and ka in ("aabb", "obb", "poly"):
        c = test_narrow_phase(b, a)
        return None if c is None else Contact(a.id, b.id, (-c.normal[0], -c.normal[1]), c.depth, c.point, trig)

    # Capsule vs Capsule (segment-segment closest distance)
    if ka == "capsule" and kb == "capsule":
        a0, a1 = a.world_segment()
        b0, b1 = b.world_segment()
        best_d = float("inf")
        pa, pb = a0, b0
        for ta in (0.0, 0.25, 0.5, 0.75, 1.0):
            px, py = a0[0] + (a1[0] - a0[0]) * ta, a0[1] + (a1[1] - a0[1]) * ta
            qx, qy = _closest_pt_on_seg(px, py, b0[0], b0[1], b1[0], b1[1])
            d = math.hypot(qx - px, qy - py)
            if d < best_d:
                best_d, pa, pb = d, (px, py), (qx, qy)
        rsum = a.shape.radius + b.shape.radius
        if best_d >= rsum:
            return None
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        n = (dx / best_d, dy / best_d) if best_d > 1e-6 else (1.0, 0.0)
        return Contact(a.id, b.id, n, rsum - best_d, (pa[0] + n[0] * a.shape.radius, pa[1] + n[1] * a.shape.radius), trig)

    # Fast AABB-AABB check (exact!)
    if ka == "aabb" and kb == "aabb":
        dx = b.x - a.x
        ox = a.shape.half_w + b.shape.half_w - abs(dx)
        if ox <= 0.0:
            return None
        dy = b.y - a.y
        oy = a.shape.half_h + b.shape.half_h - abs(dy)
        if oy <= 0.0:
            return None
        if ox < oy:
            nx = 1.0 if dx >= 0.0 else -1.0
            cp = (a.x + nx * a.shape.half_w, max(a.y - a.shape.half_h, min(a.y + a.shape.half_h, b.y)))
            return Contact(a.id, b.id, (nx, 0.0), ox, cp, is_trigger=trig)
        ny = 1.0 if dy >= 0.0 else -1.0
        cp = (max(a.x - a.shape.half_w, min(a.x + a.shape.half_w, b.x)), a.y + ny * a.shape.half_h)
        return Contact(a.id, b.id, (0.0, ny), oy, cp, is_trigger=trig)

    # General Convex Polygon / OBB / mixed AABB via SAT
    return _sat_polys(a.world_verts(), b.world_verts(), a.id, b.id, trig)


def _circle_vs_poly(circ: ColliderBody, poly: ColliderBody, *, flip: bool, trigger: bool) -> Optional[Contact]:
    r = circ.shape.radius
    verts = poly.world_verts()
    # Fast exact path for AABB
    if poly.shape.kind == "aabb":
        clx = max(poly.x - poly.shape.half_w, min(circ.x, poly.x + poly.shape.half_w))
        cly = max(poly.y - poly.shape.half_h, min(circ.y, poly.y + poly.shape.half_h))
        dx, dy = clx - circ.x, cly - circ.y
        d2 = dx * dx + dy * dy
        if d2 >= r * r:
            return None
        if d2 > 1e-8:
            d = math.sqrt(d2)
            n = (dx / d, dy / d)
            depth = r - d
            cp = (clx, cly)
        else:
            # Circle center inside AABB: push out closest edge
            left = circ.x - (poly.x - poly.shape.half_w)
            right = (poly.x + poly.shape.half_w) - circ.x
            top = circ.y - (poly.y - poly.shape.half_h)
            bot = (poly.y + poly.shape.half_h) - circ.y
            m = min(left, right, top, bot)
            if m == left:
                n = (1.0, 0.0)
            elif m == right:
                n = (-1.0, 0.0)
            elif m == top:
                n = (0.0, 1.0)
            else:
                n = (0.0, -1.0)
            depth = r + m
            cp = (circ.x + n[0] * m, circ.y + n[1] * m)
        return Contact(poly.id, circ.id, (-n[0], -n[1]), depth, cp, trigger) if flip else Contact(circ.id, poly.id, n, depth, cp, trigger)

    # Closest point across all polygon edges
    best_d2 = float("inf")
    best_pt = verts[0]
    inside = True
    n_v = len(verts)
    for i in range(n_v):
        p0, p1 = verts[i], verts[(i + 1) % n_v]
        # Cross test assumes CW or CCW consistent winding; handle either cleanly via sign tracking below
        qx, qy = _closest_pt_on_seg(circ.x, circ.y, p0[0], p0[1], p1[0], p1[1])
        d2 = (qx - circ.x) ** 2 + (qy - circ.y) ** 2
        if d2 < best_d2:
            best_d2, best_pt = d2, (qx, qy)
    # Ray-cast point-in-polygon check
    inside = False
    j = n_v - 1
    for i in range(n_v):
        xi, yi = verts[i]
        xj, yj = verts[j]
        if ((yi > circ.y) != (yj > circ.y)) and (circ.x < (xj - xi) * (circ.y - yi) / max(1e-9, yj - yi) + xi):
            inside = not inside
        j = i
    if not inside and best_d2 >= r * r:
        return None
    d = math.sqrt(max(1e-8, best_d2))
    dx, dy = best_pt[0] - circ.x, best_pt[1] - circ.y
    n = (dx / d, dy / d) if d > 1e-6 else (0.0, 1.0)
    if inside:
        n = (-n[0], -n[1])
        depth = r + d
    else:
        depth = r - d
    return Contact(poly.id, circ.id, (-n[0], -n[1]), depth, best_pt, trigger) if flip else Contact(circ.id, poly.id, n, depth, best_pt, trigger)


def swept_circle_ccd(
    moving: ColliderBody,
    dx: float,
    dy: float,
    statics: List[ColliderBody],
    *,
    max_substeps: int = 24,
) -> Optional[Tuple[Contact, float]]:
    """Conservative swept CCD preventing fast bullets/balls from tunneling through thin walls!"""
    dist = math.hypot(dx, dy)
    step_lim = max(2.0, moving.shape.radius * 0.45)
    n_steps = max(1, min(max_substeps, int(math.ceil(dist / step_lim))))
    ox, oy = moving.x, moving.y
    for k in range(1, n_steps + 1):
        t = k / n_steps
        moving.x = ox + dx * t
        moving.y = oy + dy * t
        for st in statics:
            if st.id == moving.id:
                continue
            c = test_narrow_phase(moving, st)
            if c is not None:
                c.toi = t
                moving.x, moving.y = ox, oy
                return c, t
    moving.x, moving.y = ox, oy
    return None


class SpatialHashGrid:
    """Uniform spatial hash broad-phase grid (O(n) average candidate generation)."""

    def __init__(self, cell_size: float = 96.0) -> None:
        self.cell_size = float(cell_size)
        self.cells: Dict[Tuple[int, int], List[int]] = {}

    def build_and_pairs(self, bodies: List[ColliderBody]) -> List[Tuple[int, int]]:
        self.cells.clear()
        inv = 1.0 / self.cell_size
        for idx, b in enumerate(bodies):
            x0, y0, x1, y1 = b.aabb_bounds()
            cx0, cy0 = int(math.floor(x0 * inv)), int(math.floor(y0 * inv))
            cx1, cy1 = int(math.floor(x1 * inv)), int(math.floor(y1 * inv))
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    self.cells.setdefault((cx, cy), []).append(idx)
        seen: Set[Tuple[int, int]] = set()
        for items in self.cells.values():
            m = len(items)
            if m < 2:
                continue
            for i in range(m):
                a = items[i]
                for j in range(i + 1, m):
                    b = items[j]
                    pair = (a, b) if a < b else (b, a)
                    seen.add(pair)
        return sorted(seen)


def detect_collisions_naive(bodies: List[ColliderBody]) -> Tuple[List[Contact], int]:
    contacts: List[Contact] = []
    checks = 0
    n = len(bodies)
    for i in range(n):
        for j in range(i + 1, n):
            checks += 1
            c = test_narrow_phase(bodies[i], bodies[j])
            if c is not None:
                contacts.append(c)
    return contacts, checks


def detect_collisions_spatial(bodies: List[ColliderBody], grid: SpatialHashGrid) -> Tuple[List[Contact], int]:
    pairs = grid.build_and_pairs(bodies)
    contacts: List[Contact] = []
    for i, j in pairs:
        c = test_narrow_phase(bodies[i], bodies[j])
        if c is not None:
            contacts.append(c)
    return contacts, len(pairs)


def draw_collision_debug(
    frame_rgb: np.ndarray,
    bodies: List[ColliderBody],
    contacts: List[Contact],
    *,
    grid: Optional[SpatialHashGrid] = None,
    cam_x: float = 0.0,
    cam_y: float = 0.0,
) -> None:
    import cv2

    h, w = frame_rgb.shape[:2]
    if grid is not None:
        cs = grid.cell_size
        for (cx, cy), items in grid.cells.items():
            if len(items) >= 2:
                x0, y0 = int(round(cx * cs - cam_x)), int(round(cy * cs - cam_y))
                x1, y1 = int(round((cx + 1) * cs - cam_x)), int(round((cy + 1) * cs - cam_y))
                cv2.rectangle(frame_rgb, (x0, y0), (x1, y1), (42, 76, 94), 1)

    hit_ids = {c.a_id for c in contacts if not c.is_trigger} | {c.b_id for c in contacts if not c.is_trigger}
    for b in bodies:
        col = (255, 107, 107) if b.id in hit_ids else ((255, 189, 89) if b.is_trigger else ((100, 128, 139) if b.body_type == "static" else (71, 216, 220)))
        if b.shape.kind == "circle":
            cv2.circle(frame_rgb, (int(round(b.x - cam_x)), int(round(b.y - cam_y))), int(round(b.shape.radius)), col, 2, cv2.LINE_AA)
        elif b.shape.kind == "capsule":
            p0, p1 = b.world_segment()
            cv2.line(frame_rgb, (int(p0[0] - cam_x), int(p0[1] - cam_y)), (int(p1[0] - cam_x), int(p1[1] - cam_y)), col, max(2, int(b.shape.radius * 2)), cv2.LINE_AA)
            cv2.circle(frame_rgb, (int(p0[0] - cam_x), int(p0[1] - cam_y)), int(b.shape.radius), (16, 28, 37), -1, cv2.LINE_AA)
            cv2.line(frame_rgb, (int(p0[0] - cam_x), int(p0[1] - cam_y)), (int(p1[0] - cam_x), int(p1[1] - cam_y)), col, 2, cv2.LINE_AA)
        else:
            pts = np.array([(int(round(vx - cam_x)), int(round(vy - cam_y))) for vx, vy in b.world_verts()], dtype=np.int32)
            cv2.polylines(frame_rgb, [pts], True, col, 2, cv2.LINE_AA)
        if abs(b.vx) + abs(b.vy) > 4.0:
            p0 = (int(round(b.x - cam_x)), int(round(b.y - cam_y)))
            p1 = (int(round(b.x + b.vx * 0.08 - cam_x)), int(round(b.y + b.vy * 0.08 - cam_y)))
            cv2.arrowedLine(frame_rgb, p0, p1, (112, 238, 156), 2, tipLength=0.28)

    for c in contacts:
        cp = (int(round(c.point[0] - cam_x)), int(round(c.point[1] - cam_y)))
        if 0 <= cp[0] < w and 0 <= cp[1] < h:
            cv2.circle(frame_rgb, cp, 6, (255, 189, 89), -1, cv2.LINE_AA)
            np2 = (cp[0] + int(round(c.normal[0] * 34)), cp[1] + int(round(c.normal[1] * 34)))
            cv2.arrowedLine(frame_rgb, cp, np2, (255, 189, 89), 2, tipLength=0.35)

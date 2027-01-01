"""EXP-36: Deterministic Grid A* Pathfinding, Steering & Navigation FSM (`navigation.py`).

Zero LLM per-frame decisions! Pure deterministic A*, octile heuristic, dynamic obstacle
replanning, steering behaviours (`seek`, `arrive`, `follow`, `avoid`, `separation`),
and 10-state high-level controller decoupled cleanly from low-level skeletal rigs.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

Vec2 = Tuple[float, float]
NAV_STATES = ("idle", "observe", "walk", "run", "avoid", "approach", "interact", "speak", "wait", "recover")


class NavGrid:
    def __init__(self, width_px: float, height_px: float, cell_px: float = 48.0) -> None:
        self.width_px = float(width_px)
        self.height_px = float(height_px)
        self.cell_px = float(cell_px)
        self.cols = max(1, int(math.ceil(width_px / cell_px)))
        self.rows = max(1, int(math.ceil(height_px / cell_px)))
        self.blocked: Set[Tuple[int, int]] = set()
        self.last_explored: List[Tuple[int, int]] = []
        self.last_replan_ms: float = 0.0

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        cx = max(0, min(self.cols - 1, int(x / self.cell_px)))
        cy = max(0, min(self.rows - 1, int(y / self.cell_px)))
        return cx, cy

    def cell_to_world(self, cx: int, cy: int) -> Vec2:
        return ((cx + 0.5) * self.cell_px, (cy + 0.5) * self.cell_px)

    def clear_obstacles(self) -> None:
        self.blocked.clear()

    def block_rect(self, x0: float, y0: float, x1: float, y1: float, pad: float = 0.0) -> None:
        c0, r0 = self.world_to_cell(x0 - pad, y0 - pad)
        c1, r1 = self.world_to_cell(x1 + pad, y1 + pad)
        for cx in range(c0, c1 + 1):
            for cy in range(r0, r1 + 1):
                self.blocked.add((cx, cy))

    def find_path(self, start_xy: Vec2, goal_xy: Vec2) -> Optional[List[Vec2]]:
        """8-connected A* with octile heuristic and corner-cutting prevention."""
        t0 = time.perf_counter()
        s = self.world_to_cell(*start_xy)
        g = self.world_to_cell(*goal_xy)
        self.last_explored = []
        if g in self.blocked:
            self.last_replan_ms = (time.perf_counter() - t0) * 1000.0
            return None

        def _h(a: Tuple[int, int], b: Tuple[int, int]) -> float:
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            return (dx + dy) + (1.41421356 - 2.0) * min(dx, dy)

        pq: List[Tuple[float, float, Tuple[int, int]]] = [(_h(s, g), 0.0, s)]
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {s: 0.0}
        closed: Set[Tuple[int, int]] = set()
        dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (-1, -1, 1.41421356)]

        while pq:
            _, cost, cur = heapq.heappop(pq)
            if cur in closed:
                continue
            closed.add(cur)
            self.last_explored.append(cur)
            if cur == g:
                cells = [cur]
                while cur in came:
                    cur = came[cur]
                    cells.append(cur)
                cells.reverse()
                self.last_replan_ms = (time.perf_counter() - t0) * 1000.0
                return [self.cell_to_world(cx, cy) for cx, cy in cells]
            for dx, dy, step_c in dirs:
                nxt = (cur[0] + dx, cur[1] + dy)
                if not (0 <= nxt[0] < self.cols and 0 <= nxt[1] < self.rows):
                    continue
                if nxt in self.blocked:
                    continue
                # Prevent diagonal corner-cutting through solid blocks
                if dx != 0 and dy != 0 and ((cur[0] + dx, cur[1]) in self.blocked or (cur[0], cur[1] + dy) in self.blocked):
                    continue
                nc = cost + step_c
                if nc < g_score.get(nxt, float("inf")):
                    g_score[nxt] = nc
                    came[nxt] = cur
                    heapq.heappush(pq, (nc + _h(nxt, g), nc, nxt))

        self.last_replan_ms = (time.perf_counter() - t0) * 1000.0
        return None


def steering_seek(pos: Vec2, target: Vec2, max_speed: float) -> Vec2:
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    d = math.hypot(dx, dy)
    if d < 1e-4:
        return (0.0, 0.0)
    return (dx / d * max_speed, dy / d * max_speed)


def steering_arrive(pos: Vec2, target: Vec2, max_speed: float, slow_radius: float = 90.0, tol: float = 8.0) -> Vec2:
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    d = math.hypot(dx, dy)
    if d <= tol:
        return (0.0, 0.0)
    spd = max_speed * min(1.0, d / max(1.0, slow_radius))
    return (dx / d * spd, dy / d * spd)


def steering_separation(pos: Vec2, neighbors: List[Vec2], min_dist: float = 84.0, weight: float = 240.0) -> Vec2:
    fx = fy = 0.0
    for nx, ny in neighbors:
        dx, dy = pos[0] - nx, pos[1] - ny
        d = math.hypot(dx, dy)
        if 1e-4 < d < min_dist:
            push = ((min_dist - d) / min_dist) * weight
            fx += (dx / d) * push
            fy += (dy / d) * push
    return (fx, fy)


@dataclass
class NavAgent:
    agent_id: str
    x: float
    y: float
    max_speed: float = 220.0
    arrival_tol: float = 18.0
    state: str = "idle"
    path: List[Vec2] = field(default_factory=list)
    wp_idx: int = 0
    vx: float = 0.0
    vy: float = 0.0
    dir_changes: int = 0
    _prev_ang: Optional[float] = None

    def set_path(self, path: Optional[List[Vec2]]) -> bool:
        if not path:
            self.path = []
            self.wp_idx = 0
            self.state = "wait"
            return False
        self.path = list(path)
        self.wp_idx = 0
        self.state = "walk"
        return True

    def step(self, dt: float, *, neighbors: Optional[List[Vec2]] = None) -> bool:
        """Advance agent along waypoints with separation steering. Returns True when arrived."""
        if not self.path or self.wp_idx >= len(self.path):
            self.vx = self.vy = 0.0
            if self.state == "walk":
                self.state = "idle"
            return True
        wp = self.path[self.wp_idx]
        if math.hypot(wp[0] - self.x, wp[1] - self.y) <= self.arrival_tol:
            self.wp_idx += 1
            if self.wp_idx >= len(self.path):
                self.vx = self.vy = 0.0
                self.state = "idle"
                return True
            wp = self.path[self.wp_idx]
        is_last = self.wp_idx == len(self.path) - 1
        dv = steering_arrive((self.x, self.y), wp, self.max_speed, 75.0, self.arrival_tol) if is_last else steering_seek((self.x, self.y), wp, self.max_speed)
        sep = steering_separation((self.x, self.y), neighbors or [])
        nvx, nvy = dv[0] + sep[0], dv[1] + sep[1]
        spd = math.hypot(nvx, nvy)
        if spd > self.max_speed:
            nvx, nvy = nvx / spd * self.max_speed, nvy / spd * self.max_speed
        if spd > 10.0:
            ang = math.atan2(nvy, nvx)
            if self._prev_ang is not None:
                diff = abs(((ang - self._prev_ang + math.pi) % math.tau) - math.pi)
                if diff > 0.65:
                    self.dir_changes += 1
            self._prev_ang = ang
        self.vx, self.vy = nvx, nvy
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.state = "avoid" if math.hypot(*sep) > 25.0 else "walk"
        return False


def draw_nav_debug(frame_rgb: np.ndarray, grid: NavGrid, path: Optional[List[Vec2]], *, ox: int = 0, oy: int = 0, scale: float = 1.0) -> None:
    import cv2

    cs = grid.cell_px * scale
    for cx, cy in grid.last_explored[:600]:
        x0, y0 = int(round(ox + cx * cs)), int(round(oy + cy * cs))
        cv2.rectangle(frame_rgb, (x0 + 1, y0 + 1), (int(round(x0 + cs - 1)), int(round(y0 + cs - 1))), (28, 56, 70), -1)
    for cx, cy in grid.blocked:
        x0, y0 = int(round(ox + cx * cs)), int(round(oy + cy * cs))
        cv2.rectangle(frame_rgb, (x0 + 1, y0 + 1), (int(round(x0 + cs - 1)), int(round(y0 + cs - 1))), (120, 52, 56), -1)
    if path and len(path) >= 2:
        pts = np.array([(int(round(ox + px * scale)), int(round(oy + py * scale))) for px, py in path], dtype=np.int32)
        cv2.polylines(frame_rgb, [pts], False, (112, 238, 156), 5, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame_rgb, tuple(p), 5, (255, 189, 89), -1, cv2.LINE_AA)

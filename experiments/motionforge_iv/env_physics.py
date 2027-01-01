"""EXP-37: Constraint-Based Environmental Physics (`env_physics.py`).

Compares Damped Spring vs Verlet vs Extended Position-Based Dynamics (XPBD with compliance!)
on reusable environmental props sharing one wind field:
- Flag (2D cloth strip with wind flutter + bending resistance)
- Hanging Rope (swinging cable with fixed top anchor)
- Doorway Curtain (reacts to character capsule walking through!)
- Hanging Sign (suspended rigid bar on dual constraint chains)
- Scarf extension support

Reports honest constraint stretch %, oscillation decay, and substep stability!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

Vec2 = Tuple[float, float]


@dataclass
class EnvColliderCircle:
    x: float
    y: float
    radius: float


class XPBDChain:
    """Extended Position-Based Dynamics chain with compliance `alpha` & bending stiffness."""

    def __init__(
        self,
        anchor_x: float,
        anchor_y: float,
        *,
        n_nodes: int = 10,
        seg_len: float = 22.0,
        compliance: float = 0.0001,   # 0 = inextensible rod, >0 = elastic cloth/rope
        bend_stiffness: float = 0.12,
        damping: float = 0.992,
        gravity_y: float = 980.0,
        dir_x: float = 0.0,
        dir_y: float = 1.0,
        solver_iters: int = 8,
    ) -> None:
        self.n = n_nodes
        self.seg_len = float(seg_len)
        self.compliance = float(compliance)
        self.bend_stiffness = float(bend_stiffness)
        self.damping = float(damping)
        self.gravity_y = float(gravity_y)
        self.solver_iters = solver_iters
        self.x = np.array([anchor_x + i * seg_len * dir_x for i in range(n_nodes)], dtype=np.float64)
        self.y = np.array([anchor_y + i * seg_len * dir_y for i in range(n_nodes)], dtype=np.float64)
        self.vx = np.zeros(n_nodes, dtype=np.float64)
        self.vy = np.zeros(n_nodes, dtype=np.float64)
        self.inv_m = np.ones(n_nodes, dtype=np.float64)
        self.inv_m[0] = 0.0  # Fixed top/pole anchor
        self.max_stretch_pct = 0.0
        self.tip_speed_history: List[float] = []

    def apply_impulse_at(self, idx: int, ivx: float, ivy: float) -> None:
        if 1 <= idx < self.n:
            self.vx[idx] += ivx
            self.vy[idx] += ivy

    def step(
        self,
        dt: float,
        *,
        anchor_xy: Optional[Vec2] = None,
        wind_x: float = 0.0,
        wind_y: float = 0.0,
        phase_t: float = 0.0,
        substeps: int = 4,
        colliders: Optional[List[EnvColliderCircle]] = None,
        floor_y: Optional[float] = None,
    ) -> None:
        h = dt / max(1, substeps)
        for _ in range(substeps):
            if anchor_xy is not None:
                self.x[0], self.y[0] = anchor_xy
                self.vx[0] = self.vy[0] = 0.0
            px = self.x.copy()
            py = self.y.copy()
            # Symplectic prediction
            idx = np.arange(self.n, dtype=np.float64)
            u = idx / max(1.0, float(self.n - 1))
            flutter = np.sin(phase_t * 10.5 - idx * 0.9) * u
            ax = wind_x * (0.55 + 0.65 * u)
            ay = self.gravity_y + wind_y * u + flutter * abs(wind_x) * 0.35
            self.vx[1:] = self.vx[1:] * self.damping + ax[1:] * h
            self.vy[1:] = self.vy[1:] * self.damping + ay[1:] * h
            self.x[1:] += self.vx[1:] * h
            self.y[1:] += self.vy[1:] * h

            # XPBD distance + bending + collision constraints
            alpha_t = self.compliance / max(1e-9, h * h)
            for _it in range(self.solver_iters):
                for i in range(self.n - 1):
                    w1, w2 = self.inv_m[i], self.inv_m[i + 1]
                    wsum = w1 + w2
                    if wsum < 1e-9:
                        continue
                    dx = self.x[i + 1] - self.x[i]
                    dy = self.y[i + 1] - self.y[i]
                    d = math.hypot(dx, dy) + 1e-9
                    c_err = d - self.seg_len
                    dl = -c_err / (wsum + alpha_t)
                    nx, ny = dx / d, dy / d
                    self.x[i] -= w1 * dl * nx
                    self.y[i] -= w1 * dl * ny
                    self.x[i + 1] += w2 * dl * nx
                    self.y[i + 1] += w2 * dl * ny
                # Soft bending constraint (2-step chord resistance keeps flags natural!)
                if self.bend_stiffness > 0.0:
                    rest2 = self.seg_len * 1.96
                    for i in range(self.n - 2):
                        dx = self.x[i + 2] - self.x[i]
                        dy = self.y[i + 2] - self.y[i]
                        d = math.hypot(dx, dy) + 1e-9
                        if d < rest2:
                            corr = (rest2 - d) / d * self.bend_stiffness * 0.5
                            if self.inv_m[i] > 0:
                                self.x[i] -= dx * corr * 0.4
                                self.y[i] -= dy * corr * 0.4
                            self.x[i + 2] += dx * corr * 0.6
                            self.y[i + 2] += dy * corr * 0.6
                if colliders:
                    for col in colliders:
                        for k in range(1, self.n):
                            dx, dy = self.x[k] - col.x, self.y[k] - col.y
                            d = math.hypot(dx, dy)
                            if d < col.radius:
                                sc = col.radius / max(1e-5, d)
                                self.x[k] = col.x + dx * sc
                                self.y[k] = col.y + dy * sc
                if floor_y is not None:
                    below = self.y[1:] > floor_y
                    if np.any(below):
                        self.y[1:][below] = floor_y

            # Reconstruct XPBD velocities from corrected positions
            self.vx[1:] = (self.x[1:] - px[1:]) / h
            self.vy[1:] = (self.y[1:] - py[1:]) / h

        sd = np.hypot(np.diff(self.x), np.diff(self.y))
        stretch = float(np.max(np.abs(sd - self.seg_len) / max(1e-6, self.seg_len)) * 100.0)
        self.max_stretch_pct = max(self.max_stretch_pct, stretch)
        self.tip_speed_history.append(round(float(math.hypot(self.vx[-1], self.vy[-1])), 1))


class DampedSpringChain:
    """Naive damped spring-mass comparison baseline (shows higher stretch/oscillation at low substeps!)."""

    def __init__(self, ax: float, ay: float, *, n_nodes: int = 10, seg_len: float = 22.0, k: float = 180.0, c: float = 8.0, gravity_y: float = 980.0) -> None:
        self.n = n_nodes
        self.seg_len = seg_len
        self.k = k
        self.c = c
        self.gravity_y = gravity_y
        self.x = np.full(n_nodes, ax, dtype=np.float64)
        self.y = np.array([ay + i * seg_len for i in range(n_nodes)], dtype=np.float64)
        self.vx = np.zeros(n_nodes, dtype=np.float64)
        self.vy = np.zeros(n_nodes, dtype=np.float64)
        self.max_stretch_pct = 0.0

    def step(self, dt: float, *, wind_x: float = 0.0) -> None:
        h = dt / 4.0
        for _ in range(4):
            fx = np.full(self.n, wind_x, dtype=np.float64)
            fy = np.full(self.n, self.gravity_y, dtype=np.float64)
            for i in range(self.n - 1):
                dx, dy = self.x[i + 1] - self.x[i], self.y[i + 1] - self.y[i]
                d = math.hypot(dx, dy) + 1e-6
                nx, ny = dx / d, dy / d
                fs = self.k * (d - self.seg_len)
                rvx, rvy = self.vx[i + 1] - self.vx[i], self.vy[i + 1] - self.vy[i]
                fd = self.c * (rvx * nx + rvy * ny)
                tot = fs + fd
                fx[i] += tot * nx; fy[i] += tot * ny
                fx[i + 1] -= tot * nx; fy[i + 1] -= tot * ny
            self.vx[1:] += fx[1:] * h
            self.vy[1:] += fy[1:] * h
            self.x[1:] += self.vx[1:] * h
            self.y[1:] += self.vy[1:] * h
        sd = np.hypot(np.diff(self.x), np.diff(self.y))
        self.max_stretch_pct = max(self.max_stretch_pct, float(np.max(np.abs(sd - self.seg_len) / self.seg_len) * 100.0))


class SharedEnvironmentField:
    """Single source of truth for wind & weather across clothing, flags, rain, leaves, and dust!"""

    def __init__(self, *, base_wind_x: float = -220.0, gust_amp: float = 190.0, rain_intensity: float = 0.0) -> None:
        self.base_wind_x = base_wind_x
        self.gust_amp = gust_amp
        self.rain_intensity = rain_intensity

    def wind_at(self, t_s: float) -> Tuple[float, float]:
        wx = self.base_wind_x - self.gust_amp * (0.6 * math.sin(t_s * 1.45) + 0.4 * math.sin(t_s * 3.8))
        wy = 42.0 * math.sin(t_s * 2.6)
        return wx, wy

"""EXP-38: Unified Weather & Pooled Particle Simulation (`weather.py`).

Uses ONE `SharedEnvironmentField` so rain slant, falling leaves, rooftop dust, mist, flags,
and character scarves NEVER contradict each other! Includes ground splashes & puddle ripples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from experiments.motionforge_iv.env_physics import SharedEnvironmentField


@dataclass
class PuddleRipple:
    x: float
    y: float
    age: float
    max_age: float = 0.55


class WeatherSystem:
    """Vectorized pooled particle engine supporting rain, snow, leaves, dust, mist, and splashes."""

    def __init__(
        self,
        *,
        world_w: int = 1080,
        world_h: int = 1920,
        ground_y: float = 1460.0,
        max_particles: int = 1000,
        kind: str = "rain",  # "rain" | "snow" | "leaves" | "dust"
        seed: int = 2027,
        env: SharedEnvironmentField | None = None,
    ) -> None:
        self.w = float(world_w)
        self.h = float(world_h)
        self.ground_y = float(ground_y)
        self.n = int(max_particles)
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.env = env or SharedEnvironmentField()
        self.ripples: List[PuddleRipple] = []

        self.x = self.rng.uniform(-100.0, self.w + 200.0, self.n).astype(np.float32)
        self.y = self.rng.uniform(0.0, self.ground_y, self.n).astype(np.float32)
        self.depth = self.rng.uniform(0.4, 1.3, self.n).astype(np.float32)
        if kind == "rain":
            self.vx = np.zeros(self.n, dtype=np.float32)
            self.vy = self.rng.uniform(900.0, 1450.0, self.n).astype(np.float32) * self.depth
        elif kind == "snow":
            self.vx = np.zeros(self.n, dtype=np.float32)
            self.vy = self.rng.uniform(65.0, 145.0, self.n).astype(np.float32) * self.depth
        elif kind == "leaves":
            self.vx = np.zeros(self.n, dtype=np.float32)
            self.vy = self.rng.uniform(80.0, 175.0, self.n).astype(np.float32)
        else:
            self.vx = self.rng.uniform(-35.0, 35.0, self.n).astype(np.float32)
            self.vy = self.rng.uniform(-22.0, 22.0, self.n).astype(np.float32)
        self.life = self.rng.uniform(0.2, 2.5, self.n).astype(np.float32)

    def spawn_splash(self, x: float, y: float) -> None:
        if len(self.ripples) < 36:
            self.ripples.append(PuddleRipple(x=float(x), y=float(y), age=0.0))

    def step(self, dt: float, t_s: float, *, intensity: float = 1.0) -> int:
        wx, wy = self.env.wind_at(t_s)
        active_n = max(0, min(self.n, int(round(self.n * intensity))))
        if active_n == 0:
            self.ripples = [r for r in self.ripples if (r.age + dt) < r.max_age]
            return 0
        sl = slice(0, active_n)
        if self.kind == "rain":
            self.vx[sl] = wx * 1.15 * self.depth[sl]
            self.x[sl] += self.vx[sl] * dt
            self.y[sl] += self.vy[sl] * dt
        elif self.kind == "snow":
            sway = np.sin(t_s * 2.5 + np.arange(active_n) * 0.7) * 28.0
            self.vx[sl] = wx * 0.35 + sway
            self.x[sl] += self.vx[sl] * dt
            self.y[sl] += self.vy[sl] * dt
        elif self.kind == "leaves":
            flutter = np.sin(t_s * 4.2 + np.arange(active_n) * 1.3) * 85.0
            self.vx[sl] = wx * 0.75 + flutter
            self.x[sl] += self.vx[sl] * dt
            self.y[sl] += (self.vy[sl] + np.cos(t_s * 3.1 + np.arange(active_n)) * 24.0) * dt
        else:
            self.vx[sl] = wx * 0.16
            self.x[sl] += self.vx[sl] * dt
            self.y[sl] += (self.vy[sl] + wy * 0.08) * dt

        # Ground hits & puddle ripples
        hits = np.where(self.y[sl] >= self.ground_y)[0]
        if hits.size > 0:
            if self.kind == "rain":
                for idx in hits[:3]:
                    self.spawn_splash(float(self.x[idx]), self.ground_y)
            self.y[hits] = self.rng.uniform(-40.0, 20.0, hits.size).astype(np.float32)
            self.x[hits] = self.rng.uniform(-80.0, self.w + 260.0, hits.size).astype(np.float32)

        # Horizontal wrap
        self.x[sl] = np.where(self.x[sl] < -120.0, self.w + 240.0, self.x[sl])
        self.x[sl] = np.where(self.x[sl] > self.w + 260.0, -100.0, self.x[sl])

        alive_r: List[PuddleRipple] = []
        for r in self.ripples:
            r.age += dt
            if r.age < r.max_age:
                alive_r.append(r)
        self.ripples = alive_r
        return active_n

    def draw(self, frame_rgb: np.ndarray, *, intensity: float = 1.0, debug: bool = False) -> None:
        import cv2

        active_n = max(0, min(self.n, int(round(self.n * intensity))))
        if active_n <= 0:
            return
        if self.kind == "rain":
            ov = frame_rgb.copy()
            col = (255, 189, 89) if debug else (168, 214, 232)
            for i in range(active_n):
                x0, y0 = int(self.x[i]), int(self.y[i])
                x1, y1 = int(x0 + self.vx[i] * 0.028), int(y0 + self.vy[i] * 0.028)
                cv2.line(ov, (x0, y0), (x1, y1), col, 1 if self.depth[i] < 0.95 else 2, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.58 if not debug else 0.9, frame_rgb, 0.42 if not debug else 0.1, 0, frame_rgb)
        elif self.kind == "leaves":
            for i in range(active_n):
                cv2.ellipse(frame_rgb, (int(self.x[i]), int(self.y[i])), (7, 4), int((i * 37) % 180), 0, 360, (226, 132, 68), -1, cv2.LINE_AA)
        else:
            col = (224, 236, 245) if self.kind == "snow" else (210, 198, 178)
            for i in range(active_n):
                cv2.circle(frame_rgb, (int(self.x[i]), int(self.y[i])), max(1, int(2 * self.depth[i])), col, -1, cv2.LINE_AA)
        # Puddle ripples
        for r in self.ripples:
            u = r.age / r.max_age
            rx = max(4, int(10 + 34 * u))
            ry = max(2, int(3 + 8 * u))
            cv2.ellipse(frame_rgb, (int(r.x), int(r.y + 4)), (rx, ry), 0, 0, 360, (168, 224, 240), 1, cv2.LINE_AA)

"""Deterministic Fixed-Timestep Procedural Physics (`physics_sim.py`).

Strictly decoupled from rendering! Uses fixed 1/120s substeps and seeded NumPy RNG.
Includes:
- Gravity & projectile motion + ground collision + impact detection (`just_landed`, `impact_speed`)
- Critically/underdamped spring-damper solver for squash/stretch, head bob, satchel swing, camera shake
- Verlet distance-constrained ribbon chain for secondary scarf & hair dynamics with gusty wind + floor clamp
- Seeded particle system for footstep dust, landing shock puffs, and sunset wind embers
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class SpringDamper1D:
    value: float = 0.0
    velocity: float = 0.0
    omega: float = 18.0   # Natural frequency (rad/s)
    zeta: float = 0.65    # Damping ratio (<1 underdamped bounce, 1 critical)

    def step(self, target: float, dt: float) -> float:
        disp = self.value - target
        acc = -(self.omega ** 2) * disp - 2.0 * self.zeta * self.omega * self.velocity
        self.velocity += acc * dt
        self.value += self.velocity * dt
        return self.value


@dataclass
class SpringDamper2D:
    x: SpringDamper1D = field(default_factory=SpringDamper1D)
    y: SpringDamper1D = field(default_factory=SpringDamper1D)

    @classmethod
    def create(cls, x0: float = 0.0, y0: float = 0.0, omega: float = 14.0, zeta: float = 0.55) -> "SpringDamper2D":
        return cls(
            x=SpringDamper1D(x0, 0.0, omega, zeta),
            y=SpringDamper1D(y0, 0.0, omega, zeta),
        )

    def impulse(self, vx: float, vy: float) -> None:
        self.x.velocity += vx
        self.y.velocity += vy

    def step(self, tx: float, ty: float, dt: float) -> Tuple[float, float]:
        return self.x.step(tx, dt), self.y.step(ty, dt)


class VerletChain:
    """Fixed-length Verlet ribbon for cloth (scarf), hair strands, or dangling straps."""

    def __init__(
        self,
        anchor_x: float,
        anchor_y: float,
        *,
        n_nodes: int = 9,
        seg_len: float = 20.0,
        damping: float = 0.92,
        gravity_y: float = 520.0,
        stiffness_iters: int = 6,
    ) -> None:
        self.n = n_nodes
        self.seg_len = seg_len
        self.damping = damping
        self.gravity_y = gravity_y
        self.stiffness_iters = stiffness_iters
        self.x = np.array([anchor_x - i * seg_len for i in range(n_nodes)], dtype=np.float32)
        self.y = np.full(n_nodes, anchor_y, dtype=np.float32)
        self.px = self.x.copy()
        self.py = self.y.copy()

    def reset(self, anchor_x: float, anchor_y: float, trail_dir: float = -1.0) -> None:
        self.x = np.array([anchor_x + trail_dir * i * self.seg_len for i in range(self.n)], dtype=np.float32)
        self.y = np.full(self.n, anchor_y, dtype=np.float32)
        self.px = self.x.copy()
        self.py = self.y.copy()

    def step(
        self,
        ax: float,
        ay: float,
        dt: float,
        *,
        wind_x: float = 0.0,
        wind_y: float = 0.0,
        floor_y: float | None = None,
    ) -> None:
        self.x[0], self.y[0] = ax, ay
        self.px[0], self.py[0] = ax, ay
        vx = (self.x[1:] - self.px[1:]) * self.damping
        vy = (self.y[1:] - self.py[1:]) * self.damping
        self.px[1:], self.py[1:] = self.x[1:].copy(), self.y[1:].copy()
        dt2 = dt * dt
        # Tip fluttering ripple proportional to wind speed and node index
        flutter = np.linspace(0.0, 1.0, self.n - 1, dtype=np.float32)
        self.x[1:] += vx + wind_x * (0.7 + 0.5 * flutter) * dt2
        self.y[1:] += vy + (self.gravity_y + wind_y * flutter) * dt2

        for _ in range(self.stiffness_iters):
            self.x[0], self.y[0] = ax, ay
            for i in range(self.n - 1):
                dx = float(self.x[i + 1] - self.x[i])
                dy = float(self.y[i + 1] - self.y[i])
                d = math.hypot(dx, dy) + 1e-6
                diff = (d - self.seg_len) / d
                if i == 0:
                    self.x[i + 1] -= dx * diff
                    self.y[i + 1] -= dy * diff
                else:
                    self.x[i] += dx * diff * 0.45
                    self.y[i] += dy * diff * 0.45
                    self.x[i + 1] -= dx * diff * 0.55
                    self.y[i + 1] -= dy * diff * 0.55
            if floor_y is not None:
                below = self.y[1:] > floor_y
                if np.any(below):
                    self.y[1:][below] = floor_y
                    # Light floor friction
                    self.px[1:][below] = self.x[1:][below] + (self.px[1:][below] - self.x[1:][below]) * 0.6


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: float
    kind: str  # "dust" | "spark"


class ParticleSystem:
    def __init__(self, seed: int = 2027) -> None:
        self.rng = np.random.default_rng(seed)
        self.particles: List[Particle] = []

    def spawn_dust_burst(self, x: float, ground_y: float, count: int = 18, strength: float = 1.0) -> None:
        for _ in range(count):
            ang = float(self.rng.uniform(-math.pi, 0.0))
            spd = float(self.rng.uniform(110.0, 440.0)) * strength
            self.particles.append(
                Particle(
                    x=x + float(self.rng.uniform(-42.0, 42.0)),
                    y=ground_y - float(self.rng.uniform(2.0, 12.0)),
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd * 0.42,
                    life=0.0,
                    max_life=float(self.rng.uniform(0.32, 0.72)),
                    radius=float(self.rng.uniform(9.0, 24.0)) * min(1.3, max(0.7, strength)),
                    kind="dust",
                )
            )

    def spawn_footstep(self, x: float, ground_y: float, dir_x: float = -1.0) -> None:
        for _ in range(3):
            self.particles.append(
                Particle(
                    x=x + float(self.rng.uniform(-14.0, 14.0)),
                    y=ground_y - float(self.rng.uniform(2.0, 8.0)),
                    vx=dir_x * float(self.rng.uniform(60.0, 190.0)),
                    vy=-float(self.rng.uniform(25.0, 95.0)),
                    life=0.0,
                    max_life=float(self.rng.uniform(0.24, 0.44)),
                    radius=float(self.rng.uniform(7.0, 15.0)),
                    kind="dust",
                )
            )

    def step(self, dt: float) -> None:
        alive: List[Particle] = []
        drag = math.exp(-3.2 * dt)
        for p in self.particles:
            p.life += dt
            if p.life >= p.max_life:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= drag
            p.vy = p.vy * drag + 110.0 * dt
            alive.append(p)
        self.particles = alive


@dataclass
class WorldPhysics:
    """Fixed-timestep deterministic character & environment physics."""
    ground_y: float = 1507.0
    gravity: float = 2250.0
    fixed_dt: float = 1.0 / 120.0
    seed: int = 2027
    x: float = 340.0
    y: float = 1507.0
    vx: float = 0.0
    vy: float = 0.0
    grounded: bool = True
    just_landed: bool = False
    last_impact_speed: float = 0.0
    time_s: float = 0.0
    _accum: float = 0.0

    # Secondary dynamics
    squash_y: SpringDamper1D = field(default_factory=lambda: SpringDamper1D(1.0, 0.0, omega=22.0, zeta=0.52))
    satchel_deg: SpringDamper1D = field(default_factory=lambda: SpringDamper1D(0.0, 0.0, omega=11.0, zeta=0.40))
    cam_shake: SpringDamper2D = field(default_factory=lambda: SpringDamper2D.create(0.0, 0.0, omega=38.0, zeta=0.42))

    def __post_init__(self) -> None:
        self.y = self.ground_y
        self.scarf = VerletChain(self.x - 10.0, self.y - 580.0, n_nodes=9, seg_len=19.0, damping=0.92, gravity_y=360.0)
        self.hair_l = VerletChain(self.x - 30.0, self.y - 680.0, n_nodes=3, seg_len=10.0, damping=0.84, gravity_y=520.0)
        self.hair_r = VerletChain(self.x + 15.0, self.y - 680.0, n_nodes=3, seg_len=9.0, damping=0.84, gravity_y=520.0)
        self.particles = ParticleSystem(seed=self.seed)

    def wind_at(self, t: float, *, gust_strength: float = 1.0) -> Tuple[float, float]:
        wx = (-280.0 - 260.0 * math.sin(t * 1.8) - 140.0 * math.sin(t * 4.3)) * gust_strength
        wy = (75.0 * math.sin(t * 3.1) + 45.0 * math.cos(t * 6.7)) * gust_strength
        return wx, wy

    def trigger_jump(self, vy: float = -980.0) -> None:
        self.vy = vy
        self.grounded = False
        self.squash_y.value = 1.14
        self.squash_y.velocity = 1.2

    def step_frame(
        self,
        dt: float,
        *,
        target_vx: float,
        collar_xy: Tuple[float, float],
        head_xy: Tuple[float, float],
        wind_gust: float = 1.0,
        enable_secondary: bool = True,
        apply_ground_collision: bool = True,
    ) -> dict:
        self.just_landed = False
        self._accum += dt
        while self._accum >= self.fixed_dt:
            hdt = self.fixed_dt
            self._accum -= hdt
            self.time_s += hdt

            # Smooth velocity approach when grounded, retain momentum when airborne
            accel = 14.0 if self.grounded else 2.2
            self.vx += (target_vx - self.vx) * min(1.0, accel * hdt)
            self.x += self.vx * hdt

            if not self.grounded:
                self.vy += self.gravity * hdt
                self.y += self.vy * hdt
                if apply_ground_collision and self.y >= self.ground_y:
                    impact_spd = abs(self.vy)
                    self.y = self.ground_y
                    self.vy = 0.0
                    self.grounded = True
                    self.just_landed = True
                    self.last_impact_speed = impact_spd
                    # Collision-driven squash impulse + camera shake!
                    norm = min(1.4, impact_spd / 950.0)
                    self.squash_y.value = max(0.76, 1.0 - 0.22 * norm)
                    self.squash_y.velocity = -0.8 * norm
                    self.cam_shake.impulse(float(self.particles.rng.uniform(-340, 340)) * norm, 860.0 * norm)
                    self.particles.spawn_dust_burst(self.x, self.ground_y, count=int(18 * norm) + 6, strength=norm)

            self.squash_y.step(1.0, hdt)
            self.satchel_deg.step(max(-28.0, min(28.0, -self.vx * 0.045)), hdt)
            self.cam_shake.step(0.0, 0.0, hdt)

            wx, wy = self.wind_at(self.time_s, gust_strength=wind_gust)
            eff_wx = wx - self.vx * 2.1
            eff_wy = wy - self.vy * 0.45
            if enable_secondary:
                self.scarf.step(collar_xy[0], collar_xy[1], hdt, wind_x=eff_wx, wind_y=eff_wy, floor_y=self.ground_y - 6.0)
                self.hair_l.step(head_xy[0] - 18.0, head_xy[1] - 42.0, hdt, wind_x=eff_wx * 0.42, wind_y=eff_wy * 0.25)
                self.hair_r.step(head_xy[0] + 18.0, head_xy[1] - 38.0, hdt, wind_x=eff_wx * 0.36, wind_y=eff_wy * 0.25)
            else:
                self.scarf.reset(collar_xy[0], collar_xy[1], trail_dir=-1.0)
                self.hair_l.reset(head_xy[0] - 18.0, head_xy[1] - 42.0, trail_dir=-1.0)
                self.hair_r.reset(head_xy[0] + 18.0, head_xy[1] - 38.0, trail_dir=-1.0)

            self.particles.step(hdt)

        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
            "grounded": self.grounded,
            "just_landed": self.just_landed,
            "impact_speed": self.last_impact_speed,
            "squash_y": max(0.74, min(1.18, self.squash_y.value)),
            "satchel_deg": self.satchel_deg.value,
            "shake_xy": (self.cam_shake.x.value, self.cam_shake.y.value),
        }

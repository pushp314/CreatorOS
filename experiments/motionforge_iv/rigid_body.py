"""EXP-33: Lightweight 2D Rigid Body Physics Engine (`rigid_body.py`).

Uses fixed-timestep Semi-Implicit Euler integration, impulse-based collision response with
angular velocity + Coulomb friction + Baumgarte position correction + sleeping for calm stacks.
Honestly tracks: penetration depth, resting jitter, momentum error, and mechanical energy
(only comparing energy drift in strictly elastic e=1, zero-friction, zero-damping control tests!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from experiments.motionforge_iv.collision import (
    ColliderBody,
    ColliderShape,
    Contact,
    SpatialHashGrid,
    detect_collisions_spatial,
)


@dataclass
class RigidBody:
    id: str
    shape: ColliderShape
    x: float
    y: float
    angle_rad: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    mass: float = 1.0
    restitution: float = 0.35
    friction: float = 0.45
    linear_damping: float = 0.01
    angular_damping: float = 0.02
    is_static: bool = False
    sleeping: bool = False
    sleep_timer: float = 0.0
    color_rgb: Tuple[int, int, int] = (71, 216, 220)
    label: str = ""
    material: str = "wood"  # "wood" | "concrete" | "metal" | "rubber"
    inv_mass: float = field(init=False)
    inv_inertia: float = field(init=False)

    def __post_init__(self) -> None:
        if self.is_static or self.mass <= 0.0:
            self.inv_mass = 0.0
            self.inv_inertia = 0.0
            return
        self.inv_mass = 1.0 / self.mass
        if self.shape.kind == "circle":
            inertia = 0.5 * self.mass * self.shape.radius ** 2
        else:
            w = self.shape.half_w * 2.0
            h = self.shape.half_h * 2.0
            inertia = (self.mass * (w * w + h * h)) / 12.0
        self.inv_inertia = 1.0 / max(1.0, inertia)

    def to_collider(self) -> ColliderBody:
        return ColliderBody(
            id=self.id, shape=self.shape, x=self.x, y=self.y, angle_rad=self.angle_rad,
            vx=self.vx, vy=self.vy, body_type=("static" if self.is_static else "dynamic"),
        )

    def wake(self) -> None:
        self.sleeping = False
        self.sleep_timer = 0.0


@dataclass
class CollisionEvent:
    a_id: str
    b_id: str
    impact_speed: float
    point: Tuple[float, float]
    material_a: str
    material_b: str


class RigidBodyWorld:
    def __init__(
        self,
        *,
        gravity_y: float = 1280.0,
        fixed_dt: float = 1.0 / 240.0,
        cell_size: float = 110.0,
        enable_sleep: bool = True,
        solver_iters: int = 8,
    ) -> None:
        self.gravity_y = float(gravity_y)
        self.fixed_dt = float(fixed_dt)
        self.grid = SpatialHashGrid(cell_size=cell_size)
        self.enable_sleep = enable_sleep
        self.solver_iters = solver_iters
        self.bodies: List[RigidBody] = []
        self._by_id: Dict[str, RigidBody] = {}
        self.last_contacts: List[Contact] = []
        self.events: List[CollisionEvent] = []
        self.max_penetration_px = 0.0
        self._accum = 0.0

    def add(self, rb: RigidBody) -> RigidBody:
        self.bodies.append(rb)
        self._by_id[rb.id] = rb
        return rb

    def get(self, bid: str) -> RigidBody:
        return self._by_id[bid]

    def total_momentum_x(self) -> float:
        return sum(b.mass * b.vx for b in self.bodies if not b.is_static)

    def total_kinetic_energy(self) -> float:
        ke = 0.0
        for b in self.bodies:
            if b.is_static:
                continue
            v2 = b.vx * b.vx + b.vy * b.vy
            inertia = 1.0 / b.inv_inertia if b.inv_inertia > 0 else 0.0
            ke += 0.5 * b.mass * v2 + 0.5 * inertia * b.omega * b.omega
        return ke

    def total_mechanical_energy(self, ref_y: float) -> float:
        pe = sum(b.mass * self.gravity_y * (ref_y - b.y) for b in self.bodies if not b.is_static)
        return self.total_kinetic_energy() + pe

    def step(self, dt: float) -> List[CollisionEvent]:
        self.events.clear()
        self._accum += dt
        while self._accum >= self.fixed_dt:
            self._step_fixed(self.fixed_dt)
            self._accum -= self.fixed_dt
        return list(self.events)

    def _step_fixed(self, h: float) -> None:
        # 1. Semi-implicit Euler force integration
        for b in self.bodies:
            if b.is_static or b.sleeping:
                continue
            b.vy += self.gravity_y * h
            damp_l = max(0.0, 1.0 - b.linear_damping * h)
            damp_a = max(0.0, 1.0 - b.angular_damping * h)
            b.vx *= damp_l
            b.vy *= damp_l
            b.omega *= damp_a
            b.x += b.vx * h
            b.y += b.vy * h
            b.angle_rad += b.omega * h

        # 2. Broad-phase + Narrow-phase collision detection
        cols = [b.to_collider() for b in self.bodies]
        contacts, _ = detect_collisions_spatial(cols, self.grid)
        self.last_contacts = contacts

        # 3. Sequential impulse velocity solver + Coulomb friction
        for it in range(self.solver_iters):
            for c in contacts:
                a = self._by_id[c.a_id]
                b = self._by_id[c.b_id]
                if (a.is_static or a.sleeping) and (b.is_static or b.sleeping):
                    continue
                nx, ny = c.normal
                rax, ray = c.point[0] - a.x, c.point[1] - a.y
                rbx, rby = c.point[0] - b.x, c.point[1] - b.y
                # Relative velocity at contact point (v_b - v_a)
                vax = a.vx - a.omega * ray
                vay = a.vy + a.omega * rax
                vbx = b.vx - b.omega * rby
                vby = b.vy + b.omega * rbx
                rvx, rvy = vbx - vax, vby - vay
                vel_n = rvx * nx + rvy * ny
                if vel_n > 0.0:
                    continue
                if it == 0 and abs(vel_n) > 85.0:
                    a.wake()
                    b.wake()
                    self.events.append(CollisionEvent(a.id, b.id, abs(vel_n), c.point, a.material, b.material))

                e = 0.0 if abs(vel_n) < 42.0 else min(a.restitution, b.restitution)
                ra_cn = rax * ny - ray * nx
                rb_cn = rbx * ny - rby * nx
                denom = a.inv_mass + b.inv_mass + ra_cn * ra_cn * a.inv_inertia + rb_cn * rb_cn * b.inv_inertia
                if denom < 1e-9:
                    continue
                j = -(1.0 + e) * vel_n / denom
                ix, iy = j * nx, j * ny
                if not a.is_static:
                    a.vx -= ix * a.inv_mass
                    a.vy -= iy * a.inv_mass
                    a.omega -= (rax * iy - ray * ix) * a.inv_inertia
                if not b.is_static:
                    b.vx += ix * b.inv_mass
                    b.vy += iy * b.inv_mass
                    b.omega += (rbx * iy - rby * ix) * b.inv_inertia

                # Tangent friction impulse
                tx, ty = rvx - vel_n * nx, rvy - vel_n * ny
                tln = math.hypot(tx, ty)
                if tln > 1e-6:
                    tx, ty = tx / tln, ty / tln
                    ra_ct = rax * ty - ray * tx
                    rb_ct = rbx * ty - rby * tx
                    t_den = a.inv_mass + b.inv_mass + ra_ct * ra_ct * a.inv_inertia + rb_ct * rb_ct * b.inv_inertia
                    jt = -(rvx * tx + rvy * ty) / max(1e-9, t_den)
                    mu = math.sqrt(a.friction * b.friction)
                    jt = max(-j * mu, min(j * mu, jt))
                    fx, fy = jt * tx, jt * ty
                    if not a.is_static:
                        a.vx -= fx * a.inv_mass
                        a.vy -= fy * a.inv_mass
                        a.omega -= (rax * fy - ray * fx) * a.inv_inertia
                    if not b.is_static:
                        b.vx += fx * b.inv_mass
                        b.vy += fy * b.inv_mass
                        b.omega += (rbx * fy - rby * fx) * b.inv_inertia

        # 4. Positional correction (prevents sinking stacks!)
        slop, percent = 0.35, 0.55
        for c in contacts:
            a = self._by_id[c.a_id]
            b = self._by_id[c.b_id]
            self.max_penetration_px = max(self.max_penetration_px, c.depth)
            inv_sum = a.inv_mass + b.inv_mass
            if inv_sum < 1e-9:
                continue
            corr = max(0.0, c.depth - slop) / inv_sum * percent
            cx, cy = c.normal[0] * corr, c.normal[1] * corr
            if not a.is_static:
                a.x -= cx * a.inv_mass
                a.y -= cy * a.inv_mass
            if not b.is_static:
                b.x += cx * b.inv_mass
                b.y += cy * b.inv_mass

        # 5. Sleeping threshold for rock-steady resting stacks
        if self.enable_sleep:
            for b in self.bodies:
                if b.is_static:
                    continue
                if math.hypot(b.vx, b.vy) < 10.0 and abs(b.omega) < 0.12:
                    b.sleep_timer += h
                    if b.sleep_timer > 0.45:
                        b.vx = b.vy = b.omega = 0.0
                        b.sleeping = True
                else:
                    b.sleep_timer = 0.0

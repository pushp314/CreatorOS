"""Reusable Fixed-Timestep Secondary Physics (`secondary_physics.py`, EXP-29).

Strictly decoupled from rendering! Fixes the MotionForge II `t=10.90s` deep-crouch scarf spike
and adds reusable, collision-safe, inertia-aware dynamics for any character rig:
- `SpringDamper1D` / `SpringDamper2D` (volume-preserving squash/stretch, head lag, camera shake)
- `VerletRibbon`: fixed-dt substepped Verlet chain with:
    * Hard anchor bound directly to evaluated world-bone coordinates (never approximated!)
    * Anchor velocity/impulse inertia clamping (stops crouch snap-teleport spikes!)
    * Per-substep velocity cap (`max_speed_px_s`) & segment stretch diagnostics
    * Circle/capsule torso obstacle repulsion (scarf/hair/jacket stay outside torso!)
    * Floor collision plane with sliding friction
    * Turbulent multi-harmonic gusting wind field
- `SecondaryRigPhysics`: manages scarf, dual hair strands, jacket hem, squash/stretch, and dust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class SpringDamper1D:
    value: float = 0.0
    velocity: float = 0.0
    omega: float = 18.0
    zeta: float = 0.65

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


@dataclass
class CapsuleCollider:
    ax: float
    ay: float
    bx: float
    by: float
    radius: float


def _push_out_of_capsule(x: float, y: float, cap: CapsuleCollider) -> Tuple[float, float, bool]:
    abx, aby = cap.bx - cap.ax, cap.by - cap.ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-6:
        cx, cy = cap.ax, cap.ay
    else:
        t = max(0.0, min(1.0, ((x - cap.ax) * abx + (y - cap.ay) * aby) / ab2))
        cx, cy = cap.ax + t * abx, cap.ay + t * aby
    dx, dy = x - cx, y - cy
    d = math.hypot(dx, dy)
    if d < cap.radius:
        if d < 1e-5:
            return cx - cap.radius, cy, True
        scale = cap.radius / d
        return cx + dx * scale, cy + dy * scale, True
    return x, y, False


class VerletRibbon:
    """Collision-safe, velocity-clamped Verlet chain for scarves, hair, straps, and jacket hems."""

    def __init__(
        self,
        anchor_x: float,
        anchor_y: float,
        *,
        n_nodes: int = 9,
        seg_len: float = 19.0,
        damping: float = 0.94,
        gravity_y: float = 480.0,
        stiffness_iters: int = 10,
        max_step_disp_px: float = 14.0,
        wind_gain: float = 1.0,
        trail_dir: float = -1.0,
    ) -> None:
        self.n = n_nodes
        self.seg_len = seg_len
        self.damping = damping
        self.gravity_y = gravity_y
        self.stiffness_iters = stiffness_iters
        self.max_step_disp_px = max_step_disp_px
        self.wind_gain = wind_gain
        self.x = np.array([anchor_x + trail_dir * i * seg_len * 0.90 for i in range(n_nodes)], dtype=np.float64)
        self.y = np.array([anchor_y + i * seg_len * 0.42 for i in range(n_nodes)], dtype=np.float64)
        self.px = self.x.copy()
        self.py = self.y.copy()
        self.last_ax = float(anchor_x)
        self.last_ay = float(anchor_y)
        self.max_stretch_ratio = 0.0
        self.max_node_speed_px_s = 0.0
        self.max_above_anchor_px = 0.0

    def reset(self, anchor_x: float, anchor_y: float, trail_dir: float = -1.0) -> None:
        self.x = np.array([anchor_x + trail_dir * i * self.seg_len * 0.90 for i in range(self.n)], dtype=np.float64)
        self.y = np.array([anchor_y + i * self.seg_len * 0.42 for i in range(self.n)], dtype=np.float64)
        self.px = self.x.copy()
        self.py = self.y.copy()
        self.last_ax = float(anchor_x)
        self.last_ay = float(anchor_y)
        self.max_stretch_ratio = 0.0
        self.max_node_speed_px_s = 0.0
        self.max_above_anchor_px = 0.0

    def step(
        self,
        ax: float,
        ay: float,
        dt: float,
        *,
        wind_x: float = 0.0,
        wind_y: float = 0.0,
        floor_y: float | None = None,
        colliders: List[CapsuleCollider] | None = None,
        collide_start_idx: int = 2,
        flutter_phase: float = 0.0,
        keep_below_head_y: float | None = None,
    ) -> None:
        if dt <= 0.0:
            return
        # Guard against sudden anchor jumps (e.g. scene cuts or deep landing crouch snaps):
        # absorb excessive anchor delta into previous positions so free tips don't whip skyward!
        dax = ax - self.last_ax
        day = ay - self.last_ay
        jump = math.hypot(dax, day)
        max_anchor_follow = 12.0
        if jump > max_anchor_follow:
            absorb = (jump - max_anchor_follow) / jump
            self.px[1:] += dax * absorb * 0.85
            self.py[1:] += day * absorb * 0.85
            self.x[1:] += dax * absorb * 0.45
            self.y[1:] += day * absorb * 0.45
        self.last_ax = float(ax)
        self.last_ay = float(ay)

        # Clamped Verlet velocity integration
        vx = (self.x[1:] - self.px[1:]) * self.damping
        vy = (self.y[1:] - self.py[1:]) * self.damping
        spd = np.hypot(vx, vy)
        over = spd > self.max_step_disp_px
        if np.any(over):
            scale = self.max_step_disp_px / np.maximum(spd[over], 1e-6)
            vx[over] *= scale
            vy[over] *= scale

        self.px[1:], self.py[1:] = self.x[1:].copy(), self.y[1:].copy()
        dt2 = dt * dt
        idx = np.arange(1, self.n, dtype=np.float64)
        u = idx / max(1.0, float(self.n - 1))
        # Natural traveling-wave flutter along ribbon tail
        wave = np.sin(flutter_phase * 11.0 - idx * 0.85) * (0.28 + 0.72 * u)
        self.x[1:] += vx + wind_x * self.wind_gain * (0.65 + 0.55 * u) * dt2
        self.y[1:] += vy + (self.gravity_y + wind_y * self.wind_gain * u + wave * abs(wind_x) * 0.35) * dt2

        # Iterative collision + clamp + distance projection (distance LAST guarantees low stretch!)
        for _ in range(self.stiffness_iters):
            if colliders:
                for k in range(max(1, collide_start_idx), self.n):
                    xk, yk = float(self.x[k]), float(self.y[k])
                    hit_any = False
                    for cap in colliders:
                        xk, yk, hit = _push_out_of_capsule(xk, yk, cap)
                        hit_any = hit_any or hit
                    if hit_any:
                        self.x[k], self.y[k] = xk, yk
            if keep_below_head_y is not None:
                above = self.y[1:] < keep_below_head_y
                if np.any(above):
                    self.y[1:][above] = keep_below_head_y
                    self.py[1:][above] = np.minimum(self.py[1:][above], keep_below_head_y)
            if floor_y is not None:
                below = self.y[1:] > floor_y
                if np.any(below):
                    self.y[1:][below] = floor_y
                    self.px[1:][below] = self.x[1:][below] + (self.px[1:][below] - self.x[1:][below]) * 0.55
            self.x[0], self.y[0] = ax, ay
            for i in range(self.n - 1):
                dx = self.x[i + 1] - self.x[i]
                dy = self.y[i + 1] - self.y[i]
                d = math.hypot(dx, dy) + 1e-9
                diff = (d - self.seg_len) / d
                if i == 0:
                    self.x[i + 1] -= dx * diff
                    self.y[i + 1] -= dy * diff
                else:
                    self.x[i] += dx * diff * 0.35
                    self.y[i] += dy * diff * 0.35
                    self.x[i + 1] -= dx * diff * 0.65
                    self.y[i + 1] -= dy * diff * 0.65

        # Exact Position-Based Dynamics follow-the-leader projection guarantees zero runaway stretch
        # without ever mutating node 0 (anchor)! Re-check head ceiling/floor lightly without inflating seg_len.
        self.x[0], self.y[0] = ax, ay
        for i in range(self.n - 1):
            dx = self.x[i + 1] - self.x[i]
            dy = self.y[i + 1] - self.y[i]
            d = math.hypot(dx, dy) + 1e-9
            self.x[i + 1] = self.x[i] + dx * (self.seg_len / d)
            self.y[i + 1] = self.y[i] + dy * (self.seg_len / d)
            if floor_y is not None and self.y[i + 1] > floor_y:
                self.y[i + 1] = floor_y
                dx2 = self.x[i + 1] - self.x[i]
                dy2 = self.y[i + 1] - self.y[i]
                horiz = math.sqrt(max(0.0, self.seg_len * self.seg_len - dy2 * dy2))
                self.x[i + 1] = self.x[i] + (math.copysign(horiz, dx2) if abs(dx2) > 1e-4 else -horiz)
            if keep_below_head_y is not None and self.y[i + 1] < keep_below_head_y:
                self.y[i + 1] = keep_below_head_y
                dx2 = self.x[i + 1] - self.x[i]
                dy2 = self.y[i + 1] - self.y[i]
                horiz = math.sqrt(max(0.0, self.seg_len * self.seg_len - dy2 * dy2))
                self.x[i + 1] = self.x[i] + (math.copysign(horiz, dx2) if abs(dx2) > 1e-4 else -horiz)

        # Record honest stability telemetry (no clamping of telemetry!)
        seg_d = np.hypot(np.diff(self.x), np.diff(self.y))
        stretch = float(np.max(np.abs(seg_d - self.seg_len) / max(1e-6, self.seg_len)))
        self.max_stretch_ratio = max(self.max_stretch_ratio, stretch)
        inst_spd = float(np.max(np.hypot(self.x[1:] - self.px[1:], self.y[1:] - self.py[1:])) / max(1e-6, dt))
        self.max_node_speed_px_s = max(self.max_node_speed_px_s, inst_spd)
        self.max_above_anchor_px = max(self.max_above_anchor_px, float(ay - np.min(self.y[1:])))


@dataclass
class DustParticle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: float


class DustSystem:
    def __init__(self, seed: int = 2027) -> None:
        self.rng = np.random.default_rng(seed)
        self.items: List[DustParticle] = []

    def spawn_burst(self, x: float, ground_y: float, count: int = 16, strength: float = 1.0) -> None:
        for _ in range(count):
            ang = float(self.rng.uniform(-math.pi, 0.0))
            spd = float(self.rng.uniform(110.0, 420.0)) * strength
            self.items.append(DustParticle(
                x=x + float(self.rng.uniform(-38.0, 38.0)),
                y=ground_y - float(self.rng.uniform(2.0, 10.0)),
                vx=math.cos(ang) * spd,
                vy=math.sin(ang) * spd * 0.38,
                life=0.0,
                max_life=float(self.rng.uniform(0.30, 0.68)),
                radius=float(self.rng.uniform(8.0, 22.0)) * min(1.3, max(0.7, strength)),
            ))

    def spawn_footstep(self, x: float, ground_y: float, dir_x: float = -1.0) -> None:
        for _ in range(3):
            self.items.append(DustParticle(
                x=x + float(self.rng.uniform(-12.0, 12.0)),
                y=ground_y - float(self.rng.uniform(2.0, 6.0)),
                vx=dir_x * float(self.rng.uniform(55.0, 180.0)),
                vy=-float(self.rng.uniform(22.0, 88.0)),
                life=0.0,
                max_life=float(self.rng.uniform(0.22, 0.42)),
                radius=float(self.rng.uniform(6.0, 14.0)),
            ))

    def step(self, dt: float) -> None:
        drag = math.exp(-3.2 * dt)
        alive: List[DustParticle] = []
        for p in self.items:
            p.life += dt
            if p.life >= p.max_life:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= drag
            p.vy = p.vy * drag + 110.0 * dt
            alive.append(p)
        self.items = alive


class SecondaryRigPhysics:
    """Reusable decoupled fixed-dt world & secondary cloth/hair/jacket solver."""

    def __init__(
        self,
        *,
        ground_y: float = 1460.0,
        start_x: float = 380.0,
        gravity: float = 2250.0,
        fixed_dt: float = 1.0 / 240.0,
        constraint_iters: int = 10,
        seed: int = 2027,
        trail_dir: float = -1.0,
    ) -> None:
        self.ground_y = float(ground_y)
        self.gravity = float(gravity)
        self.fixed_dt = float(fixed_dt)
        self.x = float(start_x)
        self.y = float(ground_y)
        self.vx = 0.0
        self.vy = 0.0
        self.grounded = True
        self.just_landed = False
        self.last_impact_speed = 0.0
        self.time_s = 0.0
        self._accum = 0.0
        self.trail_dir = trail_dir

        self.squash_y = SpringDamper1D(1.0, 0.0, omega=22.0, zeta=0.52)
        self.head_lag_deg = SpringDamper1D(0.0, 0.0, omega=15.0, zeta=0.58)
        self.cam_shake = SpringDamper2D.create(0.0, 0.0, omega=38.0, zeta=0.45)

        self.scarf = VerletRibbon(
            self.x, self.y - 540.0, n_nodes=10, seg_len=17.5,
            damping=0.94, gravity_y=520.0, stiffness_iters=max(24, constraint_iters),
            max_step_disp_px=5.5, wind_gain=1.0, trail_dir=trail_dir,
        )
        self.hair_back = VerletRibbon(
            self.x, self.y - 620.0, n_nodes=6, seg_len=11.5,
            damping=0.91, gravity_y=760.0, stiffness_iters=constraint_iters,
            max_step_disp_px=8.0, wind_gain=0.55, trail_dir=trail_dir,
        )
        self.jacket_hem_l = VerletRibbon(
            self.x, self.y - 310.0, n_nodes=4, seg_len=7.5,
            damping=0.88, gravity_y=2100.0, stiffness_iters=constraint_iters,
            max_step_disp_px=6.0, wind_gain=0.18, trail_dir=trail_dir,
        )
        self.jacket_hem_r = VerletRibbon(
            self.x, self.y - 310.0, n_nodes=4, seg_len=7.5,
            damping=0.88, gravity_y=2100.0, stiffness_iters=constraint_iters,
            max_step_disp_px=6.0, wind_gain=0.15, trail_dir=trail_dir,
        )
        self.particles = DustSystem(seed=seed)
        self._anchors_initialized = False
        self._prev_collar: Tuple[float, float] = (0.0, 0.0)
        self._prev_hair: Tuple[float, float] = (0.0, 0.0)
        self._prev_hem_l: Tuple[float, float] = (0.0, 0.0)
        self._prev_hem_r: Tuple[float, float] = (0.0, 0.0)

    def wind_at(self, t: float, gust_strength: float = 1.0) -> Tuple[float, float]:
        wx = (-240.0 - 290.0 * math.sin(t * 1.65) - 160.0 * math.sin(t * 4.1)) * gust_strength * (-self.trail_dir)
        wy = (65.0 * math.sin(t * 2.9) + 38.0 * math.cos(t * 6.3)) * gust_strength
        return wx, wy

    def trigger_jump(self, vy: float = -1040.0) -> None:
        self.vy = float(vy)
        self.grounded = False
        self.squash_y.value = 1.15
        self.squash_y.velocity = 1.3

    def reset_chains_to_anchors(self, collar_xy: Tuple[float, float], hair_xy: Tuple[float, float], hem_l: Tuple[float, float], hem_r: Tuple[float, float]) -> None:
        self.scarf.reset(collar_xy[0], collar_xy[1], trail_dir=self.trail_dir)
        self.hair_back.reset(hair_xy[0], hair_xy[1], trail_dir=self.trail_dir)
        self.jacket_hem_l.reset(hem_l[0], hem_l[1], trail_dir=self.trail_dir)
        self.jacket_hem_r.reset(hem_r[0], hem_r[1], trail_dir=self.trail_dir)
        self._anchors_initialized = True
        self._prev_collar = collar_xy
        self._prev_hair = hair_xy
        self._prev_hem_l = hem_l
        self._prev_hem_r = hem_r

    def step_frame(
        self,
        dt: float,
        *,
        target_vx: float,
        collar_xy: Tuple[float, float],
        hair_xy: Tuple[float, float],
        hem_l_xy: Tuple[float, float],
        hem_r_xy: Tuple[float, float],
        torso_capsule: CapsuleCollider | None = None,
        head_top_y: float | None = None,
        wind_gust: float = 1.0,
        max_accel_px_s2: float = 1800.0,
        enable_secondary: bool = True,
    ) -> dict:
        if not self._anchors_initialized:
            self.reset_chains_to_anchors(collar_xy, hair_xy, hem_l_xy, hem_r_xy)

        self.just_landed = False
        self._accum += dt
        prev_vx = self.vx
        n_sub = max(1, int(self._accum / self.fixed_dt))
        substeps = 0
        c0, h0, hl0, hr0 = self._prev_collar, self._prev_hair, self._prev_hem_l, self._prev_hem_r
        while self._accum >= self.fixed_dt:
            hdt = self.fixed_dt
            self._accum -= hdt
            self.time_s += hdt
            substeps += 1
            alpha = min(1.0, substeps / n_sub)
            c_sub = (c0[0] + (collar_xy[0] - c0[0]) * alpha, c0[1] + (collar_xy[1] - c0[1]) * alpha)
            h_sub = (h0[0] + (hair_xy[0] - h0[0]) * alpha, h0[1] + (hair_xy[1] - h0[1]) * alpha)
            hl_sub = (hl0[0] + (hem_l_xy[0] - hl0[0]) * alpha, hl0[1] + (hem_l_xy[1] - hl0[1]) * alpha)
            hr_sub = (hr0[0] + (hem_r_xy[0] - hr0[0]) * alpha, hr0[1] + (hem_r_xy[1] - hr0[1]) * alpha)

            # Finite acceleration ramp (realistic start/stop inertia!)
            dv = target_vx - self.vx
            max_dv = max_accel_px_s2 * hdt
            if abs(dv) > max_dv:
                self.vx += math.copysign(max_dv, dv)
            else:
                self.vx = target_vx
            self.x += self.vx * hdt

            if not self.grounded:
                self.vy += self.gravity * hdt
                self.y += self.vy * hdt
                if self.y >= self.ground_y:
                    self.y = self.ground_y
                    impact = abs(self.vy)
                    self.last_impact_speed = impact
                    self.vy = 0.0
                    self.grounded = True
                    self.just_landed = True
                    norm_imp = min(1.3, impact / 950.0)
                    self.squash_y.value = max(0.76, 1.0 - 0.17 * norm_imp)
                    self.squash_y.velocity = -0.9 * norm_imp
                    self.cam_shake.impulse(0.0, 260.0 * norm_imp)
                    self.particles.spawn_burst(self.x, self.ground_y, count=int(12 + 12 * norm_imp), strength=norm_imp)

            self.squash_y.step(1.0, hdt)
            accel_x = (self.vx - prev_vx) / max(1e-6, hdt)
            prev_vx = self.vx
            self.head_lag_deg.step(max(-12.0, min(12.0, -accel_x * 0.004)), hdt)
            self.cam_shake.step(0.0, 0.0, hdt)

            if enable_secondary:
                wx, wy = self.wind_at(self.time_s, gust_strength=wind_gust)
                # Apparent wind from character forward motion!
                rel_wx = wx - self.vx * 2.2
                rel_wy = wy - self.vy * 0.65
                colls = [torso_capsule] if torso_capsule is not None else None
                # Clamp scarf vertical excursion cleanly so tips never shoot above character's collar+36px on landing!
                scarf_cap_y = (c_sub[1] - 34.0) if head_top_y is None else max(head_top_y + 38.0, c_sub[1] - 58.0)
                self.scarf.step(
                    c_sub[0], c_sub[1], hdt,
                    wind_x=rel_wx, wind_y=rel_wy, floor_y=self.ground_y - 6.0,
                    colliders=colls, collide_start_idx=3, flutter_phase=self.time_s, keep_below_head_y=scarf_cap_y,
                )
                self.hair_back.step(
                    h_sub[0], h_sub[1], hdt,
                    wind_x=rel_wx * 0.75, wind_y=rel_wy * 0.4, floor_y=self.ground_y - 6.0,
                    colliders=colls, collide_start_idx=2, flutter_phase=self.time_s + 0.7,
                )
                self.jacket_hem_l.step(
                    hl_sub[0], hl_sub[1], hdt,
                    wind_x=rel_wx * 0.5, wind_y=rel_wy * 0.2, floor_y=self.ground_y - 8.0,
                    flutter_phase=self.time_s + 1.3,
                )
                self.jacket_hem_r.step(
                    hr_sub[0], hr_sub[1], hdt,
                    wind_x=rel_wx * 0.45, wind_y=rel_wy * 0.2, floor_y=self.ground_y - 8.0,
                    flutter_phase=self.time_s + 1.9,
                )
            self.particles.step(hdt)

        self._prev_collar = collar_xy
        self._prev_hair = hair_xy
        self._prev_hem_l = hem_l_xy
        self._prev_hem_r = hem_r_xy

        return {
            "x": self.x, "y": self.y, "vx": self.vx, "vy": self.vy,
            "grounded": self.grounded, "just_landed": self.just_landed,
            "last_impact_speed": self.last_impact_speed,
            "squash_y": self.squash_y.value,
            "squash_x": 1.0 / math.sqrt(max(0.55, self.squash_y.value)),
            "head_lag_deg": self.head_lag_deg.value,
            "cam_shake": (self.cam_shake.x.value, self.cam_shake.y.value),
            "substeps": substeps,
        }

    def stability_report(self) -> Dict[str, float]:
        return {
            "scarf_max_stretch_pct": round(self.scarf.max_stretch_ratio * 100.0, 3),
            "scarf_max_speed_px_s": round(self.scarf.max_node_speed_px_s, 1),
            "scarf_max_above_collar_px": round(self.scarf.max_above_anchor_px, 1),
            "hair_max_stretch_pct": round(self.hair_back.max_stretch_ratio * 100.0, 3),
            "hem_l_max_stretch_pct": round(self.jacket_hem_l.max_stretch_ratio * 100.0, 3),
            "hem_r_max_stretch_pct": round(self.jacket_hem_r.max_stretch_ratio * 100.0, 3),
        }

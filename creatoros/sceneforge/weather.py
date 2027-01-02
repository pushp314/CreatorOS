"""SF-03: Unified atmospheric weather & wind field (pooled NumPy particles, zero contradictions)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AtmospherePreset:
    preset_id: str
    kind: str  # "clear" | "dust" | "rain" | "storm"
    wind_base_px_s: float
    wind_gust_px_s: float
    particle_count: int
    fog_boost: float = 0.0
    lightning_interval_s: float = 0.0


ATMOSPHERE_PRESETS: Dict[str, AtmospherePreset] = {
    "clear": AtmospherePreset("clear", "clear", wind_base_px_s=18.0, wind_gust_px_s=10.0, particle_count=0),
    "dust": AtmospherePreset("dust", "dust", wind_base_px_s=55.0, wind_gust_px_s=35.0, particle_count=110, fog_boost=0.05),
    "rain": AtmospherePreset("rain", "rain", wind_base_px_s=-140.0, wind_gust_px_s=75.0, particle_count=420, fog_boost=0.14),
    "storm": AtmospherePreset("storm", "storm", wind_base_px_s=-280.0, wind_gust_px_s=140.0, particle_count=680, fog_boost=0.22, lightning_interval_s=3.4),
}


class WindField:
    """Single source of truth for wind velocity so rain slant, dust, haze & future cloth always agree."""

    def __init__(self, base_px_s: float = 20.0, gust_px_s: float = 12.0, freq_hz: float = 0.22) -> None:
        self.base_px_s = base_px_s
        self.gust_px_s = gust_px_s
        self.freq_hz = freq_hz

    def vx_at(self, t_s: float) -> float:
        return self.base_px_s + self.gust_px_s * (0.65 * math.sin(2.0 * math.pi * self.freq_hz * t_s) + 0.35 * math.sin(2.0 * math.pi * self.freq_hz * 2.13 * t_s + 0.7))


class SceneWeather:
    """Deterministic NumPy-pooled particle renderer supporting rain streaks, embers/dust, puddles & lightning."""

    def __init__(
        self,
        preset_id: str = "clear",
        *,
        width: int = 1080,
        height: int = 1920,
        ground_y: int = 1460,
        seed: int = 2027,
    ) -> None:
        self.w = float(width)
        self.h = float(height)
        self.ground_y = float(ground_y)
        self.rng = np.random.default_rng(seed)
        self.set_preset(preset_id)

    def set_preset(self, preset_id: str) -> None:
        self.preset = ATMOSPHERE_PRESETS[preset_id]
        self.wind = WindField(self.preset.wind_base_px_s, self.preset.wind_gust_px_s)
        n = self.preset.particle_count
        self.px = self.rng.uniform(0.0, self.w, n).astype(np.float32)
        self.py = self.rng.uniform(0.0, self.ground_y, n).astype(np.float32)
        self.depth = self.rng.uniform(0.45, 1.35, n).astype(np.float32)
        if self.preset.kind in ("rain", "storm"):
            self.vy = self.rng.uniform(1100.0, 1750.0, n).astype(np.float32) * self.depth
        else:
            self.vy = self.rng.uniform(-18.0, 26.0, n).astype(np.float32)
        # Pooled puddle ripples (only used for rain/storm)
        rn = 14 if self.preset.kind in ("rain", "storm") else 0
        self.rip_x = self.rng.uniform(60.0, self.w - 60.0, rn).astype(np.float32)
        self.rip_y = self.rng.uniform(self.ground_y + 18.0, min(self.h - 40.0, self.ground_y + 260.0), rn).astype(np.float32)
        self.rip_age = self.rng.uniform(0.0, 0.6, rn).astype(np.float32)

    def lightning_flash(self, t_s: float) -> float:
        iv = self.preset.lightning_interval_s
        if iv <= 0.0:
            return 0.0
        phase = t_s % iv
        if 0.0 <= phase < 0.07:
            return 0.92
        if 0.13 <= phase < 0.19:
            return 0.55
        return 0.0

    def step(self, dt: float, t_s: float) -> float:
        """Advance particles deterministically and return current wind velocity (px/s)."""
        wx = self.wind.vx_at(t_s)
        if self.px.size:
            self.px = (self.px + wx * self.depth * dt) % self.w
            self.py = self.py + self.vy * dt
            if self.preset.kind in ("rain", "storm"):
                hit = self.py >= self.ground_y
                if np.any(hit):
                    self.py[hit] = self.rng.uniform(-180.0, -10.0, int(np.sum(hit)))
                    self.px[hit] = self.rng.uniform(0.0, self.w, int(np.sum(hit)))
            else:
                self.py = self.py % max(100.0, self.ground_y)
        if self.rip_x.size:
            self.rip_age += dt
            done = self.rip_age >= 0.62
            if np.any(done):
                cnt = int(np.sum(done))
                self.rip_age[done] = 0.0
                self.rip_x[done] = self.rng.uniform(60.0, self.w - 60.0, cnt)
                self.rip_y[done] = self.rng.uniform(self.ground_y + 18.0, min(self.h - 40.0, self.ground_y + 260.0), cnt)
        return wx

    def render(self, img_rgb: np.ndarray, t_s: float, *, rim_rgb: Tuple[int, int, int] = (200, 224, 240)) -> None:
        """Draw pooled weather streaks/particles & ground puddle ripples onto `img_rgb` in place."""
        import cv2

        if self.px.size == 0:
            return
        wx = self.wind.vx_at(t_s)
        ov = img_rgb.copy()
        if self.preset.kind in ("rain", "storm"):
            col = (195, 222, 246)
            for i in range(self.px.size):
                x0 = int(self.px[i])
                y0 = int(self.py[i])
                if y0 < 0 or y0 > self.ground_y:
                    continue
                d = float(self.depth[i])
                x1 = int(x0 + wx * 0.026 * d)
                y1 = int(y0 + self.vy[i] * 0.024)
                cv2.line(ov, (x0, y0), (x1, min(int(self.ground_y), y1)), col, 1 if d < 1.0 else 2, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.42 if self.preset.kind == "rain" else 0.56, img_rgb, 0.58 if self.preset.kind == "rain" else 0.44, 0.0, img_rgb)
            # Puddle ripples
            for i in range(self.rip_x.size):
                u = float(self.rip_age[i]) / 0.62
                rx = max(4, int(6 + u * 38))
                ry = max(2, int(2 + u * 10))
                cv2.ellipse(img_rgb, (int(self.rip_x[i]), int(self.rip_y[i])), (rx, ry), 0.0, 0, 360, (148, 186, 212), 1, cv2.LINE_AA)
        else:
            for i in range(self.px.size):
                rad = max(2, int(round(2.5 * float(self.depth[i]))))
                cv2.circle(ov, (int(self.px[i]), int(self.py[i])), rad, rim_rgb, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.50, img_rgb, 0.50, 0.0, img_rgb)

"""SF-06: SceneForgeEngine implementing `creatoros.core.SceneForgeHook` with SHA-256 layer caching."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from creatoros.config import ROOT_DIR
from creatoros.core.event_bus import EventBus, EventType
from creatoros.sceneforge.continuity import validate_scene_continuity
from creatoros.sceneforge.library import get_scene_spec, list_scene_ids
from creatoros.sceneforge.lighting import LIGHTING_PRESETS, LightRig, apply_lighting_grade, build_sky_gradient, draw_contact_shadow
from creatoros.sceneforge.schema import PropPlacement, SceneSpec
from creatoros.sceneforge.weather import SceneWeather


class SceneForgeEngine:
    """Reusable multi-plane environment composer with deterministic SHA-256 layer caching."""

    def __init__(self, *, event_bus: Optional[EventBus] = None) -> None:
        self.event_bus = event_bus
        self._layer_cache: Dict[str, np.ndarray] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def resolve_environment(self, scene_id: str) -> Dict:
        """Implements `creatoros.core.SceneForgeHook`."""
        sc = get_scene_spec(scene_id)
        return sc.to_dict()

    def available_scenes(self) -> List[str]:
        return list_scene_ids()

    def _get_or_build_sky(self, scene: SceneSpec, rig: LightRig) -> np.ndarray:
        key = f"sky:{scene.content_hash(rig.preset_id)}"
        if key in self._layer_cache:
            self.cache_hits += 1
            return self._layer_cache[key]
        self.cache_misses += 1
        img = build_sky_gradient(scene.canvas_width_px, scene.canvas_height_px, rig, horizon_y=int(scene.ground.ground_y_px * 0.80))
        self._layer_cache[key] = img
        return img

    def _get_or_build_bg_image(self, asset_rel: str, w: int, h: int) -> np.ndarray:
        key = f"img:{asset_rel}:{w}x{h}"
        if key in self._layer_cache:
            self.cache_hits += 1
            return self._layer_cache[key]
        import cv2
        from PIL import Image
        self.cache_misses += 1
        full_p = ROOT_DIR / asset_rel
        im = np.asarray(Image.open(full_p).convert("RGB"))
        sc = h / float(im.shape[0])
        base = cv2.resize(im, (max(w, int(im.shape[1] * sc)), h), interpolation=cv2.INTER_CUBIC)
        flip = cv2.flip(base, 1)
        strip = base
        while strip.shape[1] < w * 2:
            strip = np.hstack([strip, flip if (strip.shape[1] // base.shape[1]) % 2 == 1 else base])
        self._layer_cache[key] = strip
        return strip

    def _get_or_build_procedural_layer(self, scene: SceneSpec, kind: str, rig: LightRig) -> np.ndarray:
        key = f"proc:{scene.content_hash(rig.preset_id)}:{kind}"
        if key in self._layer_cache:
            self.cache_hits += 1
            return self._layer_cache[key]
        import cv2
        self.cache_misses += 1
        w, h = scene.canvas_width_px, scene.canvas_height_px
        gy = scene.ground.ground_y_px
        canvas = np.zeros((h, w, 4), dtype=np.uint8)  # RGBA transparent backdrop!
        rng = np.random.default_rng(abs(hash(scene.scene_id + kind)) % (2**31))

        if kind == "procedural_skyline":
            x = 0
            while x < w:
                bw = int(rng.integers(75, 165))
                bh = int(rng.integers(320, 740))
                y0 = gy - bh
                col = (20, 30, 44, 255)
                cv2.rectangle(canvas, (x, y0), (x + bw - 6, gy), col, -1)
                # Subtle lit office windows
                for wy in range(y0 + 28, gy - 60, 42):
                    for wx in range(x + 14, x + bw - 24, 28):
                        if rng.random() < 0.28:
                            wc = (255, 210, 128, 220) if rng.random() < 0.65 else (95, 210, 232, 220)
                            cv2.rectangle(canvas, (wx, wy), (wx + 14, wy + 18), wc, -1)
                x += bw
        elif kind == "procedural_alley":
            # Framing left/right brick/concrete facades
            for (x0, x1) in ((0, 195), (w - 195, w)):
                cv2.rectangle(canvas, (x0, 180), (x1, gy), (26, 34, 46, 255), -1)
                for wy in range(280, gy - 160, 190):
                    wx0 = x0 + 30
                    wx1 = x1 - 30
                    cv2.rectangle(canvas, (wx0, wy), (wx1, wy + 110), (14, 22, 34, 255), -1)
                    if rng.random() < 0.65:
                        cv2.rectangle(canvas, (wx0 + 6, wy + 6), (wx1 - 6, wy + 104), (48, 86, 112, 220), -1)
                    cv2.rectangle(canvas, (wx0, wy), (wx1, wy + 110), (70, 90, 110, 255), 3)
            # Horizontal awning pipes / cable lines
            cv2.line(canvas, (195, 420), (w - 195, 470), (20, 26, 36, 240), 4)
            cv2.line(canvas, (195, 510), (w - 195, 490), (20, 26, 36, 220), 2)
        elif kind == "procedural_lab":
            # Rear architectural studio wall + massive skylight window + structural beams
            cv2.rectangle(canvas, (0, 240), (w, gy), (24, 38, 52, 255), -1)
            # Skylight window revealing live sky gradient behind!
            cv2.rectangle(canvas, (160, 290), (w - 160, 760), (0, 0, 0, 0), -1)
            cv2.rectangle(canvas, (160, 290), (w - 160, 760), (62, 92, 112, 255), 8)
            for bx in (400, 680):
                cv2.line(canvas, (bx, 290), (bx, 760), (50, 76, 94, 255), 6)
            # Clean acoustic wall panels
            for px in range(60, w - 60, 160):
                cv2.rectangle(canvas, (px, 820), (px + 136, gy - 40), (30, 48, 64, 255), -1)
                cv2.rectangle(canvas, (px, 820), (px + 136, gy - 40), (48, 74, 92, 255), 2)
            # Subtle CreatorOS accent LED strip along ceiling
            cv2.line(canvas, (0, 248), (w, 248), (rig.rim_rgb[0], rig.rim_rgb[1], rig.rim_rgb[2], 230), 6)

        self._layer_cache[key] = canvas
        return canvas

    def _alpha_blit(self, dst_rgb: np.ndarray, src_rgba: np.ndarray, offset_x: int = 0) -> None:
        h, w = dst_rgb.shape[:2]
        if offset_x == 0:
            a = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
            dst_rgb[:] = (dst_rgb.astype(np.float32) * (1.0 - a) + src_rgba[:, :, :3].astype(np.float32) * a).astype(np.uint8)
        else:
            ox = offset_x % w
            rolled = np.roll(src_rgba, -ox, axis=1)
            a = rolled[:, :, 3:4].astype(np.float32) / 255.0
            dst_rgb[:] = (dst_rgb.astype(np.float32) * (1.0 - a) + rolled[:, :, :3].astype(np.float32) * a).astype(np.uint8)

    def _draw_prop(self, img: np.ndarray, prop: PropPlacement, rig: LightRig, *, cam_x: float) -> None:
        import cv2
        px = int(round(prop.x_px - cam_x * (prop.parallax - 0.85) * 0.25))
        py = int(round(prop.y_px))
        hw = int(round(prop.width_px * 0.5))
        hh = int(round(prop.height_px))
        x0, x1, y0, y1 = px - hw, px + hw, py - hh, py
        if x1 < -200 or x0 > img.shape[1] + 200:
            return
        if prop.kind == "desk":
            cv2.rectangle(img, (x0, y0), (x1, y0 + 24), (58, 78, 94), -1)
            cv2.rectangle(img, (x0 + 22, y0 + 24), (x0 + 48, y1), (36, 50, 62), -1)
            cv2.rectangle(img, (x1 - 48, y0 + 24), (x1 - 22, y1), (36, 50, 62), -1)
            cv2.rectangle(img, (x0, y0), (x1, y0 + 24), (92, 120, 140), 2)
        elif prop.kind == "monitor":
            cv2.rectangle(img, (x0, y0), (x1, y1 - 14), (20, 30, 40), -1)
            glow = max(0.25, rig.practical_glow)
            sc_col = tuple(int(min(255, c * glow * 0.85)) for c in prop.color_rgb)
            cv2.rectangle(img, (x0 + 8, y0 + 8), (x1 - 8, y1 - 22), sc_col, -1)
            cv2.rectangle(img, (px - 10, y1 - 14), (px + 10, y1), (62, 82, 98), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1 - 14), prop.color_rgb, 2)
        elif prop.kind == "server_rack":
            cv2.rectangle(img, (x0, y0), (x1, y1), (20, 30, 42), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (58, 86, 102), 3)
            for ry in range(y0 + 36, y1 - 28, 44):
                cv2.rectangle(img, (x0 + 16, ry), (x1 - 16, ry + 26), (30, 44, 58), -1)
                if rig.practical_glow > 0.15:
                    cv2.circle(img, (x0 + 32, ry + 13), 5, prop.color_rgb, -1, cv2.LINE_AA)
                    cv2.circle(img, (x0 + 50, ry + 13), 4, (255, 189, 89), -1, cv2.LINE_AA)
        elif prop.kind == "lamp_post":
            cv2.rectangle(img, (px - 7, y0), (px + 7, y1), (36, 46, 56), -1)
            cv2.rectangle(img, (px - 34, y0), (px + 34, y0 + 22), (52, 66, 80), -1)
            if rig.practical_glow > 0.1:
                ov = img.copy()
                rad = int(165 * (0.65 + 0.35 * rig.practical_glow))
                cv2.circle(ov, (px, y0 + 26), rad, prop.color_rgb, -1, cv2.LINE_AA)
                cv2.addWeighted(ov, 0.24 * rig.practical_glow, img, 1.0 - 0.24 * rig.practical_glow, 0.0, img)
                cv2.circle(img, (px, y0 + 24), 14, (255, 250, 232), -1, cv2.LINE_AA)
        elif prop.kind == "neon_sign":
            cv2.rectangle(img, (x0, y0), (x1, y1), (18, 22, 32), -1)
            if rig.practical_glow > 0.1:
                ov = img.copy()
                cv2.rectangle(ov, (x0 - 18, y0 - 18), (x1 + 18, y1 + 18), prop.color_rgb, -1)
                cv2.addWeighted(ov, 0.20 * rig.practical_glow, img, 1.0 - 0.20 * rig.practical_glow, 0.0, img)
            cv2.rectangle(img, (x0, y0), (x1, y1), prop.color_rgb, 4)
            if prop.label:
                cv2.putText(img, prop.label, (x0 + 22, y0 + hh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (245, 252, 255), 3, cv2.LINE_AA)
        elif prop.kind in ("crate", "ac_unit"):
            cv2.rectangle(img, (x0, y0), (x1, y1), prop.color_rgb, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (26, 32, 38), 3)
            cv2.line(img, (x0, y0), (x1, y1), (36, 46, 56), 2)

    def render_background(
        self,
        scene: SceneSpec,
        *,
        lighting_id: Optional[str] = None,
        cam_x: float = 0.0,
        t_s: float = 0.0,
        weather: Optional[SceneWeather] = None,
    ) -> Tuple[np.ndarray, LightRig, float]:
        """Compose cached sky + parallax layers + ground plane + back props. Returns `(rgb, rig, flash)`."""
        import cv2
        rig = LIGHTING_PRESETS[lighting_id or scene.default_lighting]
        w, h = scene.canvas_width_px, scene.canvas_height_px
        gy = scene.ground.ground_y_px
        flash = weather.lightning_flash(t_s) if weather else 0.0

        # 1. Cached Sky Gradient
        frame = self._get_or_build_sky(scene, rig).copy()

        # 2. Midground & Background Layers
        for layer in scene.layers:
            if layer.kind == "sky":
                continue
            elif layer.kind == "image_bg" and layer.asset_path:
                strip = self._get_or_build_bg_image(layer.asset_path, w, h)
                ox = int(round(cam_x * layer.parallax)) % max(1, strip.shape[1] - w - 1)
                crop = apply_lighting_grade(strip[:, ox : ox + w], rig, lightning_flash=flash * 0.45)
                a = layer.opacity
                frame = (frame.astype(np.float32) * (1.0 - a) + crop.astype(np.float32) * a).astype(np.uint8)
            elif layer.kind in ("procedural_skyline", "procedural_alley", "procedural_lab"):
                rgba = self._get_or_build_procedural_layer(scene, layer.kind, rig)
                ox = int(round(cam_x * layer.parallax))
                self._alpha_blit(frame, rgba, offset_x=ox)
            elif layer.kind == "ground":
                mat = scene.ground.surface_material
                base_g = (42, 50, 58) if mat == "concrete" else ((34, 48, 60) if mat == "lab_tile" else (24, 30, 38))
                cv2.rectangle(frame, (0, gy), (w, h), base_g, -1)
                cv2.line(frame, (0, gy), (w, gy), (110, 134, 148), 4)
                # Parallax perspective grid/tiles on ground plane
                step = 110
                gx0 = -(int(round(cam_x * layer.parallax)) % step)
                for x in range(gx0, w + step, step):
                    cv2.line(frame, (x, gy), (x + int((x - w / 2) * 0.35), h), (58, 76, 90) if mat == "lab_tile" else (38, 46, 56), 2)
                if scene.ground.reflectivity > 0.25 and rig.practical_glow > 0.15:
                    # Subtle wet-asphalt reflection streaks under neon/lamps
                    ov = frame.copy()
                    for p in scene.props:
                        if p.emissive:
                            rx = int(round(p.x_px))
                            cv2.ellipse(ov, (rx, gy + 115), (72, 95), 0.0, 0, 360, p.color_rgb, -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, scene.ground.reflectivity * 0.32, frame, 1.0 - scene.ground.reflectivity * 0.32, 0.0, frame)

        # 3. Back props
        for p in scene.props:
            if p.layer == "props_back":
                self._draw_prop(frame, p, rig, cam_x=cam_x)

        # 4. Atmospheric fog haze lift near horizon
        fog_s = min(0.55, rig.fog_strength + (weather.preset.fog_boost if weather else 0.0))
        if fog_s > 0.02:
            haze = np.zeros_like(frame)
            haze[int(gy * 0.48) : gy] = rig.fog_rgb
            cv2.addWeighted(haze, fog_s * 0.35, frame, 1.0, 0.0, frame)
        if flash > 0.05:
            frame = np.clip(frame.astype(np.float32) + flash * 90.0, 0, 255).astype(np.uint8)
        return frame, rig, flash

    def render_foreground(
        self,
        frame: np.ndarray,
        scene: SceneSpec,
        rig: LightRig,
        *,
        cam_x: float = 0.0,
        t_s: float = 0.0,
        weather: Optional[SceneWeather] = None,
    ) -> None:
        import cv2
        w, h = scene.canvas_width_px, scene.canvas_height_px
        gy = scene.ground.ground_y_px
        for layer in scene.layers:
            if layer.kind == "fg_rail":
                step = 190
                ox = -(int(round(cam_x * layer.parallax)) % step)
                cv2.line(frame, (0, gy - 110), (w, gy - 110), (26, 34, 42), 10)
                for x in range(ox, w + step, step):
                    cv2.line(frame, (x, gy - 110), (x, h), (22, 30, 38), 10)
        if weather is not None:
            weather.render(frame, t_s, rim_rgb=rig.rim_rgb)

    def audit_continuity(
        self,
        scene: SceneSpec,
        *,
        lighting_id: Optional[str] = None,
        characters: Optional[List[Tuple[str, float, float]]] = None,
        cam_x: float = 0.0,
    ) -> dict:
        issues = validate_scene_continuity(scene, lighting_id=lighting_id, characters=characters, cam_x=cam_x)
        return {"ok": all(i.severity != "error" for i in issues), "issue_count": len(issues), "issues": [i.__dict__ for i in issues]}

"""SceneForge Video A — Engineering Test / Demonstration (`SF-LAB.mp4` -> `RS-0089`, `Non_Publishable/`).

Live 32-second animated showcase (`1080x1920`, `30 FPS`, `h264_videotoolbox`, `-14.8 LUFS`):
  00–09s: 3-environment parallax tour (`rooftop_sunset` -> `creatoros_lab` -> `city_alley_rain`)
          with real Kavi + zero-halo Mira sprites grounded on exact `ground_y=1460`!
  09–20s: Live 7-preset lighting sweep on `rooftop_sunset` (`dawn -> day -> golden_hour -> dusk
          -> night -> storm -> lab_cool`) showing directional contact shadow shifting with sun!
  20–27s: Live unified weather toggle (`clear -> dust -> rain -> storm` w/ puddle ripples & lightning)
  27–32s: Live Spatial Continuity Validator (`ground_drift` caught & fixed + cache hit counter!)
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.sceneforge import (
    LIGHTING_PRESETS,
    SceneForgeEngine,
    SceneWeather,
    compute_shadow_offset,
    draw_contact_shadow,
    get_scene_spec,
)
from experiments.motionforge.metrics import write_json
from experiments.motionforge_ii.compositor import get_font
from experiments.motionforge_iii.mf3_render import PAL, draw_label_pill

SF_DIR = Path(__file__).resolve().parent
VID_DIR = SF_DIR / "videos"
RES_DIR = SF_DIR / "results"
W, H, FPS, DUR = 1080, 1920, 30, 32.0


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _paste_grounded_sprite(dst_rgb: np.ndarray, src_rgba: np.ndarray, foot_x: float, ground_y: float, target_h: int, *, flip_x: bool = False, rim_rgb=None) -> None:
    sp = src_rgba[:, ::-1, :] if flip_x else src_rgba
    sc = target_h / float(sp.shape[0])
    nw = max(1, int(round(sp.shape[1] * sc)))
    resized = cv2.resize(sp, (nw, target_h), interpolation=cv2.INTER_AREA)
    x0 = int(round(foot_x - nw * 0.5))
    y0 = int(round(ground_y - target_h))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dst_rgb.shape[1], x0 + nw), min(dst_rgb.shape[0], y0 + target_h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    crop = resized[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    rgb = crop[:, :, :3].astype(np.float32)
    if rim_rgb is not None:
        # Subtle atmospheric rim tint so character feels integrated in night/golden/storm scenes!
        tint = np.asarray(rim_rgb, dtype=np.float32)
        rgb = np.clip(rgb * 0.88 + tint * 0.14, 0, 255)
    dst_rgb[dy0:dy1, dx0:dx1] = (dst_rgb[dy0:dy1, dx0:dx1].astype(np.float32) * (1.0 - alpha) + rgb * alpha).astype(np.uint8)


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads((RES_DIR / "sf_benchmarks.json").read_text(encoding="utf-8"))

    # Audio mastered via VoiceForge AudioEnhancer (generated beforehand in .venv-core!)
    master_m4a = SF_DIR / "sf_lab_master.m4a"
    if not master_m4a.is_file():
        raise FileNotFoundError(f"Missing {master_m4a}; generate it in .venv-core first!")

    # Load verified full-body sprites strictly as RGBA (BGRA -> RGBA!)
    kavi_rgba = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge/sprites/pose_neutral.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    mira_rgba = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_v/assets/mira_neutral_clean.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)

    eng = SceneForgeEngine()
    wx_dust = SceneWeather("dust", seed=101)
    wx_rain = SceneWeather("rain", seed=202)
    wx_storm = SceneWeather("storm", seed=303)
    wx_clear = SceneWeather("clear", seed=404)

    n_frames = int(round(DUR * FPS))
    dt = 1.0 / FPS
    light_order = ["dawn", "day", "golden_hour", "dusk", "night", "storm", "lab_cool"]
    out_mp4 = VID_DIR / "SF-LAB.mp4"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(master_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "4200k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7)): k for k in range(8)}
    tiles = [None] * 8
    t0 = time.perf_counter()

    try:
        for i in range(n_frames):
            t = i * dt
            # Subtle breathing bounce (never flat static slides!)
            breath_k = int(round(math.sin(t * 2.4) * 3.0))
            breath_m = int(round(math.sin(t * 2.2 + 1.1) * 3.0))
            cam_x = 180.0 + 160.0 * math.sin(t * 0.45)
            drift_err = 0.0

            if t < 9.0:
                seg_label = "SEGMENT 1: 3-ENVIRONMENT PARALLAX TOUR"
                if t < 3.0:
                    sc, lid, wx = get_scene_spec("rooftop_sunset"), "golden_hour", wx_dust
                elif t < 6.0:
                    sc, lid, wx = get_scene_spec("creatoros_lab"), "lab_cool", wx_clear
                else:
                    sc, lid, wx = get_scene_spec("city_alley_rain"), "night", wx_rain
            elif t < 20.0:
                seg_label = "SEGMENT 2: 7-PRESET LIGHTING & SHADOW SWEEP"
                sc = get_scene_spec("rooftop_sunset")
                idx = min(len(light_order) - 1, int((t - 9.0) / (11.0 / len(light_order))))
                lid = light_order[idx]
                wx = wx_storm if lid == "storm" else (wx_dust if lid in ("golden_hour", "dawn") else wx_clear)
            elif t < 27.0:
                seg_label = "SEGMENT 3: UNIFIED WEATHER & WIND FIELD"
                sc = get_scene_spec("city_alley_rain")
                wt = t - 20.0
                if wt < 1.6:
                    lid, wx = "night", wx_clear
                elif wt < 3.2:
                    lid, wx = "golden_hour", wx_dust
                elif wt < 5.1:
                    lid, wx = "night", wx_rain
                else:
                    lid, wx = "storm", wx_storm
            else:
                seg_label = "SEGMENT 4: SPATIAL CONTINUITY VALIDATOR"
                sc, lid, wx = get_scene_spec("creatoros_lab"), "lab_cool", wx_clear
                # Deliberately trigger ground_drift bug for 2.2s, then snap-lock back to ground_y!
                if 28.0 <= t < 30.2:
                    drift_err = 58.0

            wx_vel = wx.step(dt, t)
            frame, rig, flash = eng.render_background(sc, lighting_id=lid, cam_x=cam_x, t_s=t, weather=wx)
            gy = sc.ground.ground_y_px

            # Directional contact shadows matched to active LightRig!
            draw_contact_shadow(frame, 360.0, gy, rig, base_rx=76.0, base_ry=18.0, height_above_ground=drift_err)
            draw_contact_shadow(frame, 720.0, gy, rig, base_rx=72.0, base_ry=17.0, height_above_ground=0.0)
            _paste_grounded_sprite(frame, kavi_rgba, 360.0, gy - drift_err, 515 + breath_k, flip_x=False, rim_rgb=rig.rim_rgb)
            _paste_grounded_sprite(frame, mira_rgba, 720.0, gy, 505 + breath_m, flip_x=False, rim_rgb=rig.rim_rgb)
            eng.render_foreground(frame, sc, rig, cam_x=cam_x, t_s=t, weather=wx)

            # Continuity audit (real call!)
            audit = eng.audit_continuity(sc, lighting_id=lid, characters=[("kavi", 360.0, gy - drift_err), ("mira", 720.0, gy)], cam_x=cam_x)
            dx_sh, _ = compute_shadow_offset(rig, 515.0)

            # Visual debug line on ground_y during Segment 4!
            if t >= 27.0:
                cv2.line(frame, (0, gy), (W, gy), PAL["green"] if audit["ok"] else PAL["danger"], 4)
                if drift_err > 0:
                    cv2.line(frame, (360, int(gy - drift_err)), (360, gy), PAL["danger"], 5)

            pil = Image.fromarray(frame)
            d = ImageDraw.Draw(pil)
            # Clean top HUD
            d.rectangle([0, 0, W, 166], fill=(10, 18, 26))
            d.text((48, 30), "SF-LAB · SCENEFORGE ENGINEERING TEST", font=get_font(28, True), fill=PAL["cyan"])
            d.text((48, 72), seg_label, font=get_font(24, True), fill=PAL["amber"])
            d.text((48, 114), f"Scene: {sc.display_name}  ·  Light: {rig.display_name}  ·  Weather: {wx.preset.kind.upper()} ({wx_vel:+.0f} px/s)", font=get_font(20, False), fill=PAL["light"])

            # Bottom telemetry card (safe zone!)
            d.rounded_rectangle([44, 1525, W - 44, 1795], radius=18, fill=(10, 18, 26), outline=PAL["green"] if audit["ok"] else PAL["danger"], width=3)
            d.text((74, 1554), f"Layer Cache: {eng.cache_hits} hits / {eng.cache_misses} misses   ·   Shadow Throw dx={dx_sh:+.1f} px", font=get_font(22, True), fill=PAL["cyan"])
            status_txt = "CONTINUITY: PASS (0 errors, ground_y=1460 locked)" if audit["ok"] else f"CONTINUITY FAULT CAUGHT: ground_drift ({drift_err:.0f} px above floor!)"
            d.text((74, 1606), status_txt, font=get_font(22, True), fill=PAL["green"] if audit["ok"] else PAL["danger"])
            b_sc = bench["environments"][sc.scene_id]
            d.text((74, 1660), f"Bench ({sc.scene_id}): cold {b_sc['cold_ms']} ms  ->  warm {b_sc['warm_ms']} ms ({b_sc['warm_fps_cpu']} FPS CPU)", font=get_font(20, False), fill=PAL["light"])
            d.text((74, 1712), f"Zero paid APIs · Zero downloads · t={t:.2f}s / {DUR:.0f}s  ·  RS-0089", font=get_font(19, False), fill=PAL["label"])

            out_rgb = np.asarray(pil, dtype=np.uint8)
            proc.stdin.write(out_rgb.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(out_rgb, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    sheet_p = RES_DIR / "sheet_SF-LAB.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    qa = run_qa(out_mp4, min_duration=28.0, max_duration=36.0)
    rec = {
        "experiment_id": "SF-LAB",
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": DUR,
        "render_time_s": ren_s,
        "effective_fps": round(n_frames / max(0.01, ren_s), 2),
        "cache_hits": eng.cache_hits,
        "cache_misses": eng.cache_misses,
        "qa": qa,
    }
    write_json(RES_DIR / "raw_SF-LAB.json", rec)
    print(f"[sf-lab] DONE dur={DUR}s ren={ren_s}s fps={rec['effective_fps']} hits={eng.cache_hits}/{eng.cache_misses} qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


if __name__ == "__main__":
    main()

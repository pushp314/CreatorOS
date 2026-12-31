"""Project MotionForge — Experiment 001 Runner & 3-Approach Benchmark.

Renders three 12-second 1080x1920 30 FPS comparison videos using the EXACT same character & rooftop:
  - Approach A: Static illustration (hero composited on rooftop) + smooth camera pan/zoom
  - Approach B: 5 AI-generated full-body poses with procedural ease-in/out cross-dissolve transitions
  - Approach C: Extracted transparent RGBA sprites + multilayer parallax + physics jump trajectory +
                ground collision + Verlet scarf + optical-flow transition morph + camera tracking + FX

Measures real runtime, `/usr/bin/time -l` kernel peak RSS, swap growth, memory pressure, thermal
status, frame-to-frame motion energy, cross-pose histogram consistency, and 11/11 technical QA.
Saves contact sheets (`sheet_a.jpg`, `sheet_b.jpg`, `sheet_c.jpg`), `benchmarks.json`, and `RESULTS.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from creatoros.config import BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.render_sandbox import archive_experiment
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.animator import (
    VerletRibbon,
    apply_skeletal_warp,
    composite_rgba,
    draw_speedlines_bgr,
    ease_in_out_cubic,
    ease_out_back,
    optical_flow_blend,
)
from experiments.motionforge.metrics import run_timed_subprocess, sample_system_state, write_json

EXP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXP_DIR / "assets"
SPRITES_DIR = EXP_DIR / "sprites"
OUT_DIR = EXP_DIR / "videos"
RESULTS_DIR = EXP_DIR / "results"
FONT_BOLD = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD), size) if FONT_BOLD.is_file() else ImageFont.load_default()


def _load_pose_canvas(sprite_path: Path, uniform_scale: float, canvas_w: int = 620, canvas_h: int = 860) -> np.ndarray:
    """Place cropped sprite onto a common foot-aligned canvas using ONE uniform scale across all poses."""
    im = np.asarray(Image.open(sprite_path).convert("RGBA"))
    sh, sw = im.shape[:2]
    nw, nh = max(1, int(round(sw * uniform_scale))), max(1, int(round(sh * uniform_scale)))
    if nw > canvas_w - 20:
        sc2 = (canvas_w - 20) / nw
        nw, nh = max(1, int(nw * sc2)), max(1, int(nh * sc2))
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    x0 = (canvas_w - nw) // 2
    y0 = max(0, canvas_h - 36 - nh)
    y1 = min(canvas_h, y0 + nh)
    x1 = min(canvas_w, x0 + nw)
    canvas[y0:y1, x0:x1] = rs[: y1 - y0, : x1 - x0]
    return canvas


def _tile_wide_bg(bg_path: Path, world_w: int, height: int) -> np.ndarray:
    """Mirror-tile the wide sunset rooftop seamlessly for long camera tracking."""
    im = np.asarray(Image.open(bg_path).convert("RGB"))
    sc = height / im.shape[0]
    base = cv2.resize(im, (int(im.shape[1] * sc), height), interpolation=cv2.INTER_CUBIC)
    flip = cv2.flip(base, 1)
    strip = base
    use_flip = True
    while strip.shape[1] < world_w:
        strip = np.hstack([strip, flip if use_flip else base])
        use_flip = not use_flip
    return strip[:, :world_w].copy()


def _label_banner(rgb: np.ndarray, title: str, subtitle: str) -> None:
    im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle((36, 48, 720, 148), radius=20, fill=(14, 16, 26, 188), outline=(245, 178, 76, 180), width=2)
    d.text((60, 62), title, font=_font(34), fill=(255, 246, 224, 255))
    d.text((60, 106), subtitle, font=_font(22), fill=(255, 198, 96, 240))
    im.alpha_composite(ov)
    rgb[:] = np.asarray(im.convert("RGB"), dtype=np.uint8)


def _open_encoder(out_mp4: Path, w: int, h: int, fps: int, eco) -> subprocess.Popen:
    ffmpeg = resolve_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ], eco)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))


def _render_single_approach(approach: str) -> dict:
    """Called inside its own isolated subprocess so `/usr/bin/time -l` measures exact peak RSS per approach."""
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    eco = load_active_eco_profile(cfg["eco_profile"])
    w, h = cfg["video_size"]
    fps = int(cfg["fps"])
    dur = float(cfg["duration_s"])
    n_frames = int(round(dur * fps))
    tl = cfg["timeline"]
    phys = cfg["physics"]

    bg_world = _tile_wide_bg(ASSETS_DIR / f"{cfg['background']['id']}.png", 3400, h)
    ground_y = int(h * phys["ground_y_norm"])

    # Load sprites & common-aligned canvases
    smeta = json.loads((SPRITES_DIR / "sprites_meta.json").read_text(encoding="utf-8"))["sprites"]
    uniform_scale = 740.0 / float(smeta["pose_neutral"]["sprite_size"][1])
    pose_canvases = {
        p["id"]: _load_pose_canvas(SPRITES_DIR / f"{p['id']}.png", uniform_scale)
        for p in cfg["poses"]
    }
    raw_poses_rgb = {
        p["id"]: cv2.resize(np.asarray(Image.open(ASSETS_DIR / f"{p['id']}.png").convert("RGB")), (w, h), interpolation=cv2.INTER_CUBIC)
        for p in cfg["poses"]
    }

    # Build static hero-on-rooftop composite for Approach A (exact same character & environment!)
    static_comp = bg_world[:, 180 : 180 + w].copy()
    neutral_rgba = pose_canvases["pose_neutral"]
    nys = np.where(neutral_rgba[..., 3] > 20)[0]
    neutral_foot_offset = float((neutral_rgba.shape[0] - 1) - nys.max()) if nys.size else 0.0
    composite_rgba(static_comp, neutral_rgba, w * 0.50, ground_y + neutral_foot_offset * 1.08, scale=1.08)

    out_mp4 = OUT_DIR / f"approach_{approach}.mp4"
    proc = _open_encoder(out_mp4, w, h, fps, eco)
    assert proc.stdin is not None

    # Physics & secondary motion state (Approach C)
    cam_x = 0.0
    use_extra_scarf = bool(phys.get("enable_extra_verlet_scarf", False))
    scarf = VerletRibbon.create(320.0, ground_y - 540.0, n=int(phys["scarf_segments"]), seg_len=float(phys["scarf_seg_len"]))
    rng = np.random.default_rng(42)
    dust_particles: list[list[float]] = []  # [x, y, vx, vy, life, max_life, r]
    # Pre-build subtle sunset floating embers
    ember_x = rng.uniform(0, 3400, 48)
    ember_y = rng.uniform(0, h, 48)
    ember_s = rng.uniform(35, 110, 48)
    prev_pose_id = "pose_neutral"
    trans_from = "pose_neutral"
    trans_start_t = -99.0
    landed_impact_t = -99.0
    has_landed = False
    # Dedicated full-resolution keyframe snapshots & 8-tile sheet timestamps for Approach C
    sheet_c_times = [0.80, 3.00, 4.10, 5.60, 7.42, 7.90, 8.20, 11.00]
    sheet_c_indices = {int(round(ts * fps)): idx for idx, ts in enumerate(sheet_c_times)}
    sheet_c_tiles: list[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in sheet_c_times]
    full_spot_indices = {
        int(round(0.80 * fps)): "frame_c_idle.jpg",
        int(round(7.42 * fps)): "frame_c_jump.jpg",
        int(round(8.20 * fps)): "frame_c_land.jpg",
    }

    # Measure motion energy (frame-to-frame L1 diff on downscaled frames)
    prev_small = None
    diffs = []
    # Measure histogram consistency across frames vs frame 0
    ref_hist = None
    hist_sims = []

    try:
        for i in range(n_frames):
            t = i / fps
            dt = 1.0 / fps
            if approach == "a_static":
                # Smooth Ken Burns push-in + gentle pan on static illustration
                u = i / max(1, n_frames - 1)
                z = 1.02 + 0.14 * ease_in_out_cubic(u)
                cw, ch = int(w / z), int(h / z)
                ox = int((w - cw) * (0.25 + 0.50 * u))
                oy = int((h - ch) * (0.45 - 0.12 * u))
                frame = cv2.resize(static_comp[oy : oy + ch, ox : ox + cw], (w, h), interpolation=cv2.INTER_LINEAR)
                _label_banner(frame, "APPROACH A · STATIC + CAMERA", "Same Kavi & rooftop · pure 2D zoom/pan baseline")

            elif approach == "b_ai_poses":
                # 5 AI-generated poses with procedural ease-in/out cross-dissolve + whip-pan
                seg = next((s for s in tl if s["start"] <= t < s["end"]), tl[-1])
                pid = seg["pose"]
                if pid != prev_pose_id:
                    trans_start_t = t
                    trans_from = prev_pose_id
                    prev_pose_id = pid
                cur_im = raw_poses_rgb[pid]
                if t - trans_start_t < 0.35 and trans_from != pid:
                    alpha = ease_in_out_cubic((t - trans_start_t) / 0.35)
                    frame = cv2.addWeighted(raw_poses_rgb[trans_from], 1.0 - alpha, cur_im, alpha, 0)
                else:
                    frame = cur_im.copy()
                # Subtle push/pan motion inside each pose
                su = (t - seg["start"]) / max(0.1, seg["end"] - seg["start"])
                z = 1.03 + 0.08 * ease_in_out_cubic(su)
                cw, ch = int(w / z), int(h / z)
                ox = int((w - cw) * (0.42 + 0.16 * su))
                oy = int((h - ch) * 0.44)
                frame = cv2.resize(frame[oy : oy + ch, ox : ox + cw], (w, h), interpolation=cv2.INTER_LINEAR)
                _label_banner(frame, f"APPROACH B · AI POSES ({pid})", "5 FLUX.2 Edit poses · ease-in/out dissolve transitions")

            else:  # c_motionforge
                seg = next((s for s in tl if s["start"] <= t < s["end"]), tl[-1])
                su = (t - seg["start"]) / max(0.01, seg["end"] - seg["start"])
                state = seg["state"]
                pid = seg["pose"]

                # World horizontal position with easing
                if state in ("idle", "settle"):
                    kx = seg["x_start"] + (seg["x_end"] - seg["x_start"]) * ease_in_out_cubic(su)
                elif state == "land":
                    kx = seg["x_start"] + (seg["x_end"] - seg["x_start"]) * ease_out_back(min(1.0, su * 1.15))
                else:
                    kx = seg["x_start"] + (seg["x_end"] - seg["x_start"]) * ease_in_out_cubic(su)

                # Real gravity parabolic trajectory + ground collision!
                ky = float(ground_y)
                height_above_ground = 0.0
                if state == "jump":
                    jt = t - seg["start"]
                    dy_air = phys["jump_velocity_px_s"] * jt + 0.5 * phys["gravity_px_s2"] * (jt ** 2)
                    if dy_air < 0:
                        ky = ground_y + dy_air
                        height_above_ground = -dy_air
                    else:
                        ky = float(ground_y)
                if state == "land" and not has_landed:
                    has_landed = True
                    landed_impact_t = t
                    for _ in range(26):
                        ang = float(rng.uniform(-math.pi, 0))
                        spd = float(rng.uniform(140, 520))
                        dust_particles.append([kx + float(rng.uniform(-50, 50)), float(ground_y - 12), math.cos(ang) * spd, math.sin(ang) * spd * 0.45, 0.0, float(rng.uniform(0.35, 0.78)), float(rng.uniform(10, 26))])
                # Footstep dust puffs during run
                if state == "run" and (i % 7 == 0):
                    dust_particles.append([kx - 45.0, float(ground_y - 8), float(rng.uniform(-220, -70)), float(rng.uniform(-90, -25)), 0.0, 0.42, float(rng.uniform(8, 18))])

                # Damped-spring camera tracking Kavi smoothly with lead offset
                lead = 140.0 if state == "run" else (180.0 if state == "jump" else 0.0)
                target_cam_x = max(0.0, min(bg_world.shape[1] - w - 1.0, kx + lead - w * 0.44))
                cam_x += (target_cam_x - cam_x) * min(1.0, phys["camera_damping"] * dt)

                # Multilayer parallax background + sky drift + distant haze
                bg_off = int(round(cam_x * 0.72))
                frame = bg_world[:, bg_off : bg_off + w].copy()
                # Subtle foreground ground shadow plane tint to anchor Kavi physically
                cv2.rectangle(frame, (0, ground_y - 6), (w, h), (40, 30, 34), -1) if False else None
                # Dark concrete rooftop floor band drifting at 1.0x camera speed
                floor_ov = frame.copy()
                cv2.rectangle(floor_ov, (0, ground_y - 10), (w, h), (26, 22, 28), -1)
                cv2.addWeighted(floor_ov, 0.42, frame, 0.58, 0, frame)
                # Repeating seam joints on rooftop ledge moving at 1.0x speed for visceral velocity cue!
                for gx in range(-(int(cam_x) % 240), w + 240, 240):
                    cv2.line(frame, (gx, ground_y - 8), (gx - 90, h), (24, 18, 22), 4, cv2.LINE_AA)
                cv2.line(frame, (0, ground_y - 8), (w, ground_y - 8), (255, 198, 112), 3, cv2.LINE_AA)

                # Dynamic height-scaled ground contact shadow!
                screen_x = kx - cam_x
                sh_scale = max(0.28, 1.0 - height_above_ground / 580.0)
                sh_alpha = 0.56 * sh_scale
                sh_ov = frame.copy()
                cv2.ellipse(sh_ov, (int(screen_x), ground_y + 4), (int(115 * sh_scale), int(20 * sh_scale)), 0, 0, 360, (12, 10, 14), -1)
                cv2.addWeighted(sh_ov, sh_alpha, frame, 1.0 - sh_alpha, 0, frame)

                # Pose transition (optional Farnebäck optical-flow morph!)
                if pid != prev_pose_id:
                    trans_start_t = t
                    trans_from = prev_pose_id
                    prev_pose_id = pid

                if phys.get("use_optical_flow", True) and (t - trans_start_t) < 0.24 and trans_from != pid:
                    alpha = ease_in_out_cubic((t - trans_start_t) / 0.24)
                    sp = optical_flow_blend(pose_canvases[trans_from], pose_canvases[pid], alpha)
                else:
                    sp = pose_canvases[pid]

                # Lightweight 2D skeletal/mesh deformation (breathing, lean, landing squash & stretch!)
                lean = 0.0
                sx_def, sy_def = 1.0, 1.0
                bob_y = 0.0
                head_nod = 0.0
                if state in ("idle", "settle"):
                    sy_def = 1.0 + 0.018 * math.sin(t * 2.8)
                    sx_def = 1.0 / math.sqrt(sy_def)
                    head_nod = math.sin(t * 2.8) * 5.0
                elif state == "walk":
                    bob_y = -abs(math.sin(t * 7.5)) * 22.0
                    lean = 3.5 + 1.5 * math.sin(t * 7.5)
                    head_nod = math.sin(t * 15.0) * 4.0
                elif state == "run":
                    bob_y = -abs(math.sin(t * 14.0)) * 38.0
                    lean = 10.5 + 2.0 * math.sin(t * 14.0)
                    sx_def, sy_def = 1.04, 0.96
                elif state == "jump":
                    lean = -4.0 if su < 0.4 else 8.0
                    sy_def = 1.09
                    sx_def = 0.93
                elif state == "land":
                    lt = t - landed_impact_t
                    imp = math.exp(-lt * 6.5) * math.cos(lt * 16.0)
                    sy_def = max(0.76, 1.0 - 0.22 * max(0.0, imp))
                    sx_def = 1.0 / math.sqrt(sy_def)
                    lean = 6.0 * max(0.0, math.exp(-lt * 3.0))

                warped, foot_bottom_offset = apply_skeletal_warp(
                    sp, lean_deg=lean, scale_x=sx_def, scale_y=sy_def, head_nod_px=head_nod
                )
                sprite_scale = 1.08

                # Optional extra Verlet ribbon (disabled by default for sprites with baked cel-shaded scarves)
                if use_extra_scarf:
                    wind_x = -880.0 if state == "run" else (-680.0 if state == "jump" else -210.0 + math.sin(t * 3.0) * 85.0)
                    collar_dy = 480.0 if state == "land" else 640.0
                    scarf.step(screen_x - 32.0 + lean * 2.8, ky + bob_y - collar_dy, dt, wind_x=wind_x, gravity_y=420.0)
                    pts = np.stack([scarf.x, scarf.y], axis=1).astype(np.int32)
                    for k in range(len(pts) - 1):
                        thick = max(3, int(14 - k * 1.5))
                        cv2.line(frame, tuple(pts[k]), tuple(pts[k + 1]), (32, 16, 18), thick + 3, cv2.LINE_AA)
                        cv2.line(frame, tuple(pts[k]), tuple(pts[k + 1]), (246, 134, 96), thick, cv2.LINE_AA)

                composite_rgba(frame, warped, screen_x, ky + bob_y + foot_bottom_offset * sprite_scale, scale=sprite_scale)

                # Update & render landing/footstep dust particles
                next_dust = []
                for dp in dust_particles:
                    dp[0] += dp[2] * dt
                    dp[1] += dp[3] * dt
                    dp[2] *= 0.93
                    dp[3] *= 0.93
                    dp[4] += dt
                    if dp[4] < dp[5]:
                        life_f = 1.0 - dp[4] / dp[5]
                        rad = int(dp[6] * (0.8 + 1.2 * (1.0 - life_f)))
                        d_ov = frame.copy()
                        cv2.circle(d_ov, (int(dp[0] - cam_x), int(dp[1])), rad, (226, 200, 178), -1)
                        cv2.addWeighted(d_ov, 0.48 * life_f, frame, 1.0 - 0.48 * life_f, 0, frame)
                        next_dust.append(dp)
                dust_particles = next_dust

                # Foreground sunset embers scrolling at 1.35x speed (true multilayer depth!)
                for k in range(len(ember_x)):
                    ex = int((ember_x[k] - cam_x * 1.35 + t * 50.0) % w)
                    ey = int((ember_y[k] - t * ember_s[k]) % h)
                    cv2.circle(frame, (ex, ey), 3, (255, 208, 106), -1)

                # Speed lines during run & jump
                if state in ("run", "jump"):
                    draw_speedlines_bgr(frame, i // 2, 1.0 if state == "run" else 0.72)

                # 2-frame impact flash + collision-aware camera shake on landing!
                dt_imp = t - landed_impact_t
                if 0.0 <= dt_imp < (2.0 / fps):
                    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                    bw = np.where(gray > 118, 245, 18).astype(np.uint8)
                    if dt_imp < (1.0 / fps):
                        bw = 255 - bw
                    frame = np.stack([bw, bw, bw], axis=-1)
                if 0.0 <= dt_imp < 0.30:
                    amp = int(28 * math.exp(-dt_imp * 12.0))
                    sx_sh = int(math.sin(i * 3.1) * amp)
                    sy_sh = int(math.cos(i * 4.3) * amp)
                    frame = np.roll(np.roll(frame, sy_sh, axis=0), sx_sh, axis=1)

                # Foreground dark parapet railing silhouette moving faster at 1.45x camera speed!
                for rx in range(-(int(cam_x * 1.45) % 460), w + 460, 460):
                    cv2.rectangle(frame, (rx, h - 180), (rx + 18, h), (16, 12, 18), -1)
                cv2.rectangle(frame, (0, h - 150), (w, h - 134), (16, 12, 18), -1)

                _label_banner(
                    frame,
                    f"APPROACH C · MOTIONFORGE ({state.upper()})",
                    "RGBA sprites · gravity arc · squash/stretch · optical flow · parallax",
                )
                if i in sheet_c_indices:
                    tile = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, f"t={t:.2f}s", (12, 554), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 224, 140), 2, cv2.LINE_AA)
                    sheet_c_tiles[sheet_c_indices[i]] = tile
                if i in full_spot_indices:
                    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame, mode="RGB").save(RESULTS_DIR / full_spot_indices[i], quality=90)

            # Collect objective motion energy + color consistency stats
            small = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)
            if prev_small is not None:
                diffs.append(float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32)))))
            prev_small = small
            if i % 15 == 0:
                hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                if ref_hist is None:
                    ref_hist = hist
                else:
                    hist_sims.append(float(cv2.compareHist(ref_hist, hist, cv2.HISTCMP_CORREL)))

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed for {approach}: {err[-800:]}")

    # Build 4x2 contact sheet across the 12s clip (explicit keyframe story beats for Approach C)
    sheet_p = RESULTS_DIR / f"sheet_{approach[0]}.jpg"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if approach == "c_motionforge":
        row1 = np.hstack(sheet_c_tiles[:4])
        row2 = np.hstack(sheet_c_tiles[4:8])
        Image.fromarray(np.vstack([row1, row2]), mode="RGB").save(sheet_p, quality=92)
    else:
        subprocess.run([
            resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(out_mp4),
            "-vf", f"fps={8.0/dur:.4f},scale=320:-1,tile=4x2",
            "-frames:v", "1", str(sheet_p),
        ], check=False, timeout=60)

    qa = run_qa(out_mp4, expected_width=w, expected_height=h, expected_fps=fps, min_duration=9.0, max_duration=16.0)
    print(json.dumps({
        "approach": approach,
        "video": str(out_mp4),
        "sheet": str(sheet_p),
        "mean_frame_diff": round(float(np.mean(diffs)), 3) if diffs else 0.0,
        "max_frame_diff": round(float(np.max(diffs)), 3) if diffs else 0.0,
        "zero_motion_frames": int(sum(1 for d in diffs if d < 0.05)),
        "mean_hsv_consistency": round(float(np.mean(hist_sims)), 4) if hist_sims else 1.0,
        "qa": qa,
    }))
    return {}


def orchestrate_benchmarks(*, archive: bool = False) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    approaches = ["a_static", "b_ai_poses", "c_motionforge"]
    bench: dict[str, dict] = {}
    for ap in approaches:
        cmd = [str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-m", "experiments.motionforge.run_experiment", "--worker", ap]
        eco = load_active_eco_profile("eco_4gb")
        print(f"[bench] Running {ap} in isolated subprocess (eco_4gb)...", flush=True)
        stats = run_timed_subprocess(wrap_command(cmd, eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"Approach {ap} failed (rc={stats['returncode']}): {stats['stderr'][-800:]}")
        last_line = [ln for ln in stats["stdout"].splitlines() if ln.strip().startswith("{")][-1]
        worker_rep = json.loads(last_line)
        bench[ap] = {
            **worker_rep,
            "render_time_s": stats["elapsed_s"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_before_mb": stats["swap_before_mb"],
            "swap_after_mb": stats["swap_after_mb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_before": stats["thermal_before"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_before": stats["mem_pressure_before"],
            "mem_pressure_after": stats["mem_pressure_after"],
            "battery_after_pct": stats["battery_after_pct"],
        }
        print(f"[bench] {ap}: {stats['elapsed_s']}s | rss={stats['peak_rss_gb']}GB | motion={worker_rep['mean_frame_diff']} | hsv={worker_rep['mean_hsv_consistency']}", flush=True)

    gen_metrics = json.loads((RESULTS_DIR / "gen_metrics.json").read_text()) if (RESULTS_DIR / "gen_metrics.json").is_file() else {}
    full = {"experiment": "EXP-001 MotionForge", "eco_profile": "eco_4gb", "generation": gen_metrics, "approaches": bench}
    write_json(RESULTS_DIR / "benchmarks.json", full)

    if archive:
        archived = {}
        parent_id = None
        mapping = [
            ("a_static", "MotionForge A Static Camera", "Comparison", "Depth Parallax",
             "Baseline static illustration (Kavi on rooftop) with smooth 2D zoom/pan.",
             "flux2-klein-4b + single static composite + cubic zoompan."),
            ("b_ai_poses", "MotionForge B AI Poses", "Comparison", "FLUX2",
             "Compare 5 FLUX.2 Edit full-body poses joined via ease-in/out dissolve transitions.",
             "5 flux2-edit poses (neutral, walk, run, jump, land) with 0.35s cross-dissolve + push/pan."),
            ("c_motionforge", "MotionForge C Procedural Rig", "Prototype", "Procedural Animation",
             "Hybrid segmented RGBA sprites + gravity jump physics + ground collision + Verlet scarf + Farnebäck optical-flow morph + multilayer parallax + camera tracking.",
             "flux2-edit sprites matted via floodfill + Depth-Anything-V2-Small + custom animator.py (gravity, squash/stretch, Verlet scarf, optical flow, dust, speed lines, 2-frame impact flash)."),
        ]
        for key, name, res_lbl, tag2, obj, meth in mapping:
            b = bench[key]
            rep = archive_experiment(
                Path(b["video"]),
                experiment_name=name,
                result=res_lbl,
                tag_secondary=tag2,
                objective=obj,
                method=meth,
                result_summary=f"Render={b['render_time_s']}s, RSS={b['peak_rss_gb']}GB, motion_diff={b['mean_frame_diff']}, HSV_corr={b['mean_hsv_consistency']}, tech_QA={b['qa']['passed']}.",
                known_limitations="Video has no audio stream (visual/motion benchmark); inspect sprites_qa_sheet.jpg & sheet_c.jpg for minor edge artifacts.",
                model_and_version="mflux-community/flux2-klein-4b-mflux-q4 + Depth-Anything-V2-Small-hf + OpenCV Farneback",
                rendering_method=f"MotionForge {key}",
                git_commit="1f00859",
                render_duration_s=b["render_time_s"],
                peak_memory_gb=b["peak_rss_gb"],
                resource_governor_profile="eco_4gb",
                qa_results=b["qa"],
                visual_assessment="See experiments/motionforge/RESULTS.md for visual inspection findings.",
                known_failures=[],
                license_status="COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Depth-Anything-V2-Small)",
                parent_experiment_id=parent_id,
            )
            archived[key] = rep
            if key == "a_static" and rep.get("experiment_id"):
                parent_id = rep["experiment_id"]
        full["sandbox_archived"] = archived
        write_json(RESULTS_DIR / "benchmarks.json", full)

    print(json.dumps({"ok": True, "benchmarks": str(RESULTS_DIR / "benchmarks.json")}, indent=2))
    return full


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="", help="Internal single-approach worker mode.")
    p.add_argument("--archive", action="store_true", help="Archive all 3 videos into Render Sandbox.")
    args = p.parse_args()
    if args.worker:
        _render_single_approach(args.worker)
    else:
        orchestrate_benchmarks(archive=args.archive)


if __name__ == "__main__":
    main()

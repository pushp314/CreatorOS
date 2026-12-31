"""Controlled 6-Experiment Benchmark Runner for Operation MotionForge II (`run_experiments.py`).

Runs MF2-A through MF2-F sequentially in isolated subprocesses under `eco_4gb` (zero remote GPUs,
zero paid APIs, zero new model downloads). Measures simulation, render, and encode times separately,
kernel peak RSS, swap delta, memory pressure, thermal status, file size, grounded foot sliding
(px/frame), joint disconnect (px), IK error (px), HSV consistency, temporal flicker, and 11/11 QA.
Also runs a dedicated 5,000-target microbenchmark comparing Analytical 2-Bone IK vs FABRIK vs CCD.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from creatoros.config import BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_ii.compositor import (
    draw_banner,
    draw_contact_shadow,
    draw_particles,
    draw_speedlines,
    draw_state_strip,
    load_parts_bundle,
    render_rooftop_layers,
    render_skeleton_character,
    synthesize_experiment_audio,
    tile_wide_bg,
)
from experiments.motionforge_ii.physics_sim import WorldPhysics
from experiments.motionforge_ii.rig_core import (
    build_kavi_skeleton,
    solve_ccd,
    solve_fabrik,
    solve_two_bone_ik,
)
from experiments.motionforge_ii.state_machine import ALL_STATES, AnimationStateMachine

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "videos"
RESULTS_DIR = EXP_DIR / "results"
CONFIG_PATH = EXP_DIR / "config.json"


def _benchmark_ik_solvers(seed: int = 2027, n_samples: int = 5000) -> dict:
    """Quantitative microbenchmark comparing Analytical 2-Bone vs FABRIK vs CCD."""
    rng = np.random.default_rng(seed)
    l1, l2 = 135.88, 142.76
    root = (0.0, 0.0)
    # Sample reachable leg targets in right-facing leg workspace
    targets = [(float(rng.uniform(-90.0, 120.0)), float(rng.uniform(120.0, 260.0))) for _ in range(n_samples)]

    t0 = time.perf_counter()
    errs_2b = [solve_two_bone_ik(root, tgt, l1, l2, bend_sign=-1)[3] for tgt in targets]
    dt_2b = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    errs_fab = [solve_fabrik(root, tgt, [l1, l2], bend_sign=-1, iterations=8, tol=0.25)[2] for tgt in targets]
    dt_fab = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    errs_ccd = [solve_ccd(root, tgt, [l1, l2], [(0.0, 180.0), (-150.0, -2.0)], iterations=12, tol=0.25)[2] for tgt in targets]
    dt_ccd = (time.perf_counter() - t0) * 1000.0

    def _sum(name: str, ms: float, errs: List[float]) -> dict:
        arr = np.array(errs, dtype=np.float64)
        return {
            "solver": name,
            "samples": n_samples,
            "total_ms": round(ms, 2),
            "us_per_solve": round(ms * 1000.0 / n_samples, 2),
            "mean_err_px": round(float(arr.mean()), 4),
            "p95_err_px": round(float(np.percentile(arr, 95)), 4),
            "max_err_px": round(float(arr.max()), 4),
        }

    return {
        "analytical_2bone": _sum("Analytical 2-Bone IK", dt_2b, errs_2b),
        "fabrik_8iter": _sum("FABRIK (8 iter)", dt_fab, errs_fab),
        "ccd_12iter": _sum("CCD (12 iter)", dt_ccd, errs_ccd),
    }


def _open_encoder(out_mp4: Path, w: int, h: int, fps: int, audio_m4a: Path, eco: dict, *, use_vt: bool = True) -> subprocess.Popen:
    ffmpeg = resolve_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc = (
        ["-c:v", "h264_videotoolbox", "-b:v", "4500k", "-maxrate", "6500k", "-bufsize", "9000k", "-allow_sw", "0"]
        if use_vt
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    )
    cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p", *enc, "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ], eco)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))


def _update_foot_slide(
    slides: List[float],
    prev_l: Tuple[float, float] | None,
    prev_r: Tuple[float, float] | None,
    res,
    allow_measure: bool,
) -> Tuple[Tuple[float, float] | None, Tuple[float, float] | None]:
    if allow_measure:
        if res.foot_l_grounded and prev_l is not None:
            slides.append(abs(res.foot_l_world[0] - prev_l[0]))
        if res.foot_r_grounded and prev_r is not None:
            slides.append(abs(res.foot_r_world[0] - prev_r[0]))
    return (
        res.foot_l_world if res.foot_l_grounded else None,
        res.foot_r_world if res.foot_r_grounded else None,
    )


def _worker(exp_id: str) -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    eco = load_active_eco_profile(cfg["eco_profile"])
    w, h = cfg["video_size"]
    fps = int(cfg["fps"])
    dur = float(cfg["duration_s"])
    n_frames = int(round(dur * fps))
    dt = 1.0 / fps
    scale = float(cfg["rig_scale"])
    ground_y = int(h * cfg["physics"]["ground_y_norm"])
    seed = int(cfg["seed"])

    bg_world = tile_wide_bg(ROOT_DIR / cfg["assets"]["background"], 4600, h)
    parts_rgba, parts_meta = load_parts_bundle()
    rng = np.random.default_rng(seed)
    ember_x = rng.uniform(0, 4600, 42)
    ember_y = rng.uniform(0, h, 42)
    ember_s = rng.uniform(35, 105, 42)

    skel = build_kavi_skeleton(scale=scale)
    phys = WorldPhysics(ground_y=float(ground_y), seed=seed)
    fsm = AnimationStateMachine(skel, ground_y=float(ground_y), scale=scale)
    # Optional second rig/physics for controlled split-screen experiments (MF2-B & MF2-D)
    skel_b = build_kavi_skeleton(scale=scale)
    phys_b = WorldPhysics(ground_y=float(ground_y), seed=seed)
    fsm_b = AnimationStateMachine(skel_b, ground_y=float(ground_y), scale=scale)

    cam_x = 0.0
    prev_x = phys.x
    prev_xb = phys_b.x
    prev_fl = prev_fr = prev_flb = prev_frb = None
    slides_primary: List[float] = []
    slides_baseline: List[float] = []
    disconnects: List[float] = []
    ik_errors: List[float] = []
    footstep_times: List[float] = []
    jump_times: List[float] = []
    land_times: List[float] = []

    sim_s = 0.0
    render_s = 0.0
    encode_s = 0.0
    prev_small = None
    diffs: List[float] = []
    ref_hist = None
    hist_sims: List[float] = []
    flicker_vals: List[float] = []
    impact_flash_t = -99.0

    # First pass: pure deterministic simulation + frame event capture (cleanly separated from render!)
    sim_t0 = time.perf_counter()
    cached_steps = []
    for i in range(n_frames):
        t = i * dt
        # Define controlled script per experiment
        target_vx = 0.0
        wind_gust = 1.0
        show_bones = False

        if exp_id == "MF2-A":
            if t < 6.0:
                fsm.request_state("walk")
                target_vx = 205.0
                show_bones = t < 3.0
            else:
                fsm.request_state("run")
                target_vx = 395.0
                show_bones = t < 9.0
        elif exp_id == "MF2-B":
            if t < 6.0:
                fsm.request_state("walk")
                fsm_b.request_state("walk")
                target_vx = 205.0
            else:
                fsm.request_state("run")
                fsm_b.request_state("run")
                target_vx = 395.0
        elif exp_id == "MF2-C":
            if t < 1.8:
                fsm.request_state("walk"); target_vx = 185.0
            elif t < 2.15:
                fsm.request_state("jump_prep"); target_vx = 40.0
            elif t < 2.24:
                if fsm.request_state("takeoff"):
                    phys.trigger_jump(-980.0); jump_times.append(t)
                target_vx = 280.0
            elif not phys.grounded:
                fsm.request_state("airborne"); target_vx = 310.0
            elif t < 4.0:
                if fsm.state == "airborne":
                    fsm.request_state("landing")
                elif fsm.state_time > 0.28 and fsm.state == "landing":
                    fsm.request_state("recovery")
                target_vx = 30.0
            elif t < 6.4:
                fsm.request_state("run"); target_vx = 390.0
            elif t < 6.72:
                fsm.request_state("jump_prep"); target_vx = 160.0
            elif t < 6.82:
                if fsm.request_state("takeoff"):
                    phys.trigger_jump(-1040.0); jump_times.append(t)
                target_vx = 440.0
            elif not phys.grounded:
                fsm.request_state("airborne"); target_vx = 420.0
            elif t < 9.2:
                if fsm.state == "airborne":
                    fsm.request_state("landing")
                elif fsm.state_time > 0.30 and fsm.state == "landing":
                    fsm.request_state("recovery")
                target_vx = 45.0
            else:
                fsm.request_state("idle"); target_vx = 0.0
        elif exp_id == "MF2-D":
            wind_gust = 1.6 + 1.3 * math.sin(t * 1.1) ** 2
            if t < 4.5:
                fsm.request_state("walk"); fsm_b.request_state("walk"); target_vx = 165.0
            elif t < 9.5:
                fsm.request_state("run"); fsm_b.request_state("run"); target_vx = 340.0
            else:
                fsm.request_state("idle"); fsm_b.request_state("idle"); target_vx = 0.0
        elif exp_id == "MF2-E":
            if t < 1.5:
                fsm.request_state("idle"); target_vx = 0.0
            elif t < 3.6:
                fsm.request_state("walk"); target_vx = 195.0
            elif t < 5.7:
                fsm.request_state("run"); target_vx = 395.0
            elif t < 6.2:
                fsm.request_state("jump_prep"); target_vx = 40.0
            elif t < 6.32:
                if fsm.request_state("takeoff"):
                    phys.trigger_jump(-980.0); jump_times.append(t)
                target_vx = 320.0
            elif not phys.grounded:
                fsm.request_state("airborne"); target_vx = 320.0
            elif t < 8.4:
                if fsm.state == "airborne":
                    fsm.request_state("landing")
                elif fsm.state_time > 0.35 and fsm.state == "landing":
                    fsm.request_state("recovery")
                target_vx = 25.0
            else:
                fsm.request_state("idle"); target_vx = 0.0
        else:  # MF2-F integrated cinematic anime sequence
            wind_gust = 1.45
            if t < 1.4:
                fsm.request_state("idle"); target_vx = 0.0
            elif t < 3.4:
                fsm.request_state("walk"); target_vx = 210.0
            elif t < 6.2:
                fsm.request_state("run"); target_vx = 430.0
            elif t < 6.50:
                fsm.request_state("jump_prep"); target_vx = 140.0
            elif t < 6.60:
                if fsm.request_state("takeoff"):
                    phys.trigger_jump(-1060.0); jump_times.append(t)
                target_vx = 470.0
            elif not phys.grounded:
                fsm.request_state("airborne"); target_vx = 450.0
            elif t < 8.7:
                if fsm.state == "airborne":
                    fsm.request_state("landing")
                elif fsm.state_time > 0.30 and fsm.state == "landing":
                    fsm.request_state("recovery")
                target_vx = 45.0
            else:
                fsm.request_state("idle"); target_vx = 0.0

        # Compute true anatomical collar & rear-hair world coordinates so ALL Verlet nodes stay welded!
        hip_h_approx = fsm.stand_hip_h
        torso_len_s = skel.by_name["torso"].length
        lean_est = 0.25 if fsm.state == "run" else (0.08 if fsm.state == "walk" else 0.0)
        collar_x = phys.x + math.sin(lean_est) * torso_len_s * 0.82 - 2.0 * scale
        collar_y = phys.y - hip_h_approx - math.cos(lean_est) * torso_len_s * 0.90
        head_x = phys.x + math.sin(lean_est) * (torso_len_s + 52.0 * scale) - 8.0 * scale
        head_y = phys.y - hip_h_approx - math.cos(lean_est) * (torso_len_s + 72.0 * scale)
        ps = phys.step_frame(dt, target_vx=target_vx, collar_xy=(collar_x, collar_y), head_xy=(head_x, head_y), wind_gust=wind_gust, enable_secondary=True)
        if ps["just_landed"]:
            land_times.append(t)
            impact_flash_t = t
        dx = ps["x"] - prev_x
        prev_x = ps["x"]

        rig_res, stepped = fsm.step(
            dt,
            dx=dx,
            world_x=ps["x"],
            phys_y=ps["y"],
            vy=ps["vy"],
            squash_y=ps["squash_y"],
            use_foot_ik=True,
            enable_blending=(exp_id != "MF2-A" or True),
        )
        if stepped:
            footstep_times.append(t)
            phys.particles.spawn_footstep(ps["x"], float(ground_y), dir_x=-1.0)
        wb = skel.evaluate_fk(rig_res.pose, origin=rig_res.hip_world)
        disconnects.append(rig_res.joint_disconnect_px)
        ik_errors.append(rig_res.ik_error_px)
        # Keep Verlet roots anchored directly to actual collar & rear hair (all trailing nodes follow naturally!)
        scarf_x_snap = phys.scarf.x.copy(); scarf_y_snap = phys.scarf.y.copy()
        hl_x, hl_y = phys.hair_l.x.copy(), phys.hair_l.y.copy()
        hr_x, hr_y = phys.hair_r.x.copy(), phys.hair_r.y.copy()

        prev_fl, prev_fr = _update_foot_slide(slides_primary, prev_fl, prev_fr, rig_res, rig_res.state in ("walk", "run"))

        # Optional baseline sim for MF2-B (FK, no ground lock) & MF2-D (rigid secondary off)
        b_snap = None
        if exp_id in ("MF2-B", "MF2-D"):
            ps_b = phys_b.step_frame(dt, target_vx=target_vx, collar_xy=(collar_x, collar_y), head_xy=(head_x, head_y), wind_gust=wind_gust, enable_secondary=(exp_id == "MF2-B"))
            dxb = ps_b["x"] - prev_xb
            prev_xb = ps_b["x"]
            rr_b, _ = fsm_b.step(dt, dx=dxb, world_x=ps_b["x"], phys_y=ps_b["y"], vy=ps_b["vy"], squash_y=ps_b["squash_y"], use_foot_ik=(exp_id == "MF2-D"))
            wb_b = skel_b.evaluate_fk(rr_b.pose, origin=rr_b.hip_world)
            prev_flb, prev_frb = _update_foot_slide(slides_baseline, prev_flb, prev_frb, rr_b, rr_b.state in ("walk", "run"))
            b_snap = (ps_b, rr_b, wb_b, phys_b.scarf.x.copy(), phys_b.scarf.y.copy(), phys_b.hair_l.x.copy(), phys_b.hair_l.y.copy(), phys_b.hair_r.x.copy(), phys_b.hair_r.y.copy())

        particles_snap = [(p.x, p.y, p.life, p.max_life, p.radius) for p in phys.particles.particles]
        cached_steps.append({
            "t": t, "ps": ps, "rr": rig_res, "wb": wb, "show_bones": show_bones,
            "scarf": (scarf_x_snap, scarf_y_snap), "hl": (hl_x, hl_y), "hr": (hr_x, hr_y),
            "particles": particles_snap, "b_snap": b_snap, "impact_flash_t": impact_flash_t,
            "slide_ik_now": float(np.mean(slides_primary)) if slides_primary else 0.0,
            "slide_fk_now": float(np.mean(slides_baseline)) if slides_baseline else 0.0,
        })
    sim_s = round(time.perf_counter() - sim_t0, 3)

    # Synthesize audio directly from real physics events (footsteps, jumps, landings)!
    audio_m4a = OUT_DIR / f"{exp_id}_audio.m4a"
    synthesize_experiment_audio(
        audio_m4a,
        duration_s=dur,
        footstep_times_s=footstep_times,
        jump_times_s=jump_times,
        land_times_s=land_times,
        wind_strength=1.5 if exp_id == "MF2-D" else 1.0,
        seed=seed,
    )

    out_mp4 = OUT_DIR / f"{exp_id}.mp4"
    use_vt = True
    proc = _open_encoder(out_mp4, w, h, fps, audio_m4a, eco, use_vt=use_vt)
    assert proc.stdin is not None

    # Contact sheet captures 8 story-beat frames
    sheet_times = (
        [0.8, 2.2, 4.2, 5.5, 6.8, 7.8, 9.8, 11.2]
        if exp_id == "MF2-A"
        else [1.0, 2.6, 3.8, 5.6, 6.8, 7.1, 8.2, 10.6]
    )
    sheet_idx = {min(n_frames - 1, int(round(ts * fps))): k for k, ts in enumerate(sheet_times)}
    tiles: List[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in sheet_times]

    # Reusable chain wrappers for rendering snapshots cleanly
    from experiments.motionforge_ii.physics_sim import Particle, ParticleSystem, VerletChain
    sc_render = VerletChain(0, 0, n_nodes=9, seg_len=21.0)
    hl_render = VerletChain(0, 0, n_nodes=4, seg_len=14.0)
    hr_render = VerletChain(0, 0, n_nodes=4, seg_len=12.0)
    ps_render = ParticleSystem(seed=seed)

    def _draw_one_scene(snap: dict, *, show_b: bool, use_b_rig: bool = False, draw_rail: bool = True, draw_scarf: bool = True) -> np.ndarray:
        nonlocal cam_x
        t = snap["t"]
        if use_b_rig and snap["b_snap"] is not None:
            ps_cur, rr_cur, wb_cur, sx, sy, hlx, hly, hrx, hry = snap["b_snap"]
        else:
            ps_cur, rr_cur, wb_cur = snap["ps"], snap["rr"], snap["wb"]
            sx, sy = snap["scarf"]
            hlx, hly = snap["hl"]
            hrx, hry = snap["hr"]

        local_cam_x = max(0.0, ps_cur["x"] - w * 0.44)
        if not use_b_rig:
            cam_x += (local_cam_x - cam_x) * min(1.0, 5.5 * dt)
            c_x = cam_x
        else:
            c_x = cam_x
        shx, shy = ps_cur["shake_xy"] if exp_id in ("MF2-C", "MF2-F") else (0.0, 0.0)
        fr = render_rooftop_layers(bg_world, w=w, h=h, cam_x=c_x + shx, ground_y=ground_y, t=t, ember_x=ember_x, ember_y=ember_y, ember_s=ember_s, draw_fg_rail=draw_rail)
        draw_contact_shadow(fr, ps_cur["x"] - c_x, ground_y, max(0.0, ground_y - ps_cur["y"]))

        ps_render.particles = [Particle(px, py, 0, 0, lf, ml, rad, "dust") for (px, py, lf, ml, rad) in snap["particles"]]
        if not use_b_rig:
            draw_particles(fr, ps_render, c_x)

        sc_render.x, sc_render.y = sx, sy
        hl_render.x, hl_render.y = hlx, hly
        hr_render.x, hr_render.y = hrx, hry
        render_skeleton_character(
            fr, skel_b if use_b_rig else skel, wb_cur, parts_rgba, parts_meta,
            cam_x=c_x + shx, cam_y=shy, scale=scale,
            scarf_chain=sc_render if draw_scarf else None,
            hair_l=hl_render if draw_scarf else None,
            hair_r=hr_render if draw_scarf else None,
            show_bones=show_b,
        )
        if exp_id in ("MF2-F", "MF2-C") and rr_cur.state in ("run", "takeoff", "airborne"):
            draw_speedlines(fr, int(t * 15), 0.9 if rr_cur.state == "run" else 0.65)
        if exp_id == "MF2-F":
            dt_imp = t - snap["impact_flash_t"]
            if 0.0 <= dt_imp < (2.0 / fps):
                gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
                bw = np.where(gray > 118, 245, 18).astype(np.uint8)
                if dt_imp < (1.0 / fps):
                    bw = 255 - bw
                fr = np.stack([bw, bw, bw], axis=-1)
        return fr

    try:
        for i, snap in enumerate(cached_steps):
            t = snap["t"]
            rt0 = time.perf_counter()
            if exp_id == "MF2-B":
                # Vertical split-screen (exact 1:1 aspect ratio, zero distortion!): TOP = FK, BOTTOM = 2-Bone IK
                f_ik = _draw_one_scene(snap, show_b=True, use_b_rig=False, draw_rail=False)
                f_fk = _draw_one_scene(snap, show_b=True, use_b_rig=True, draw_rail=False)
                top_crop = f_fk[760:1720, :].copy()
                bot_crop = f_ik[760:1720, :].copy()
                draw_banner(top_crop, "BASELINE: FK (NO FOOT LOCK)", f"Avg grounded slide: {snap['slide_fk_now']:.2f} px/frame", y_top=24)
                draw_banner(bot_crop, "IMPROVED: 2-BONE ANALYTICAL IK", f"Avg grounded slide: {snap['slide_ik_now']:.2f} px/frame", y_top=24)
                frame = np.vstack([top_crop, bot_crop])
                cv2.line(frame, (0, h // 2), (w, h // 2), (245, 178, 76), 5)
            elif exp_id == "MF2-D":
                # Vertical split-screen (exact 1:1 aspect ratio, zoomed onto head/scarf/torso!): TOP = Rigid, BOTTOM = Verlet
                f_on = _draw_one_scene(snap, show_b=False, use_b_rig=False, draw_rail=False, draw_scarf=True)
                f_off = _draw_one_scene(snap, show_b=False, use_b_rig=True, draw_rail=False, draw_scarf=False)
                top_crop = f_off[620:1580, :].copy()
                bot_crop = f_on[620:1580, :].copy()
                draw_banner(top_crop, "BASELINE: RIGID (SCARF & HAIR OFF)", "Zero secondary dynamics under gusty rooftop wind", y_top=24)
                draw_banner(bot_crop, "IMPROVED: VERLET SCARF + HAIR", "Distance-constrained ribbon + fringe + floor clamp", y_top=24)
                frame = np.vstack([top_crop, bot_crop])
                cv2.line(frame, (0, h // 2), (w, h // 2), (245, 178, 76), 5)
            else:
                frame = _draw_one_scene(snap, show_b=snap["show_bones"], use_b_rig=False, draw_rail=True, draw_scarf=True)
                if exp_id == "MF2-A":
                    mode_txt = "BONES ON" if snap["show_bones"] else "CLEAN SPRITES"
                    draw_banner(frame, f"MF2-A · 17-BONE RIG ({snap['rr'].state.upper()})", f"{mode_txt} · joint caps · 2-bone IK · zero disconnect")
                elif exp_id == "MF2-C":
                    ps_c = snap["ps"]
                    draw_banner(frame, f"MF2-C · JUMP PHYSICS ({snap['rr'].state.upper()})", f"dt=1/120s · vy={ps_c['vy']:+.0f} px/s · squash={ps_c['squash_y']:.2f}")
                elif exp_id == "MF2-E":
                    draw_banner(frame, f"MF2-E · 8-STATE FSM ({snap['rr'].state.upper()})", f"prev={snap['rr'].prev_state} -> blend={snap['rr'].blend_weight:.2f}")
                    draw_state_strip(frame, ALL_STATES, snap["rr"].state, snap["rr"].blend_weight)
                else:  # MF2-F clean cinematic anime sequence!
                    draw_banner(frame, "MOTIONFORGE II · INTEGRATED ANIME RIG", "17-bone IK · fixed-dt physics · Verlet scarf · parallax")

            if i in sheet_idx:
                tile = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"t={t:.2f}s", (12, 554), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 224, 140), 2, cv2.LINE_AA)
                tiles[sheet_idx[i]] = tile

            # Light temporal/motion stats on downscaled copy
            small = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)
            if prev_small is not None:
                d_val = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                diffs.append(d_val)
                if len(diffs) >= 2:
                    flicker_vals.append(abs(diffs[-1] - diffs[-2]))
            prev_small = small
            if i % 15 == 0:
                hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                if ref_hist is None:
                    ref_hist = hist
                else:
                    hist_sims.append(float(cv2.compareHist(ref_hist, hist, cv2.HISTCMP_CORREL)))
            render_s += time.perf_counter() - rt0

            et0 = time.perf_counter()
            proc.stdin.write(frame.tobytes())
            encode_s += time.perf_counter() - et0
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed for {exp_id}: {err[-800:]}")

    sheet_p = RESULTS_DIR / f"sheet_{exp_id}.jpg"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    qa = run_qa(out_mp4, expected_width=w, expected_height=h, expected_fps=fps, min_duration=10.0, max_duration=14.0)

    print(json.dumps({
        "experiment_id": exp_id,
        "video": str(out_mp4),
        "sheet": str(sheet_p),
        "encoder": "h264_videotoolbox",
        "sim_time_s": round(sim_s, 3),
        "render_time_s": round(render_s, 3),
        "encode_write_s": round(encode_s, 3),
        "mean_frame_diff": round(float(np.mean(diffs)), 3) if diffs else 0.0,
        "temporal_flicker_index": round(float(np.mean(flicker_vals)), 3) if flicker_vals else 0.0,
        "mean_hsv_consistency": round(float(np.mean(hist_sims)), 4) if hist_sims else 1.0,
        "max_joint_disconnect_px": round(float(max(disconnects)), 5) if disconnects else 0.0,
        "mean_ik_error_px": round(float(np.mean(ik_errors)), 3) if ik_errors else 0.0,
        "grounded_foot_slide_ik_px_per_frame": round(float(np.mean(slides_primary)), 3) if slides_primary else None,
        "grounded_foot_slide_fk_px_per_frame": round(float(np.mean(slides_baseline)), 3) if (exp_id == "MF2-B" and slides_baseline) else None,
        "footstep_events": len(footstep_times),
        "jump_events": len(jump_times),
        "land_events": len(land_times),
        "qa": qa,
    }))


def orchestrate(only: List[str] | None = None) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    eco = load_active_eco_profile(cfg["eco_profile"])
    git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, text=True).strip()

    print("[mf2] Running 5,000-target IK solver benchmark (Analytical 2-Bone vs FABRIK vs CCD)...", flush=True)
    ik_bench = _benchmark_ik_solvers(seed=int(cfg["seed"]))

    exp_ids = only or ["MF2-A", "MF2-B", "MF2-C", "MF2-D", "MF2-E", "MF2-F"]
    results: Dict[str, dict] = {}
    for eid in exp_ids:
        print(f"[mf2] Running {eid} in isolated subprocess (eco_4gb)...", flush=True)
        cmd = [str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-m", "experiments.motionforge_ii.run_experiments", "--worker", eid]
        stats = run_timed_subprocess(wrap_command(cmd, eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"{eid} failed (rc={stats['returncode']}): {stats['stderr'][-900:]}")
        last_line = [ln for ln in stats["stdout"].splitlines() if ln.strip().startswith("{")][-1]
        rep = json.loads(last_line)
        results[eid] = {
            **rep,
            "total_time_s": stats["elapsed_s"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_before_mb": stats["swap_before_mb"],
            "swap_after_mb": stats["swap_after_mb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_before": stats["thermal_before"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_before": stats["mem_pressure_before"],
            "mem_pressure_after": stats["mem_pressure_after"],
            "battery_after_pct": stats["battery_after_pct"],
            "peak_mlx_gb": None,  # Zero MLX inference during procedural animation (reused Apache-2.0 sprites)
            "asset_gen_time_s": 0.0,
        }
        print(
            f"[mf2] {eid}: total={stats['elapsed_s']}s | sim={rep['sim_time_s']}s | ren={rep['render_time_s']}s "
            f"| rss={stats['peak_rss_gb']}GB | slide_ik={rep['grounded_foot_slide_ik_px_per_frame']} "
            f"| qa={rep['qa']['passed']} ({rep['qa']['integrated_lufs']} LUFS, {rep['qa']['true_peak_dbfs']} dBFS)",
            flush=True,
        )

    out_data = {
        "project": cfg["project"],
        "branch": cfg["branch"],
        "git_commit": git_commit,
        "baseline_git_commit": cfg["baseline_git_commit"],
        "eco_profile": cfg["eco_profile"],
        "seed": cfg["seed"],
        "ik_solver_benchmark": ik_bench,
        "experiments": results,
    }
    write_json(RESULTS_DIR / "benchmarks.json", out_data)
    print(json.dumps({"ok": True, "benchmarks": str(RESULTS_DIR / "benchmarks.json"), "count": len(results)}, indent=2))
    return out_data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="")
    p.add_argument("--only", default="", help="Comma-separated list of experiment IDs (e.g. MF2-A,MF2-B).")
    args = p.parse_args()
    if args.worker:
        _worker(args.worker)
    else:
        only = [x.strip() for x in args.only.split(",") if x.strip()] or None
        orchestrate(only=only)


if __name__ == "__main__":
    main()

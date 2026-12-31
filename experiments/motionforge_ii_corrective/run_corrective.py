"""MotionForge II Corrective Suite Runner (`MF2-A` through `MF2-G`, 15.0s each, eco_4gb).

Videos:
  MF2-A: Exact `MotionForge.html` trigonometric FK reference reproduction (dark grid, zero AI art)
  MF2-B: Improved 17-bone walking, running & sprinting (dark grid, zero camera/particles)
  MF2-C: FK vs Analytical 2-Bone IK foot-locking split-screen comparison (dark grid)
  MF2-D: 9-state jumping, gravity & landing (dark grid, true parabola + squash + ground clamp)
  MF2-E: Illustrated Kavi (14 RGBA parts) driven by the validated skeleton (dark grid)
  MF2-F: Side-by-side pure skeleton & illustrated Kavi driven by IDENTICAL joint transforms
  MF2-G: Final cinematic rooftop sequence with validated gait, Verlet scarf, parallax & synced audio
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
from PIL import Image, ImageDraw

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
    get_font,
    load_parts_bundle,
    render_rooftop_layers,
    render_skeleton_character,
    synthesize_experiment_audio,
    tile_wide_bg,
)
from experiments.motionforge_ii.physics_sim import Particle, ParticleSystem, VerletChain, WorldPhysics
from experiments.motionforge_ii_corrective.corrective_engine import (
    ALL_STATES_9,
    CorrectiveLocomotionRig,
    RIG_CFG,
    _draw_dark_grid,
    draw_clean_skeleton,
    render_reference_frame,
)

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "videos"
RESULTS_DIR = EXP_DIR / "results"
W, H, FPS, DUR = 1080, 1920, 30, 15.0
GROUND_Y = int(RIG_CFG["ground_y_px"])
SCALE = float(RIG_CFG["scale"])


def _open_enc(out_mp4: Path, audio_m4a: Path, eco: dict) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = wrap_command([
        resolve_ffmpeg(), *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "h264_videotoolbox", "-b:v", "4500k", "-maxrate", "6500k", "-bufsize", "9000k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], eco)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))


def _pearson(xs: List[float], ys: List[float]) -> float | None:
    if len(xs) < 6:
        return None
    a = np.array(xs, dtype=np.float64)
    b = np.array(ys, dtype=np.float64)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _worker(exp_id: str) -> None:
    eco = load_active_eco_profile("eco_4gb")
    dt = 1.0 / FPS
    n_frames = int(round(DUR * FPS))
    parts_rgba, parts_meta = load_parts_bundle()
    bg_world = tile_wide_bg(ROOT_DIR / "experiments" / "motionforge" / "assets" / "bg_rooftop_wide.png", 5400, H)
    rng = np.random.default_rng(2027)
    ember_x = rng.uniform(0, 5400, 40)
    ember_y = rng.uniform(0, H, 40)
    ember_s = rng.uniform(35, 105, 40)

    rig = CorrectiveLocomotionRig(scale=SCALE, ground_y=float(GROUND_Y))
    rig_fk = CorrectiveLocomotionRig(scale=SCALE, ground_y=float(GROUND_Y))
    phys = WorldPhysics(ground_y=float(GROUND_Y), seed=2027)
    phys_fk = WorldPhysics(ground_y=float(GROUND_Y), seed=2027)

    # Validation accumulators (Phase 4)
    prev_joints: Dict[str, Tuple[float, float]] | None = None
    prev_root_x: float = phys.x
    prev_angles: Dict[str, float] | None = None
    joint_disps: List[float] = []
    rel_joint_disps: List[float] = []
    bone_len_errs: List[float] = []
    max_ground_pen = 0.0
    max_ang_jump = 0.0
    thigh_l_series: List[float] = []
    thigh_r_series: List[float] = []
    slides_ik: List[float] = []
    slides_fk: List[float] = []
    prev_fl = prev_fr = prev_fl_fk = prev_fr_fk = None

    footsteps: List[float] = []
    jumps: List[float] = []
    lands: List[float] = []
    last_half_step = -1
    impact_flash_t = -99.0

    # Audio-only silent-bed event schedule for MF2-A reference port
    sim_t0 = time.perf_counter()
    snaps = []
    cam_x = 0.0

    for i in range(n_frames):
        t = i * dt
        if exp_id == "MF2-A":
            # Exact reference timing scaled cleanly to 15.0s: 2s idle, 4s walk, 5s run, 4s jump
            mode = "idle" if t < 2.0 else ("walk" if t < 6.0 else ("run" if t < 11.0 else "jump"))
            snaps.append({"t": t, "mode": mode})
            if mode in ("walk", "run") and i % (16 if mode == "walk" else 9) == 0:
                footsteps.append(t)
            continue

        target_vx = 0.0
        stationary = exp_id in ("MF2-B", "MF2-E", "MF2-F")

        if exp_id == "MF2-B":
            # Pure dark-grid locomotion validation: idle (1.5s) -> walk (4s) -> run (5s) -> sprint (4.5s)
            if t < 1.5: rig.set_state("idle")
            elif t < 5.5: rig.set_state("walk")
            elif t < 10.5: rig.set_state("run")
            else: rig.set_state("sprint")
            target_vx = 0.0
        elif exp_id == "MF2-C":
            # Translating world walk (0-7.5s) -> run (7.5-15s) to genuinely expose FK vs IK foot slide!
            if t < 7.5:
                rig.set_state("walk"); rig_fk.set_state("walk"); target_vx = 205.0
            else:
                rig.set_state("run"); rig_fk.set_state("run"); target_vx = 395.0
        elif exp_id == "MF2-D":
            # Dark-grid 9-state jump, gravity & landing demo (2 clean jump arcs!)
            if t < 2.0: rig.set_state("idle"); target_vx = 0.0
            elif t < 3.8: rig.set_state("walk"); target_vx = 195.0
            elif t < 4.15: rig.set_state("jump_prep"); target_vx = 0.0
            elif t < 4.25:
                if rig.state != "takeoff":
                    rig.set_state("takeoff"); phys.trigger_jump(-1020.0); jumps.append(t)
                target_vx = 0.0
            elif not phys.grounded:
                rig.set_state("airborne"); target_vx = 0.0
            elif t < 6.0:
                if rig.state == "airborne": rig.set_state("landing")
                elif rig.state == "landing" and rig.state_time > 0.30: rig.set_state("recovery")
                target_vx = 0.0
            elif t < 9.0: rig.set_state("run"); target_vx = 395.0
            elif t < 9.32: rig.set_state("jump_prep"); target_vx = 120.0
            elif t < 9.42:
                if rig.state != "takeoff":
                    rig.set_state("takeoff"); phys.trigger_jump(-1120.0); jumps.append(t)
                target_vx = 360.0
            elif not phys.grounded:
                rig.set_state("airborne"); target_vx = 360.0
            elif t < 12.2:
                if rig.state == "airborne": rig.set_state("landing")
                elif rig.state == "landing" and rig.state_time > 0.30: rig.set_state("recovery")
                target_vx = 20.0
            else: rig.set_state("idle"); target_vx = 0.0
        elif exp_id in ("MF2-E", "MF2-F"):
            # Full 9-state choreography in-place (root stationary -> zero camera tricks hiding bad motion!)
            if t < 1.2: rig.set_state("idle")
            elif t < 4.0: rig.set_state("walk")
            elif t < 7.0: rig.set_state("run")
            elif t < 9.4: rig.set_state("sprint")
            elif t < 9.75: rig.set_state("jump_prep")
            elif t < 9.85:
                if rig.state != "takeoff":
                    rig.set_state("takeoff"); phys.trigger_jump(-1060.0); jumps.append(t)
            elif not phys.grounded:
                rig.set_state("airborne")
            elif t < 12.2:
                if rig.state == "airborne": rig.set_state("landing")
                elif rig.state == "landing" and rig.state_time > 0.30: rig.set_state("recovery")
            else:
                rig.set_state("idle")
            target_vx = 0.0
        else:  # MF2-G final cinematic rooftop sequence!
            if t < 1.3: rig.set_state("idle"); target_vx = 0.0
            elif t < 4.2: rig.set_state("walk"); target_vx = 215.0
            elif t < 7.2: rig.set_state("run"); target_vx = 410.0
            elif t < 9.2: rig.set_state("sprint"); target_vx = 530.0
            elif t < 9.52: rig.set_state("jump_prep"); target_vx = 180.0
            elif t < 9.62:
                if rig.state != "takeoff":
                    rig.set_state("takeoff"); phys.trigger_jump(-1120.0); jumps.append(t)
                target_vx = 490.0
            elif not phys.grounded:
                rig.set_state("airborne"); target_vx = 480.0
            elif t < 12.4:
                if rig.state == "airborne": rig.set_state("landing")
                elif rig.state == "landing" and rig.state_time > 0.32: rig.set_state("recovery")
                target_vx = 40.0
            else:
                rig.set_state("idle"); target_vx = 0.0

        torso_len = rig.skel.by_name["torso"].length
        lean_est = 0.35 if rig.state == "sprint" else (0.22 if rig.state == "run" else (0.08 if rig.state == "walk" else 0.0))
        collar_xy = (phys.x + math.sin(lean_est) * torso_len * 0.82 - 2.0 * SCALE, phys.y - rig.stand_hip_h - math.cos(lean_est) * torso_len * 0.90)
        head_xy = (collar_xy[0], collar_xy[1] - 90.0 * SCALE)

        ps = phys.step_frame(dt, target_vx=target_vx, collar_xy=collar_xy, head_xy=head_xy, wind_gust=1.5 if rig.state == "sprint" else 1.1)
        if ps["just_landed"]:
            lands.append(t)
            impact_flash_t = t
        wb, pose, hip_xy, contacts, ik_err = rig.evaluate(dt, world_x=ps["x"], phys_y=ps["y"], vy=ps["vy"], use_ik=True)

        # Footstep events synced strictly to gait half-cycles!
        if rig.state in ("walk", "run", "sprint"):
            hs = int(rig.phase * 2.0)
            if hs != last_half_step:
                last_half_step = hs
                footsteps.append(t)
                phys.particles.spawn_footstep(ps["x"], float(GROUND_Y), dir_x=-1.0)

        # Phase 4 quantitative validation measurements
        cur_joints = {k: v.start for k, v in wb.items()}
        if prev_joints is not None:
            rdx = ps["x"] - prev_root_x
            for k in ("knee_l", "knee_r", "lower_leg_l", "lower_leg_r", "foot_l", "foot_r", "lower_arm_l", "lower_arm_r", "hand_l", "hand_r"):
                if k in cur_joints and k in prev_joints:
                    d_abs = math.hypot(cur_joints[k][0] - prev_joints[k][0], cur_joints[k][1] - prev_joints[k][1])
                    d_rel = math.hypot((cur_joints[k][0] - rdx) - prev_joints[k][0], cur_joints[k][1] - prev_joints[k][1])
                    joint_disps.append(d_abs)
                    rel_joint_disps.append(d_rel)
        prev_joints = cur_joints
        prev_root_x = ps["x"]

        if prev_angles is not None:
            for k, v in pose.angles_deg.items():
                if k in prev_angles:
                    max_ang_jump = max(max_ang_jump, abs(v - prev_angles[k]))
        prev_angles = dict(pose.angles_deg)

        bone_len_errs.append(rig.skel.max_joint_disconnect_px(wb))
        pen = max(wb["foot_l"].start[1], wb["foot_r"].start[1]) + rig.ankle_sole - GROUND_Y
        max_ground_pen = max(max_ground_pen, pen)
        if rig.state in ("run", "sprint", "walk"):
            thigh_l_series.append(wb["upper_leg_l"].world_deg)
            thigh_r_series.append(wb["upper_leg_r"].world_deg)

        if rig.state in ("walk", "run", "sprint"):
            if contacts[0] and prev_fl is not None: slides_ik.append(abs(wb["foot_l"].start[0] - prev_fl[0]))
            if contacts[1] and prev_fr is not None: slides_ik.append(abs(wb["foot_r"].start[0] - prev_fr[0]))
        prev_fl = wb["foot_l"].start if contacts[0] else None
        prev_fr = wb["foot_r"].start if contacts[1] else None

        fk_snap = None
        if exp_id == "MF2-C":
            ps_fk = phys_fk.step_frame(dt, target_vx=target_vx, collar_xy=collar_xy, head_xy=head_xy)
            wb_fk, _, _, c_fk, _ = rig_fk.evaluate(dt, world_x=ps_fk["x"], phys_y=ps_fk["y"], vy=ps_fk["vy"], use_ik=False, clamp_ground=False)
            if c_fk[0] and prev_fl_fk is not None: slides_fk.append(abs(wb_fk["foot_l"].start[0] - prev_fl_fk[0]))
            if c_fk[1] and prev_fr_fk is not None: slides_fk.append(abs(wb_fk["foot_r"].start[0] - prev_fr_fk[0]))
            prev_fl_fk = wb_fk["foot_l"].start if c_fk[0] else None
            prev_fr_fk = wb_fk["foot_r"].start if c_fk[1] else None
            fk_snap = (wb_fk, ps_fk, c_fk, float(np.mean(slides_fk)) if slides_fk else 0.0)

        snaps.append({
            "t": t, "state": rig.state, "ps": ps, "wb": wb, "contacts": contacts,
            "scarf": (phys.scarf.x.copy(), phys.scarf.y.copy()),
            "particles": [(p.x, p.y, p.life, p.max_life, p.radius) for p in phys.particles.particles],
            "fk_snap": fk_snap, "impact_flash_t": impact_flash_t,
            "slide_ik_now": float(np.mean(slides_ik)) if slides_ik else 0.0,
        })
    sim_s = round(time.perf_counter() - sim_t0, 3)

    audio_m4a = OUT_DIR / f"{exp_id}_audio.m4a"
    synthesize_experiment_audio(
        audio_m4a, duration_s=DUR, footstep_times_s=footsteps, jump_times_s=jumps, land_times_s=lands,
        wind_strength=0.15 if exp_id in ("MF2-A", "MF2-B", "MF2-C", "MF2-D") else 1.15, seed=2027,
    )
    out_mp4 = OUT_DIR / f"{exp_id}.mp4"
    proc = _open_enc(out_mp4, audio_m4a, eco)
    assert proc.stdin is not None

    # 8 story beats across 15s + dedicated 8-frame running stride strip (1.0s window!)
    sheet_times = [0.8, 3.0, 5.8, 6.3, 8.2, 10.1, 10.9, 13.5]
    sheet_idx = {min(n_frames - 1, int(round(ts * FPS))): k for k, ts in enumerate(sheet_times)}
    tiles: List[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in sheet_times]
    run_strip_times = [6.0 + k * (1.0 / 8.0) for k in range(8)]  # 8 frames inside 1.0s of RUN!
    run_strip_idx = {min(n_frames - 1, int(round(ts * FPS))): k for k, ts in enumerate(run_strip_times)}
    run_tiles: List[np.ndarray] = [np.zeros((320, 180, 3), dtype=np.uint8) for _ in range(8)]

    sc_r = VerletChain(0, 0, n_nodes=9, seg_len=19.0)
    ps_r = ParticleSystem(seed=2027)
    render_s = 0.0
    encode_s = 0.0

    try:
        for i, sn in enumerate(snaps):
            t = sn["t"]
            rt0 = time.perf_counter()
            if exp_id == "MF2-A":
                frame, ref_j = render_reference_frame(sn["mode"], t, w=W, h=H, title="MF2-A · REFERENCE FK REPRODUCTION")
                if i > 0:
                    prev_m = snaps[i - 1]["mode"]
                    if prev_m == sn["mode"]:
                        rel_joint_disps.append(float(np.mean([math.hypot(ref_j[k][0] - prev_joints[k][0], ref_j[k][1] - prev_joints[k][1]) for k in ("knee_l", "knee_r", "foot_l", "foot_r")])))
                        if sn["mode"] in ("walk", "run"):
                            thigh_l_series.append(ref_j["knee_l"][0] - ref_j["hip"][0])
                            thigh_r_series.append(ref_j["knee_r"][0] - ref_j["hip"][0])
                prev_joints = ref_j
            elif exp_id == "MF2-B":
                frame = _draw_dark_grid(W, H, GROUND_Y, 0.0)
                draw_clean_skeleton(frame, sn["wb"], cam_x=sn["ps"]["x"] - W * 0.5, ground_y=GROUND_Y, highlight_contacts=sn["contacts"])
                draw_banner(frame, f"MF2-B · SKELETAL GAIT ({sn['state'].upper()})", "17-bone rig · alternating legs + opposing arms · no AI art")
            elif exp_id == "MF2-C":
                # Split-screen on dark grid: TOP = FK No Lock, BOTTOM = 2-Bone Analytical IK
                wb_fk, ps_fk, c_fk, slide_fk_now = sn["fk_snap"]
                cx = sn["ps"]["x"] - W * 0.5
                top = _draw_dark_grid(W, H // 2, 760, scroll_x=cx)
                bot = _draw_dark_grid(W, H // 2, 760, scroll_x=cx)
                draw_clean_skeleton(top, wb_fk, cam_x=cx, cam_y=GROUND_Y - 760, ground_y=760, highlight_contacts=c_fk)
                draw_clean_skeleton(bot, sn["wb"], cam_x=cx, cam_y=GROUND_Y - 760, ground_y=760, highlight_contacts=sn["contacts"])
                draw_banner(top, "BASELINE: OPEN-LOOP FK", f"Stance slide: {slide_fk_now:.2f} px/frame · no foot lock", y_top=24)
                draw_banner(bot, "IMPROVED: 2-BONE ANALYTICAL IK", f"Stance slide: {sn['slide_ik_now']:.2f} px/frame · ground locked", y_top=24)
                frame = np.vstack([top, bot])
                cv2.line(frame, (0, H // 2), (W, H // 2), (255, 189, 89), 5)
            elif exp_id == "MF2-D":
                cx = max(0.0, sn["ps"]["x"] - W * 0.5)
                frame = _draw_dark_grid(W, H, GROUND_Y, scroll_x=cx)
                draw_clean_skeleton(frame, sn["wb"], cam_x=cx, ground_y=GROUND_Y, highlight_contacts=sn["contacts"])
                draw_banner(frame, f"MF2-D · JUMP & GRAVITY ({sn['state'].upper()})", f"vy={sn['ps']['vy']:+.0f} px/s · ground pen={max_ground_pen:.1f} px")
                draw_state_strip(frame, ALL_STATES_9, sn["state"], 1.0)
            elif exp_id == "MF2-E":
                frame = _draw_dark_grid(W, H, GROUND_Y, 0.0)
                sc_r.x, sc_r.y = sn["scarf"]
                render_skeleton_character(
                    frame, rig.skel, sn["wb"], parts_rgba, parts_meta,
                    cam_x=sn["ps"]["x"] - W * 0.5, scale=SCALE, scarf_chain=sc_r, show_bones=False,
                )
                draw_banner(frame, f"MF2-E · KAVI RIG ({sn['state'].upper()})", "14 RGBA body parts driven by validated 17-bone skeleton")
            elif exp_id == "MF2-F":
                # CROWN JEWEL: Exact Side-by-Side (LEFT: Skeleton | RIGHT: Illustrated Kavi) — IDENTICAL WorldBone dict!
                half_w = W // 2
                left = _draw_dark_grid(half_w, H, GROUND_Y, 0.0)
                right = _draw_dark_grid(half_w, H, GROUND_Y, 0.0)
                cx = sn["ps"]["x"] - half_w * 0.5
                draw_clean_skeleton(left, sn["wb"], cam_x=cx, ground_y=GROUND_Y, highlight_contacts=sn["contacts"])
                sc_r.x, sc_r.y = sn["scarf"]
                render_skeleton_character(right, rig.skel, sn["wb"], parts_rgba, parts_meta, cam_x=cx, scale=SCALE, scarf_chain=sc_r, show_bones=False)
                frame = np.hstack([left, right])
                cv2.line(frame, (half_w, 0), (half_w, H), (255, 189, 89), 5)
                draw_banner(frame, f"MF2-F · 1:1 MOTION TRANSFER ({sn['state'].upper()})", "LEFT: Math Skeleton  |  RIGHT: Illustrated Kavi (identical joints)")
                draw_state_strip(frame, ALL_STATES_9, sn["state"], 1.0)
            else:  # MF2-G final cinematic rooftop sequence!
                target_cam = max(0.0, sn["ps"]["x"] - W * 0.44)
                cam_x += (target_cam - cam_x) * min(1.0, 5.8 * dt)
                shx, shy = sn["ps"]["shake_xy"]
                frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=cam_x + shx, ground_y=GROUND_Y, t=t, ember_x=ember_x, ember_y=ember_y, ember_s=ember_s)
                draw_contact_shadow(frame, sn["ps"]["x"] - cam_x, GROUND_Y, max(0.0, GROUND_Y - sn["ps"]["y"]))
                ps_r.particles = [Particle(px, py, 0, 0, lf, ml, rad, "dust") for (px, py, lf, ml, rad) in sn["particles"]]
                draw_particles(frame, ps_r, cam_x)
                sc_r.x, sc_r.y = sn["scarf"]
                render_skeleton_character(frame, rig.skel, sn["wb"], parts_rgba, parts_meta, cam_x=cam_x + shx, cam_y=shy, scale=SCALE, scarf_chain=sc_r, show_bones=False)
                if sn["state"] in ("run", "sprint", "takeoff", "airborne"):
                    draw_speedlines(frame, int(t * 16), 1.0 if sn["state"] == "sprint" else 0.72)
                dt_imp = t - sn["impact_flash_t"]
                if 0.0 <= dt_imp < (2.0 / FPS):
                    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                    bw = np.where(g > 118, 245, 18).astype(np.uint8)
                    if dt_imp < (1.0 / FPS): bw = 255 - bw
                    frame = np.stack([bw, bw, bw], axis=-1)
                draw_banner(frame, f"MOTIONFORGE II · ROOFTOP ({sn['state'].upper()})", "9-state procedural rig · IK foot lock · Verlet scarf · synced SFX")

            if i in sheet_idx:
                tile = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"t={t:.2f}s", (12, 554), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 224, 140), 2, cv2.LINE_AA)
                tiles[sheet_idx[i]] = tile
            if i in run_strip_idx and exp_id in ("MF2-B", "MF2-F", "MF2-G"):
                rt = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)
                cv2.putText(rt, f"{t:.2f}s", (8, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 224, 140), 1, cv2.LINE_AA)
                run_tiles[run_strip_idx[i]] = rt

            render_s += time.perf_counter() - rt0
            et0 = time.perf_counter()
            proc.stdin.write(frame.tobytes())
            encode_s += time.perf_counter() - et0
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed on {exp_id}: {err[-800:]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sheet_p = RESULTS_DIR / f"sheet_{exp_id}.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    if exp_id in ("MF2-B", "MF2-F", "MF2-G"):
        Image.fromarray(np.hstack(run_tiles), mode="RGB").save(RESULTS_DIR / f"run_stride_8f_{exp_id}.jpg", quality=92)

    qa = run_qa(out_mp4, expected_width=W, expected_height=H, expected_fps=FPS, min_duration=13.0, max_duration=17.0)
    print(json.dumps({
        "experiment_id": exp_id,
        "video": str(out_mp4),
        "sheet": str(sheet_p),
        "sim_time_s": round(sim_s, 3),
        "render_time_s": round(render_s, 3),
        "encode_write_s": round(encode_s, 3),
        "mean_joint_disp_px_f": round(float(np.mean(joint_disps)), 3) if joint_disps else None,
        "mean_rel_joint_disp_px_f": round(float(np.mean(rel_joint_disps)), 3) if rel_joint_disps else None,
        "max_bone_len_err_px": round(float(max(bone_len_errs)), 5) if bone_len_errs else 0.0,
        "stance_foot_slide_ik_px_f": round(float(np.mean(slides_ik)), 3) if slides_ik else None,
        "stance_foot_slide_fk_px_f": round(float(np.mean(slides_fk)), 3) if slides_fk else None,
        "max_ground_penetration_px": round(float(max_ground_pen), 3),
        "lr_thigh_alternation_corr": _pearson(thigh_l_series, thigh_r_series),
        "max_angle_jump_deg": round(float(max_ang_jump), 2) if exp_id != "MF2-A" else None,
        "qa": qa,
    }))


def orchestrate(only: List[str] | None = None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eco = load_active_eco_profile("eco_4gb")
    ids = only or ["MF2-A", "MF2-B", "MF2-C", "MF2-D", "MF2-E", "MF2-F", "MF2-G"]
    out: Dict[str, dict] = {}
    for eid in ids:
        print(f"[mf2c] Running {eid} (15.0s, eco_4gb)...", flush=True)
        cmd = [str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-m", "experiments.motionforge_ii_corrective.run_corrective", "--worker", eid]
        st = run_timed_subprocess(wrap_command(cmd, eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if st["returncode"] != 0:
            raise RuntimeError(f"{eid} failed: {st['stderr'][-800:]}")
        rep = json.loads([ln for ln in st["stdout"].splitlines() if ln.strip().startswith("{")][-1])
        out[eid] = {
            **rep, "total_time_s": st["elapsed_s"], "peak_rss_gb": st["peak_rss_gb"],
            "swap_delta_mb": st["swap_delta_mb"], "thermal_after": st["thermal_after"],
            "mem_pressure_after": st["mem_pressure_after"],
        }
        print(
            f"[mf2c] {eid}: {st['elapsed_s']}s | rss={st['peak_rss_gb']}GB | rel_j={rep['mean_rel_joint_disp_px_f']} "
            f"| lr_corr={rep['lr_thigh_alternation_corr']} | slide_ik={rep['stance_foot_slide_ik_px_f']} "
            f"| pen={rep['max_ground_penetration_px']} | qa={rep['qa']['passed']}",
            flush=True,
        )
    write_json(RESULTS_DIR / "benchmarks.json", {"suite": "MotionForge II Corrective", "experiments": out})
    print("DONE ->", RESULTS_DIR / "benchmarks.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="")
    p.add_argument("--only", default="")
    args = p.parse_args()
    if args.worker:
        _worker(args.worker)
    else:
        orchestrate([x.strip() for x in args.only.split(",") if x.strip()] or None)


if __name__ == "__main__":
    main()

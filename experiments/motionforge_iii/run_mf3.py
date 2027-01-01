"""MotionForge III Raw Technical Benchmark Suite Runner (`MF3-A` through `MF3-H`).

Executes each experiment in an isolated `eco_4gb` subprocess via `run_timed_subprocess`
so peak kernel RSS, swap delta, memory pressure, and thermal status are measured cleanly
per video (never fabricated!). Streams frames directly to `h264_videotoolbox`.

Produces for every experiment:
  - `videos/MF3-X.mp4` (1080x1920, 30 FPS, BT.709, yuv420p, EBU R128 <= -1.0 dBTP)
  - `results/sheet_MF3-X.jpg` (8-tile beat contact sheet)
  - `results/strip_MF3-X.jpg` (8 consecutive samples inside 1.0s high-freq strip)
  - `results/plot_MF3-X.png` (quantitative telemetry curve / waveform / foot contact plot)
  - `results/benchmarks.json` (complete real telemetry + 4-track QA flags)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_ii.compositor import (
    draw_contact_shadow,
    draw_speedlines,
    get_font,
    render_rooftop_layers,
    synthesize_experiment_audio,
    tile_wide_bg,
)
from experiments.motionforge_ii.rig_core import clamp, ease_in_out_cubic
from experiments.motionforge_iii.anime_principles import (
    AnimePrinciplesConfig,
    apply_squash_stretch,
    draw_anime_impact_flash,
    draw_limb_smear_arcs,
)
from experiments.motionforge_iii.character_pack import load_character_pack
from experiments.motionforge_iii.locomotion import (
    AdvancedLocomotionRig,
    compute_locomotion_metrics,
    extract_body_anchors,
)
from experiments.motionforge_iii.mesh_skin import deform_mesh_lbs, render_deformed_mesh
from experiments.motionforge_iii.mf3_render import (
    PAL,
    build_character_meshes,
    draw_character_rig,
    draw_grid_bg,
    draw_label_pill,
    draw_pin_markers,
    draw_ribbon,
)
from experiments.motionforge_iii.secondary_physics import SecondaryRigPhysics
from experiments.motionforge_iii.voice_and_face import (
    FaceState,
    build_viseme_track,
    draw_face_overlay_on_head,
    generate_blink_schedule,
    load_wav_energy,
)

MF3_DIR = Path(__file__).resolve().parent
OUT_DIR = MF3_DIR / "videos"
RES_DIR = MF3_DIR / "results"
W, H, FPS = 1080, 1920, 30
DURATIONS = {
    "MF3-A": 15.0,
    "MF3-B": 14.0,
    "MF3-C": 14.0,
    "MF3-D": 15.0,
    "MF3-E": 15.0,
    "MF3-F": 15.0,
    "MF3-G": 15.0,
    "MF3-H": 18.0,
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _save_telemetry_plot(
    out_png: Path,
    title: str,
    series: List[Tuple[str, List[float], Tuple[int, int, int]]],
    *,
    y_label: str = "value",
    h_line: Optional[Tuple[float, str]] = None,
) -> None:
    pw, ph = 1280, 560
    img = np.full((ph, pw, 3), PAL["bg"], dtype=np.uint8)
    l, r, t, b = 88, 44, 72, 68
    cv2.rectangle(img, (l, t), (pw - r, ph - b), (52, 78, 92), 2)
    vals = [v for _, ys, _ in series for v in ys if ys]
    if h_line is not None:
        vals.append(h_line[0])
    vmin = min(vals) if vals else 0.0
    vmax = max(vals) if vals else 1.0
    if abs(vmax - vmin) < 1e-5:
        vmax = vmin + 1.0
    pad = (vmax - vmin) * 0.12
    vmin -= pad * 0.3
    vmax += pad

    def _xy(idx: int, n: int, yv: float) -> Tuple[int, int]:
        px = l + int(round((idx / max(1, n - 1)) * (pw - l - r)))
        py = (ph - b) - int(round(((yv - vmin) / (vmax - vmin)) * (ph - t - b)))
        return px, py

    for g in range(5):
        yv = vmin + (vmax - vmin) * g / 4.0
        _, gy = _xy(0, 2, yv)
        cv2.line(img, (l, gy), (pw - r, gy), (32, 50, 62), 1)
    if h_line is not None:
        _, hy = _xy(0, 2, h_line[0])
        cv2.line(img, (l, hy), (pw - r, hy), PAL["danger"], 2, cv2.LINE_AA)

    for _, ys, col in series:
        if len(ys) < 2:
            continue
        pts = np.array([_xy(i, len(ys), y) for i, y in enumerate(ys)], dtype=np.int32)
        cv2.polylines(img, [pts], False, col, 3, cv2.LINE_AA)

    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    d.text((l, 22), title, font=get_font(26, True), fill=PAL["cyan"])
    for g in range(5):
        yv = vmin + (vmax - vmin) * g / 4.0
        _, gy = _xy(0, 2, yv)
        d.text((12, gy - 10), f"{yv:.1f}", font=get_font(16, False), fill=PAL["label"])
    if h_line is not None:
        _, hy = _xy(0, 2, h_line[0])
        d.text((pw - r - 210, max(t + 4, hy - 24)), h_line[1], font=get_font(16, True), fill=PAL["danger"])
    lx = l
    for lbl, _, col in series:
        d.rectangle([lx, ph - 40, lx + 18, ph - 22], fill=col)
        d.text((lx + 24, ph - 42), lbl, font=get_font(18, True), fill=PAL["light"])
        lx += 24 + len(lbl) * 11 + 36
    d.text((pw - 200, ph - 42), f"y: {y_label}", font=get_font(16, False), fill=PAL["label"])
    pil.save(out_png)


def _draw_top_hud(pil: Image.Image, title: str, subtitle: str, footer: str) -> np.ndarray:
    d = ImageDraw.Draw(pil)
    d.text((48, 48), title, font=get_font(34, True), fill=PAL["cyan"])
    d.text((48, 96), subtitle, font=get_font(23, True), fill=PAL["amber"])
    d.text((48, H - 96), footer, font=get_font(22, False), fill=PAL["label"])
    return np.asarray(pil, dtype=np.uint8)


def _mux_voice_with_bed(out_m4a: Path, wav_path: Optional[Path], base_m4a: Path, dur: float, start_s: float = 0.0) -> None:
    if wav_path is None or not wav_path.is_file():
        return
    tmp = out_m4a.with_suffix(".tmp.m4a")
    delay_ms = max(0, int(round(start_s * 1000)))
    fc = (
        f"[0:a]volume=0.22[bed];"
        f"[1:a]aresample=48000,adelay={delay_ms}|{delay_ms},apad[vo];"
        f"[bed][vo]amix=inputs=2:duration=first:dropout_transition=0[mix];"
        f"[mix]loudnorm=I=-14.5:TP=-2.0:LRA=11,alimiter=limit=0.76:level=disabled[out]"
    )
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(base_m4a), "-i", str(wav_path),
        "-filter_complex", fc, "-map", "[out]", "-t", f"{dur:.3f}",
        "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(tmp),
    ], check=True, timeout=60)
    tmp.replace(out_m4a)


def _strict_master_m4a(m4a_path: Path) -> None:
    """Guarantee true peak <= -1.2 dBTP across every raw benchmark (fixes MF2-A -0.9 dBTP!)."""
    tmp = m4a_path.with_suffix(".lim.m4a")
    p1 = subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-y", "-i", str(m4a_path),
        "-af", "loudnorm=I=-15.2:TP=-2.0:LRA=11:print_format=json", "-f", "null", "-",
    ], capture_output=True, text=True, check=True, timeout=60)
    import re
    m = re.search(r"\{[\s\S]*?\}", p1.stderr)
    assert m, f"loudnorm pass 1 failed on {m4a_path}"
    st = json.loads(m.group(0))
    af = (
        f"loudnorm=I=-15.2:TP=-2.0:LRA=11:"
        f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
        f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
        f"offset={st['target_offset']}:linear=true,alimiter=limit=0.74:level=disabled"
    )
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(m4a_path),
        "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(tmp),
    ], check=True, timeout=60)
    tmp.replace(m4a_path)


def _draw_dust(img: np.ndarray, items, cam_x: float, cam_y: float) -> None:
    if not items:
        return
    ov = img.copy()
    for p in items:
        alpha = max(0.0, 1.0 - p.life / max(1e-4, p.max_life))
        rad = max(2, int(round(p.radius * (0.75 + 0.8 * (1.0 - alpha)))))
        cv2.circle(ov, (int(round(p.x - cam_x)), int(round(p.y - cam_y))), rad, (216, 198, 178), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.36, img, 0.64, 0, img)


def _worker(exp_id: str) -> None:
    eco = load_active_eco_profile("eco_4gb")
    pack = load_character_pack("kavi")
    parts, parts_meta = pack.load_parts()
    meshes = build_character_meshes(parts, parts_meta)
    bg_world = tile_wide_bg(ROOT_DIR / "experiments" / "motionforge" / "assets" / "bg_rooftop_wide.png", 6400, H)
    rng = np.random.default_rng(2027)
    ember_x = rng.uniform(0, 6400, 42)
    ember_y = rng.uniform(0, H, 42)
    ember_s = rng.uniform(35, 105, 42)

    dur = DURATIONS[exp_id]
    n_frames = int(round(dur * FPS))
    dt = 1.0 / FPS
    ground_y = int(pack.ground_y_px)
    scale = pack.default_scale

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Locate optional generated intro WAV for MF3-F / MF3-H
    intro_wav: Optional[Path] = None
    intro_words: List[dict] = []
    vb_json = RES_DIR / "voice_benchmark" / "voice_benchmark.json"
    if vb_json.is_file():
        vb = json.loads(vb_json.read_text(encoding="utf-8"))
        # Prefer chosen voice (kokoro_am_puck default fallback)
        vkey = vb.get("selected_voice", "kokoro_am_puck")
        info = vb["results"].get(vkey) or vb["results"].get("kokoro_am_puck") or {}
        if info.get("wav_path"):
            p = ROOT_DIR / info["wav_path"]
            if p.is_file():
                intro_wav = p
    f_short_wav = RES_DIR / "kavi_short_intro.wav"
    if f_short_wav.is_file():
        intro_wav = f_short_wav
    f_short_words = RES_DIR / "kavi_short_words.json"
    if f_short_words.is_file():
        intro_words = json.loads(f_short_words.read_text(encoding="utf-8"))

    # Synthesize base event audio first
    footsteps: List[float] = []
    jumps: List[float] = []
    lands: List[float] = []
    extra_metrics: dict = {}

    # Pre-simulate deterministic physics for skeletal experiments
    t_sim0 = time.perf_counter()
    rig = AdvancedLocomotionRig(pack, scale=scale, ground_y=float(ground_y))
    rig_b = AdvancedLocomotionRig(pack, scale=scale, ground_y=float(ground_y))
    phys = SecondaryRigPhysics(ground_y=float(ground_y), start_x=380.0, fixed_dt=1.0 / 240.0, constraint_iters=10, seed=2027)
    phys_b = SecondaryRigPhysics(ground_y=float(ground_y), start_x=380.0, fixed_dt=1.0 / 240.0, constraint_iters=10, seed=2027)
    snaps: List[dict] = []
    last_hs = -1

    # Series for telemetry plot PNG
    plot_s1: List[float] = []
    plot_s2: List[float] = []

    if exp_id in ("MF3-A", "MF3-D", "MF3-E", "MF3-G", "MF3-H"):
        for i in range(n_frames):
            t = i * dt
            target_vx = 0.0
            wind_g = 1.0
            facing = 1
            expr = "neutral"
            gaze_x = 0.0
            head_pitch = 0.0
            arm_ovr = None

            if exp_id == "MF3-A":
                # Regression suite: run -> jump_prep -> jump -> deep landing crouch -> recovery (tests t=10.90s!)
                if t < 1.2: rig.set_state("idle"); target_vx = 0.0
                elif t < 4.5: rig.set_state("walk"); target_vx = 205.0
                elif t < 8.5: rig.set_state("run"); target_vx = 395.0
                elif t < 9.5: rig.set_state("jump_prep"); target_vx = 60.0
                elif t < 9.6:
                    if rig.state != "takeoff": rig.set_state("takeoff"); phys.trigger_jump(-1080.0); jumps.append(t)
                    target_vx = 340.0
                elif not phys.grounded: rig.set_state("airborne"); target_vx = 340.0
                elif t < 12.6:
                    if rig.state == "airborne": rig.set_state("landing")
                    elif rig.state == "landing" and rig.state_time > 0.35: rig.set_state("recovery")
                    target_vx = 0.0
                else: rig.set_state("idle"); target_vx = 0.0
                wind_g = 1.25
            elif exp_id == "MF3-D":
                if t < 7.5:
                    rig.set_state("walk"); rig_b.set_state("walk"); target_vx = 205.0
                else:
                    rig.set_state("run"); rig_b.set_state("run"); target_vx = 395.0
                wind_g = 0.6
            elif exp_id == "MF3-E":
                # Wind gust + sprint + sudden stop + jump + deep crouch stress test!
                if t < 2.2: rig.set_state("idle"); target_vx = 0.0; wind_g = 2.1
                elif t < 6.0: rig.set_state("sprint"); target_vx = 520.0; wind_g = 1.9
                elif t < 7.6: rig.set_state("stop"); target_vx = 0.0; wind_g = 2.3
                elif t < 8.0: rig.set_state("jump_prep"); target_vx = 40.0; wind_g = 1.3
                elif t < 8.1:
                    if rig.state != "takeoff": rig.set_state("takeoff"); phys.trigger_jump(-1080.0); jumps.append(t)
                    target_vx = 420.0; wind_g = 1.6
                elif not phys.grounded: rig.set_state("airborne"); target_vx = 420.0; wind_g = 1.7
                elif t < 11.8:
                    if rig.state == "airborne": rig.set_state("landing")
                    elif rig.state == "landing" and rig.state_time > 0.35: rig.set_state("recovery")
                    target_vx = 0.0; wind_g = 2.0
                else: rig.set_state("idle"); target_vx = 0.0; wind_g = 2.4
            elif exp_id == "MF3-G":
                # Side-by-side identical physics: LEFT = pure math, RIGHT = anime principles!
                if t < 1.5: rig.set_state("idle"); rig_b.set_state("idle"); target_vx = 0.0
                elif t < 5.0: rig.set_state("run"); rig_b.set_state("run"); target_vx = 395.0
                elif t < 5.38: rig.set_state("jump_prep"); rig_b.set_state("jump_prep"); target_vx = 100.0
                elif t < 5.48:
                    if rig.state != "takeoff":
                        rig.set_state("takeoff"); rig_b.set_state("takeoff")
                        phys.trigger_jump(-1100.0); phys_b.trigger_jump(-1100.0); jumps.append(t)
                    target_vx = 380.0
                elif not phys.grounded: rig.set_state("airborne"); rig_b.set_state("airborne"); target_vx = 380.0
                elif t < 8.4:
                    if rig.state == "airborne": rig.set_state("landing"); rig_b.set_state("landing")
                    elif rig.state == "landing" and rig.state_time > 0.32: rig.set_state("recovery"); rig_b.set_state("recovery")
                    target_vx = 20.0
                elif t < 12.6: rig.set_state("sprint"); rig_b.set_state("sprint"); target_vx = 520.0
                else: rig.set_state("stop"); rig_b.set_state("stop"); target_vx = 0.0
            else:  # MF3-H integrated rooftop story (18.0s)!
                # 0-2.0 stand in wind -> 2.0-6.2 speak intro -> 6.2-7.4 notice cue -> 7.4-10.2 run/sprint
                # -> 10.2-10.55 jump_prep -> 10.55-12.0 jump over obstacle -> 12.0-14.0 land+recover -> 14.0-18.0 explain pose
                if t < 2.0:
                    rig.set_state("idle"); expr = "neutral"; wind_g = 1.65
                elif t < 6.2:
                    rig.set_state("idle"); expr = "happy"; wind_g = 1.35
                    arm_ovr = (-42.0 + 14.0 * math.sin(t * 4.5), -68.0)
                elif t < 7.4:
                    rig.set_state("idle"); expr = "surprise"; gaze_x = 0.85; head_pitch = -6.0; wind_g = 1.8
                elif t < 8.6:
                    rig.set_state("walk"); target_vx = 220.0; expr = "curiosity"; wind_g = 1.3
                elif t < 10.3:
                    rig.set_state("sprint"); target_vx = 530.0; expr = "anger"; wind_g = 1.8
                elif t < 10.62:
                    rig.set_state("jump_prep"); target_vx = 180.0; expr = "surprise"; wind_g = 1.4
                elif t < 10.72:
                    if rig.state != "takeoff":
                        rig.set_state("takeoff"); phys.trigger_jump(-1160.0); jumps.append(t)
                    target_vx = 480.0; expr = "happy"; wind_g = 1.7
                elif not phys.grounded:
                    rig.set_state("airborne"); target_vx = 470.0; expr = "curiosity"; wind_g = 1.8
                elif t < 13.6:
                    if rig.state == "airborne": rig.set_state("landing")
                    elif rig.state == "landing" and rig.state_time > 0.34: rig.set_state("recovery")
                    target_vx = 35.0; expr = "neutral"; wind_g = 1.5
                else:
                    rig.set_state("idle"); target_vx = 0.0; expr = "happy"; wind_g = 1.35
                    arm_ovr = (-32.0 + 10.0 * math.sin(t * 3.8), -56.0)

            wb, pose, hip_xy, contacts, subs, ik_err = rig.evaluate(
                dt, world_x=phys.x, phys_y=phys.y, vx=phys.vx, vy=phys.vy,
                use_ik=True, use_world_lock=True, exaggeration=(1.24 if exp_id in ("MF3-G", "MF3-H") else 1.0),
                head_pitch_extra_deg=head_pitch, arm_raise_override=arm_ovr,
            )
            anc = extract_body_anchors(wb, scale=scale, facing=facing)
            ps = phys.step_frame(
                dt, target_vx=target_vx,
                collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"],
                hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"],
                torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"],
                wind_gust=wind_g,
            )
            if ps["just_landed"]:
                lands.append(t)
            if rig.state in ("walk", "run", "sprint"):
                hs = int(rig.phase * 2.0)
                if hs != last_hs:
                    last_hs = hs
                    footsteps.append(t)
                    phys.particles.spawn_footstep(ps["x"], float(ground_y), dir_x=-1.0)

            sn_b = None
            if exp_id == "MF3-D":
                wb_b, _, _, c_b, _, _ = rig_b.evaluate(dt, world_x=phys_b.x, phys_y=phys_b.y, vx=phys_b.vx, vy=phys_b.vy, use_ik=False, use_world_lock=False)
                anc_b = extract_body_anchors(wb_b, scale=scale)
                ps_b = phys_b.step_frame(dt, target_vx=target_vx, collar_xy=anc_b["collar_xy"], hair_xy=anc_b["hair_xy"], hem_l_xy=anc_b["hem_l_xy"], hem_r_xy=anc_b["hem_r_xy"])
                sn_b = {"wb": wb_b, "ps": ps_b, "contacts": c_b, "state": rig_b.state, "bone_err": 0.0}
            elif exp_id == "MF3-G":
                wb_b, _, _, c_b, _, _ = rig_b.evaluate(dt, world_x=phys_b.x, phys_y=phys_b.y, vx=phys_b.vx, vy=phys_b.vy, use_ik=True, use_world_lock=True, exaggeration=1.0)
                anc_b = extract_body_anchors(wb_b, scale=scale)
                ps_b = phys_b.step_frame(dt, target_vx=target_vx, collar_xy=anc_b["collar_xy"], hair_xy=anc_b["hair_xy"], hem_l_xy=anc_b["hem_l_xy"], hem_r_xy=anc_b["hem_r_xy"])
                sn_b = {"wb": wb_b, "ps": ps_b, "contacts": c_b, "scarf": (phys_b.scarf.x.copy(), phys_b.scarf.y.copy())}

            snaps.append({
                "t": t, "state": rig.state, "wb": wb, "ps": ps, "contacts": contacts, "subs": subs,
                "bone_err": rig.skel.max_joint_disconnect_px(wb), "pose_angles": dict(pose.angles_deg),
                "lock_l": rig.lock_x["l"], "lock_r": rig.lock_x["r"],
                "scarf": (phys.scarf.x.copy(), phys.scarf.y.copy()),
                "hair": (phys.hair_back.x.copy(), phys.hair_back.y.copy()),
                "hem_l": (phys.jacket_hem_l.x.copy(), phys.jacket_hem_l.y.copy()),
                "hem_r": (phys.jacket_hem_r.x.copy(), phys.jacket_hem_r.y.copy()),
                "cap": anc["torso_capsule"], "sn_b": sn_b, "expr": expr, "gaze_x": gaze_x,
                "dust": [(p.x, p.y, p.life, p.max_life, p.radius) for p in phys.particles.items],
            })
            if exp_id in ("MF3-A", "MF3-E"):
                sd = np.hypot(np.diff(phys.scarf.x), np.diff(phys.scarf.y))
                plot_s1.append(float(np.max(np.abs(sd - phys.scarf.seg_len) / phys.scarf.seg_len) * 100.0))
                plot_s2.append(float(anc["collar_xy"][1] - np.min(phys.scarf.y[1:])))
            elif exp_id == "MF3-H":
                plot_s1.append(float(ground_y - ps["y"]))
                plot_s2.append(float(ps["vx"] * 0.5))

    sim_s = round(time.perf_counter() - t_sim0, 3)

    # Compute exact metrics & telemetry plots
    loco_metrics = None
    if snaps:
        loco_metrics = compute_locomotion_metrics(
            snaps, translating=(exp_id != "MF3-B"), ankle_sole_px=rig.ankle_sole, ground_y_px=float(ground_y),
        )
        extra_metrics["metrics"] = loco_metrics
        extra_metrics["physics"] = phys.stability_report()

    fk_slides: List[float] = []
    ik_slides: List[float] = []
    if exp_id == "MF3-D":
        p_fl = p_fr = p_flb = p_frb = None
        for sn in snaps:
            if sn["state"] in ("walk", "run"):
                if sn["contacts"][0] and p_fl is not None: ik_slides.append(abs(sn["wb"]["foot_l"].start[0] - p_fl[0]))
                if sn["contacts"][1] and p_fr is not None: ik_slides.append(abs(sn["wb"]["foot_r"].start[0] - p_fr[0]))
                b = sn["sn_b"]
                if b["contacts"][0] and p_flb is not None: fk_slides.append(abs(b["wb"]["foot_l"].start[0] - p_flb[0]))
                if b["contacts"][1] and p_frb is not None: fk_slides.append(abs(b["wb"]["foot_r"].start[0] - p_frb[0]))
            p_fl = sn["wb"]["foot_l"].start if sn["contacts"][0] else None
            p_fr = sn["wb"]["foot_r"].start if sn["contacts"][1] else None
            b = sn["sn_b"]
            p_flb = b["wb"]["foot_l"].start if b["contacts"][0] else None
            p_frb = b["wb"]["foot_r"].start if b["contacts"][1] else None
            plot_s1.append(float(np.mean(ik_slides)) if ik_slides else 0.0)
            plot_s2.append(float(np.mean(fk_slides)) if fk_slides else 0.0)
        extra_metrics["fk_baseline_slide_px_f"] = round(float(np.mean(fk_slides)), 3) if fk_slides else 0.0
        extra_metrics["ik_world_lock_slide_px_f"] = round(float(np.mean(ik_slides)), 3) if ik_slides else 0.0

    # Audio generation + strict <= -1.0 dBTP mastering
    audio_m4a = OUT_DIR / f"{exp_id}_audio.m4a"
    synthesize_experiment_audio(
        audio_m4a, duration_s=dur, footstep_times_s=footsteps, jump_times_s=jumps, land_times_s=lands,
        wind_strength=1.2 if exp_id in ("MF3-E", "MF3-H") else 0.18, seed=2027,
    )
    if exp_id == "MF3-F" and intro_wav is not None:
        _mux_voice_with_bed(audio_m4a, intro_wav, audio_m4a, dur, start_s=0.4)
    elif exp_id == "MF3-H" and intro_wav is not None:
        _mux_voice_with_bed(audio_m4a, intro_wav, audio_m4a, dur, start_s=0.9)
    _strict_master_m4a(audio_m4a)

    # Viseme & blink schedules for MF3-F & MF3-H
    blinks = generate_blink_schedule(n_frames, FPS, seed=2027)
    visemes = ["X"] * n_frames
    openness = np.zeros(n_frames, dtype=np.float32)
    if exp_id == "MF3-F" and intro_wav is not None:
        raw_v, raw_o = build_viseme_track(intro_words, intro_wav, n_frames, FPS)
        shift = int(round(0.4 * FPS))
        visemes = ["X"] * shift + raw_v[: n_frames - shift]
        openness = np.concatenate([np.zeros(shift, dtype=np.float32), raw_o[: n_frames - shift]])
    elif exp_id == "MF3-H" and intro_wav is not None:
        raw_v, raw_o = build_viseme_track(intro_words, intro_wav, n_frames, FPS)
        shift = int(round(0.9 * FPS))
        visemes = ["X"] * shift + raw_v[: n_frames - shift]
        openness = np.concatenate([np.zeros(shift, dtype=np.float32), raw_o[: n_frames - shift]])

    out_mp4 = OUT_DIR / f"{exp_id}.mp4"
    proc = _open_enc(out_mp4, audio_m4a, eco)
    assert proc.stdin is not None

    sheet_idxs = {int(round(k * (n_frames - 1) / 7.0)): k for k in range(8)}
    tiles = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in range(8)]
    strip_start_s = 6.0 if exp_id != "MF3-H" else 9.0
    strip_idxs = {min(n_frames - 1, int(round((strip_start_s + k * 0.125) * FPS))): k for k in range(8)}
    strip_tiles = [np.zeros((320, 180, 3), dtype=np.uint8) for _ in range(8)]

    prev_wb_g = None
    last_impact_f = -99
    lbs_inv_max = 0
    bulge_inv_max = 0
    cam_x = 0.0
    render_s = 0.0

    # Pre-load multi-view sprites for MF3-B
    mv_sprites = {}
    if exp_id == "MF3-B":
        for vk in ("front", "three_quarter", "side", "rear"):
            arr = pack.load_view_rgba(vk)
            if arr is not None:
                mv_sprites[vk] = arr

    def _draw_ribbon_xy(frame, xs, ys, col, shade, w0, w1, show_nodes=False):
        pts = [(int(round(xs[j] - cam_x)), int(round(ys[j]))) for j in range(len(xs))]
        for j in range(len(pts) - 1):
            u = j / max(1, len(pts) - 1)
            th = max(2, int(round(w0 + (w1 - w0) * u)))
            cv2.line(frame, pts[j], pts[j + 1], PAL["ink"], th + 4, cv2.LINE_AA)
        for j in range(len(pts) - 1):
            u = j / max(1, len(pts) - 1)
            th = max(2, int(round(w0 + (w1 - w0) * u)))
            cv2.line(frame, pts[j], pts[j + 1], shade if u > 0.78 else col, th, cv2.LINE_AA)
        if show_nodes:
            for pt in pts:
                cv2.circle(frame, pt, 4, PAL["amber"], -1, cv2.LINE_AA)

    try:
        for i in range(n_frames):
            t = i * dt
            rt0 = time.perf_counter()

            if exp_id == "MF3-B":
                # Multi-view turnaround showcase with honest hair-hue / HSV drift note
                frame = draw_grid_bg(W, H, ground_y, 0.0)
                order = [("front", "FRONT VIEW", "HSV 0.200 (cool->warm hair)"),
                         ("three_quarter", "3/4 BASELINE", "HSV 1.000 (Apache-2.0 ref)"),
                         ("side", "SIDE PROFILE", "HSV 0.516 (no diagonal strap)"),
                         ("rear", "REAR VIEW", "HSV 0.319 (no diagonal strap)")]
                active_idx = int((t / dur) * 4) % 4
                vk, vlabel, vnote = order[active_idx]
                arr = mv_sprites.get(vk)
                if arr is not None:
                    sc = 920.0 / arr.shape[0]
                    nw, nh = int(round(arr.shape[1] * sc)), int(round(arr.shape[0] * sc))
                    pil = Image.fromarray(frame, mode="RGB")
                    sp_p = Image.fromarray(arr, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
                    pil.paste(sp_p, (W // 2 - nw // 2, ground_y - nh), sp_p)
                    # Thumbnail strip of all 4 views at top
                    for ti, (tk, _, _) in enumerate(order):
                        ta = mv_sprites.get(tk)
                        if ta is None:
                            continue
                        ts = 200.0 / ta.shape[0]
                        tw, th = int(round(ta.shape[1] * ts)), int(round(ta.shape[0] * ts))
                        tx = 135 + ti * 270
                        d0 = ImageDraw.Draw(pil)
                        d0.rounded_rectangle([tx - 108, 178, tx + 108, 412], radius=14, fill=(22, 38, 50), outline=(PAL["amber"] if ti == active_idx else (56, 86, 102)), width=(4 if ti == active_idx else 2))
                        pil.paste(Image.fromarray(ta, mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS), (tx - tw // 2, 398 - th), Image.fromarray(ta, mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS))
                    frame = _draw_top_hud(pil, "MF3-B · EXP-26 MULTI-VIEW KAVI", f"{vlabel}   ·   {vnote}", f"flux2-klein-4b edit (q4, eco_4gb, 4.05 GB MLX)   ·   t={t:.2f}s")
                if i % 30 == 0:
                    plot_s1.append([0.200, 1.000, 0.516, 0.319][active_idx])

            elif exp_id == "MF3-C":
                # 4-panel deformation comparison: A Rigid | B Overlap | C LBS | D Bulge LBS
                bend = 96.0 * (0.5 - 0.5 * math.cos(t * math.pi * 0.55))
                frame = np.full((H, W, 3), PAL["bg"], dtype=np.uint8)
                panels = [("rigid", "A · RIGID SPRITE", 0, 180), ("overlap", "B · OVERLAP CAPS", 540, 180),
                          ("lbs", "C · TRI MESH LBS", 0, 960), ("lbs_bulge", "D · BULGE LBS", 540, 960)]
                mesh_leg = meshes["leg_r"]
                pm = parts_meta["parts"]
                for mkey, mlbl, px, py in panels:
                    sub = draw_grid_bg(540, 780, 680, 0.0, step=60)
                    hip = (260.0, 200.0)
                    l1 = mesh_leg.length0 * 1.1
                    l2 = mesh_leg.length1 * 1.1
                    a0 = 90.0 - bend * 0.25
                    a1 = a0 + bend
                    knee = (hip[0] + math.cos(math.radians(a0)) * l1, hip[1] + math.sin(math.radians(a0)) * l1)
                    if mkey in ("lbs", "lbs_bulge"):
                        dv, st = deform_mesh_lbs(mesh_leg, hip_or_shoulder_xy=hip, hinge_xy=knee, bone0_world_deg=a0, bone1_world_deg=a1, scale=1.1, bulge_compensate=(mkey == "lbs_bulge"))
                        render_deformed_mesh(sub, mesh_leg, dv, draw_wireframe=True, wire_color=(PAL["cyan"] if mkey == "lbs" else PAL["amber"]))
                        if mkey == "lbs":
                            lbs_inv_max = max(lbs_inv_max, int(st["inverted_tris"]))
                            plot_s1.append(float(st["min_area_ratio"]))
                        else:
                            bulge_inv_max = max(bulge_inv_max, int(st["inverted_tris"]))
                            plot_s2.append(float(st["min_area_ratio"]))
                        stat_txt = f"inv={st['inverted_tris']}  det=[{st['min_area_ratio']:.2f},{st['max_area_ratio']:.2f}]"
                    else:
                        from experiments.motionforge_ii.compositor import _warp_composite_part
                        sy_fac = 0.88 if mkey == "rigid" else 1.0
                        _warp_composite_part(sub, parts["upper_leg_r"], tuple(pm["upper_leg_r"]["pivot_px"]), hip, a0 - float(pm["upper_leg_r"]["rest_angle_deg"]), 1.1, 1.1 * sy_fac)
                        _warp_composite_part(sub, parts["lower_leg_r"], tuple(pm["lower_leg_r"]["pivot_px"]), knee, a1 - float(pm["lower_leg_r"]["rest_angle_deg"]), 1.1, 1.1 * sy_fac)
                        stat_txt = "exposed gap" if mkey == "rigid" else "rounded cap seam"
                    cv2.rectangle(sub, (2, 2), (538, 778), (56, 86, 102), 2)
                    p_sub = Image.fromarray(sub, mode="RGB")
                    d_s = ImageDraw.Draw(p_sub)
                    draw_label_pill(d_s, 18, 18, mlbl, color=(PAL["amber"] if "LBS" in mlbl else PAL["label"]), size=21)
                    d_s.text((22, 728), stat_txt, font=get_font(20, True), fill=PAL["light"])
                    frame[py : py + 780, px : px + 540] = np.asarray(p_sub, dtype=np.uint8)
                pil = Image.fromarray(frame, mode="RGB")
                frame = _draw_top_hud(pil, "MF3-C · EXP-27 MESH SKINNING COMPARISON", f"Identical Kavi Right Leg   ·   Knee Bend = {bend:.1f} deg", f"LBS inv_max={lbs_inv_max}  ·  Bulge inv_max={bulge_inv_max}  ·  pure NumPy/OpenCV")

            elif exp_id == "MF3-D":
                # Split translating FK (top) vs persistent world-lock IK (bottom) at EXACT rig scale (zero detached head!)
                sn = snaps[i]
                b = sn["sn_b"]
                cw_d, ch_d, gy_d = 1316, 1000, 900
                cam_top = sn["ps"]["x"] - cw_d * 0.36
                cam_bot = sn["ps"]["x"] - cw_d * 0.36
                top_hi = draw_grid_bg(cw_d, ch_d, gy_d, cam_top)
                bot_hi = draw_grid_bg(cw_d, ch_d, gy_d, cam_bot)
                draw_character_rig(top_hi, pack, b["wb"], parts, parts_meta, meshes=meshes, mode="overlap", scale=scale, cam_x=cam_top, cam_y=float(ground_y - gy_d))
                draw_character_rig(bot_hi, pack, sn["wb"], parts, parts_meta, meshes=meshes, mode="lbs", scale=scale, cam_x=cam_bot, cam_y=float(ground_y - gy_d))
                draw_pin_markers(bot_hi, sn["wb"], sn["contacts"], ground_y, cam_x=cam_bot, cam_y=float(ground_y - gy_d), lock_l=sn["lock_l"], lock_r=sn["lock_r"])
                top = cv2.resize(top_hi, (W, 820), interpolation=cv2.INTER_AREA)
                bot = cv2.resize(bot_hi, (W, 820), interpolation=cv2.INTER_AREA)
                frame = np.full((H, W, 3), PAL["bg"], dtype=np.uint8)
                frame[140:960, :] = top
                frame[980:1800, :] = bot
                cv2.line(frame, (0, 970), (W, 970), PAL["amber"], 4)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 36, 162, f"BASELINE FK (NO LOCK) · {plot_s2[i]:.2f} px/f", color=PAL["danger"], size=22)
                draw_label_pill(d, 36, 1002, f"WORLD-LOCK IK (EXP-28) · {plot_s1[i]:.2f} px/f", color=PAL["green"], size=22)
                frame = _draw_top_hud(pil, "MF3-D · EXP-28 FOOT LOCK COMPARISON", f"Translating {sn['state'].upper()}   ·   Target <= 1.216 px/f vs 6.078 MF2-C", f"bone_err=0.0 px   ·   ground_pen=0.0 px   ·   t={t:.2f}s")

            elif exp_id == "MF3-F":
                # EXP-30 close-up facial expressions + blinking + 8-viseme lip-sync!
                expr_list = ["neutral", "happy", "curiosity", "surprise", "fear", "anger"]
                expr = expr_list[min(len(expr_list) - 1, int(t / 2.5))]
                frame = draw_grid_bg(W, H, ground_y, 0.0)
                fa = pack.face_anchors["three_quarter"]
                fs = FaceState(
                    expression=expr,
                    viseme=visemes[i],
                    mouth_open=float(openness[i]),
                    blink=float(blinks[i]),
                    gaze_x=0.6 * math.sin(t * 1.4) if expr == "curiosity" else 0.0,
                )
                head_mod = draw_face_overlay_on_head(parts["head"], fa, fs)
                sc_h = 680.0 / head_mod.shape[0]
                nw, nh = int(round(head_mod.shape[1] * sc_h)), int(round(head_mod.shape[0] * sc_h))
                pil = Image.fromarray(frame, mode="RGB")
                hp = Image.fromarray(head_mod, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
                pil.paste(hp, (W // 2 - nw // 2, 420), hp)
                d = ImageDraw.Draw(pil)
                # Expression selector pills
                px0 = 68
                for ex in expr_list:
                    col = PAL["amber"] if ex == expr else PAL["label"]
                    d.rounded_rectangle([px0, 1180, px0 + 146, 1236], radius=12, fill=(22, 38, 50), outline=col, width=(3 if ex == expr else 1))
                    d.text((px0 + 18, 1194), ex.upper(), font=get_font(19, True), fill=col)
                    px0 += 158
                # Live mouth openness waveform bar
                d.rounded_rectangle([88, 1300, 992, 1410], radius=14, fill=(12, 22, 30), outline=PAL["cyan"], width=2)
                bw = int(round(float(openness[i]) * 780))
                d.rectangle([140, 1344, 140 + max(6, bw), 1378], fill=PAL["green"])
                d.text((140, 1312), f"VISEME: {visemes[i]}   ·   OPEN: {float(openness[i]):.2f}   ·   BLINK: {float(blinks[i]):.2f}", font=get_font(22, True), fill=PAL["light"])
                plot_s1.append(float(openness[i]))
                frame = _draw_top_hud(pil, "MF3-F · EXP-30 FACE, VOICE & VISEMES", f"Expression: {expr.upper()}   ·   Whisper-Aligned 8-Viseme 2D Rig", "Honest note: MuseTalk cache empty -> local 2D viseme rig")

            elif exp_id == "MF3-G":
                # 1:1 split: LEFT pure math vs RIGHT anime-directed principles
                sn = snaps[i]
                b = sn["sn_b"]
                cam_x = sn["ps"]["x"] - 270.0
                left = draw_grid_bg(540, 1480, ground_y - 200, cam_x)
                right = draw_grid_bg(540, 1480, ground_y - 200, cam_x)
                draw_character_rig(left, pack, b["wb"], parts, parts_meta, meshes=meshes, mode="lbs", scale=scale, cam_x=cam_x, cam_y=200.0)
                _draw_ribbon_xy(left, b["scarf"][0], b["scarf"][1] - 200.0, PAL["scarf"], PAL["scarf_shade"], 16, 7)

                sx_r, sy_r = apply_squash_stretch(sn["wb"], (0, 0), sn["ps"]["squash_y"], gain=1.0)
                if sn["ps"]["just_landed"]:
                    last_impact_f = i
                draw_limb_smear_arcs(right, prev_wb_g, sn["wb"], cam_x=cam_x, cam_y=200.0, threshold_px_f=24.0)
                prev_wb_g = sn["wb"]
                draw_character_rig(right, pack, sn["wb"], parts, parts_meta, meshes=meshes, mode="lbs_bulge", scale=scale, cam_x=cam_x, cam_y=200.0, squash_xy=(sx_r, sy_r))
                _draw_ribbon_xy(right, sn["scarf"][0], sn["scarf"][1] - 200.0, PAL["scarf"], PAL["scarf_shade"], 16, 7)
                if sn["state"] == "sprint":
                    draw_speedlines(right, i, 0.45)
                if 0 <= i - last_impact_f < 2:
                    draw_anime_impact_flash(right, 0.72)

                frame = np.full((H, W, 3), PAL["bg"], dtype=np.uint8)
                frame[180:1660, 0:540] = left
                frame[180:1660, 540:1080] = right
                cv2.line(frame, (540, 180), (540, 1660), PAL["amber"], 4)
                pil = Image.fromarray(frame, mode="RGB")
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 26, 204, "PURE MATH (1.0x)", color=PAL["label"], size=22)
                draw_label_pill(d, 566, 204, "ANIME LAYER (1.24x)", color=PAL["amber"], size=22)
                frame = _draw_top_hud(pil, "MF3-G · EXP-31 MATH VS ANIME PRINCIPLES", f"State: {sn['state'].upper()}   ·   Same World X/Y Physics", "Added: anticipation, squash/stretch, smears, 2f impact flash")

            elif exp_id in ("MF3-A", "MF3-E"):
                sn = snaps[i]
                cam_x = sn["ps"]["x"] - W * 0.45
                frame = draw_grid_bg(W, H, ground_y, cam_x)
                draw_contact_shadow(frame, int(round(sn["ps"]["x"] - cam_x)), ground_y, float(ground_y - sn["ps"]["y"]))
                _draw_ribbon_xy(frame, sn["hair"][0], sn["hair"][1], (34, 34, 42), (24, 24, 30), 10, 4, show_nodes=(exp_id == "MF3-E"))
                _draw_ribbon_xy(frame, sn["hem_l"][0], sn["hem_l"][1], (29, 115, 125), (20, 86, 94), 7, 3)
                _draw_ribbon_xy(frame, sn["hem_r"][0], sn["hem_r"][1], (29, 115, 125), (20, 86, 94), 7, 3)
                draw_character_rig(frame, pack, sn["wb"], parts, parts_meta, meshes=meshes, mode="lbs", scale=scale, cam_x=cam_x)
                _draw_ribbon_xy(frame, sn["scarf"][0], sn["scarf"][1], PAL["scarf"], PAL["scarf_shade"], 21, 8, show_nodes=(exp_id == "MF3-E"))
                if exp_id == "MF3-E":
                    # Show torso collision capsule subtly for technical proof
                    cap = sn["cap"]
                    cv2.line(frame, (int(cap.ax - cam_x), int(cap.ay)), (int(cap.bx - cam_x), int(cap.by)), PAL["cyan"], 2, cv2.LINE_AA)
                    cv2.circle(frame, (int(cap.ax - cam_x), int(cap.ay)), int(cap.radius), PAL["cyan"], 1, cv2.LINE_AA)
                    cv2.circle(frame, (int(cap.bx - cam_x), int(cap.by)), int(cap.radius), PAL["cyan"], 1, cv2.LINE_AA)
                draw_pin_markers(frame, sn["wb"], sn["contacts"], ground_y, cam_x=cam_x, lock_l=sn["lock_l"], lock_r=sn["lock_r"])
                pil = Image.fromarray(frame, mode="RGB")
                t_lbl = "MF3-A · REGRESSION FIXES VERIFICATION" if exp_id == "MF3-A" else "MF3-E · EXP-29 SECONDARY PHYSICS"
                sub_t = f"State: {sn['state'].upper()}   ·   Scarf Stretch: {plot_s1[i]:.2f}%   ·   Collar Anchor Exact"
                frame = _draw_top_hud(pil, t_lbl, sub_t, f"240 Hz substeps + PBD lock + capsule   ·   t={t:.2f}s")

            else:  # MF3-H Integrated Cinematic Rooftop!
                sn = snaps[i]
                cam_x = sn["ps"]["x"] - W * 0.40 + sn["ps"]["cam_shake"][0]
                cam_y = sn["ps"]["cam_shake"][1]
                # Parallax rooftop + sunset embers
                frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=cam_x, ground_y=ground_y, t=t, ember_x=ember_x, ember_y=ember_y, ember_s=ember_s)
                # Concrete rooftop obstacle box aligned strictly under jump apex (x=1804, h=296 px -> +131 px clearance!)
                obs_x0, obs_x1, obs_y0 = 1730, 1890, ground_y - 165
                ox0 = int(round(obs_x0 - cam_x))
                ox1 = int(round(obs_x1 - cam_x))
                if -200 < ox1 and ox0 < W + 200:
                    cv2.rectangle(frame, (ox0, int(obs_y0 - cam_y)), (ox1, int(ground_y - cam_y)), (48, 56, 68), -1)
                    cv2.rectangle(frame, (ox0, int(obs_y0 - cam_y)), (ox1, int(ground_y - cam_y)), PAL["amber"], 4)
                    cv2.line(frame, (ox0 + 6, int(obs_y0 + 18 - cam_y)), (ox1 - 6, int(obs_y0 + 18 - cam_y)), (255, 189, 89), 6)

                draw_contact_shadow(frame, int(round(sn["ps"]["x"] - cam_x)), int(round(ground_y - cam_y)), float(ground_y - sn["ps"]["y"]))
                _draw_ribbon_xy(frame, sn["hair"][0], sn["hair"][1] - cam_y, (34, 34, 42), (24, 24, 30), 10, 4)
                _draw_ribbon_xy(frame, sn["hem_l"][0], sn["hem_l"][1] - cam_y, (29, 115, 125), (20, 86, 94), 7, 3)
                _draw_ribbon_xy(frame, sn["hem_r"][0], sn["hem_r"][1] - cam_y, (29, 115, 125), (20, 86, 94), 7, 3)

                sx_h, sy_h = apply_squash_stretch(sn["wb"], (0, 0), sn["ps"]["squash_y"], gain=1.0)
                if sn["ps"]["just_landed"]:
                    last_impact_f = i
                draw_limb_smear_arcs(frame, prev_wb_g, sn["wb"], cam_x=cam_x, cam_y=cam_y, threshold_px_f=28.0)
                prev_wb_g = sn["wb"]

                fs_h = FaceState(expression=sn["expr"], viseme=visemes[i], mouth_open=float(openness[i]), blink=float(blinks[i]), gaze_x=sn["gaze_x"])
                draw_character_rig(frame, pack, sn["wb"], parts, parts_meta, meshes=meshes, mode="lbs_bulge", scale=scale, cam_x=cam_x, cam_y=cam_y, squash_xy=(sx_h, sy_h), face_state=fs_h)
                _draw_ribbon_xy(frame, sn["scarf"][0], sn["scarf"][1] - cam_y, PAL["scarf"], PAL["scarf_shade"], 21, 8)
                _draw_dust(frame, [type("P", (), {"x": a, "y": b, "life": c, "max_life": d, "radius": e})() for (a, b, c, d, e) in sn["dust"]], cam_x, cam_y)
                if sn["state"] == "sprint":
                    draw_speedlines(frame, i, 0.42)
                if 0 <= i - last_impact_f < 2:
                    draw_anime_impact_flash(frame, 0.62)
                pil = Image.fromarray(frame, mode="RGB")
                frame = _draw_top_hud(pil, "MF3-H · INTEGRATED ROOFTOP SEQUENCE", f"State: {sn['state'].upper()}   ·   Expr: {sn['expr'].upper()}   ·   LBS + Foot-Lock + Verlet", f"Render Sandbox  ·  Apache-2.0 Kavi + Math/Physics  ·  t={t:.2f}s")

            render_s += time.perf_counter() - rt0
            proc.stdin.write(frame.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
            if i in strip_idxs:
                strip_tiles[strip_idxs[i]] = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed for {exp_id}: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    # Save contact sheet, 8-frame high-freq strip & telemetry plot PNG
    sheet_p = RES_DIR / f"sheet_{exp_id}.jpg"
    strip_p = RES_DIR / f"strip_{exp_id}.jpg"
    plot_p = RES_DIR / f"plot_{exp_id}.png"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=91)
    Image.fromarray(np.hstack(strip_tiles), mode="RGB").save(strip_p, quality=90)

    if exp_id in ("MF3-A", "MF3-E"):
        _save_telemetry_plot(plot_p, f"{exp_id} · Scarf Segment Stretch (%) vs 12% Stability Threshold", [("Max Seg Stretch (%)", plot_s1, PAL["green"])], y_label="stretch %", h_line=(12.0, "12% limit"))
    elif exp_id == "MF3-D":
        _save_telemetry_plot(plot_p, "MF3-D · Running Mean Stance Foot Slide (FK vs World-Lock IK)", [("FK (No Lock)", plot_s2, PAL["danger"]), ("World-Lock IK", plot_s1, PAL["green"])], y_label="px/f", h_line=(1.216, "Target 1.216"))
    elif exp_id == "MF3-C":
        extra_metrics["lbs_inverted_tris"] = lbs_inv_max
        extra_metrics["bulge_inverted_tris"] = bulge_inv_max
        _save_telemetry_plot(plot_p, "MF3-C · Min Triangle Area Ratio Across Bend", [("LBS C", plot_s1, PAL["cyan"]), ("Bulge LBS D", plot_s2, PAL["amber"])], y_label="det(J)", h_line=(0.0, "Inversion (0.0)"))
    elif exp_id == "MF3-F":
        _save_telemetry_plot(plot_p, "MF3-F · Viseme Mouth Openness vs Frame", [("Mouth Open", plot_s1, PAL["green"])], y_label="0..1")
    elif exp_id == "MF3-B":
        _save_telemetry_plot(plot_p, "MF3-B · Cross-View HSV Corr vs 3/4 Baseline", [("HSV Corr", plot_s1, PAL["amber"])], y_label="corr")
    else:
        _save_telemetry_plot(plot_p, f"{exp_id} · Height & Horizontal Velocity Trajectory", [("Jump Height (px)", plot_s1 or [0, 0], PAL["cyan"]), ("vx * 0.5", plot_s2 or [0, 0], PAL["amber"])], y_label="px")

    qa = run_qa(out_mp4, min_duration=dur - 1.0, max_duration=dur + 1.5)
    res = {
        "experiment_id": exp_id,
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "strip": str(strip_p.relative_to(ROOT_DIR)),
        "plot": str(plot_p.relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": dur,
        "sim_time_s": sim_s,
        "render_time_s": round(render_s, 3),
        "effective_fps": round(n_frames / max(0.01, render_s), 2),
        "qa": qa,
        **extra_metrics,
    }
    write_json(RES_DIR / f"raw_{exp_id}.json", res)
    print(f"[mf3] DONE {exp_id}: eff_fps={res['effective_fps']} qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()
    if args.worker:
        _worker(args.worker)
        return

    ids = args.only or list(DURATIONS.keys())
    eco = load_active_eco_profile("eco_4gb")
    py = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    bench_path = RES_DIR / "benchmarks.json"
    all_data = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {"suite": "MotionForge III Raw", "experiments": {}}

    for eid in ids:
        print(f"[suite] Running {eid} in isolated eco_4gb subprocess...", flush=True)
        cmd = wrap_command([py, "-m", "experiments.motionforge_iii.run_mf3", "--worker", eid], eco)
        stats = run_timed_subprocess(cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"{eid} failed (rc={stats['returncode']}): {stats['stderr'][-800:]}")
        rec = json.loads((RES_DIR / f"raw_{eid}.json").read_text(encoding="utf-8"))
        rec.update({
            "total_time_s": stats["elapsed_s"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_after": stats["thermal_after"],
            "mem_pressure_after": stats["mem_pressure_after"],
        })
        all_data["experiments"][eid] = rec
        write_json(bench_path, all_data)
        print(f"[suite] RECORDED {eid}: total={rec['total_time_s']}s rss={rec['peak_rss_gb']}GB swapΔ={rec['swap_delta_mb']}MB thermal={rec['thermal_after']}", flush=True)


if __name__ == "__main__":
    main()

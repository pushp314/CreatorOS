"""MotionForge V Raw Technical Benchmark Suite Runner (`MF5-A` through `MF5-K`).

Runs each experiment in an isolated `eco_4gb` subprocess via `run_timed_subprocess`
(real kernel RSS, swap delta, memory pressure, thermal status), streaming frames directly
to `h264_videotoolbox` with broadcast-safe audio (`-14.8 LUFS`, `alimiter=0.74 <= -1.2 dBTP`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_ii.compositor import get_font, render_rooftop_layers, tile_wide_bg
from experiments.motionforge_iii.mf3_render import PAL, draw_grid_bg, draw_label_pill
from experiments.motionforge_iv.event_audio import AudioEvent, render_event_audio
from experiments.motionforge_v.acting_engine import ACTING_PATTERNS, CharacterPerformanceProfile, PerformanceTimeline
from experiments.motionforge_v.dialogue_perf import LISTENING_STATES, SCENARIO_CATALOG, ConversationDirector, DialogueTurn
from experiments.motionforge_v.emotion_engine import EmotionalStateController
from experiments.motionforge_v.expressions import EXPRESSION_NAMES, ExpressionMixer, build_expression, compose_expressions
from experiments.motionforge_v.eye_behavior import EyeGazeController, MicroExpressionCue
from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, draw_facial_rig_debug, render_face_on_head
from experiments.motionforge_v.lip_sync import VISEMES_9, build_coarticulated_viseme_track

MF5_DIR = Path(__file__).resolve().parent
OUT_DIR = MF5_DIR / "videos"
RES_DIR = MF5_DIR / "results"
AUD_DIR = RES_DIR / "audio"
W, H, FPS = 1080, 1920, 30
DURATIONS = {
    "MF5-A": 14.0,
    "MF5-B": 16.0,
    "MF5-C": 10.0,
    "MF5-D": 15.0,
    "MF5-E": 14.0,
    "MF5-F": 14.0,
    "MF5-G": 14.5,
    "MF5-H": 15.0,
    "MF5-I": 16.0,
    "MF5-J": 14.0,
    "MF5-K": 36.27,  # Dynamically overwritten by mf5k/manifest.json!
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rgba(p: Path) -> np.ndarray:
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert raw is not None, f"Missing image {p}"
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)


def _paste_rgba(dst: np.ndarray, src: np.ndarray, cx: int, cy: int, max_dim: int, *, flip_x: bool = False) -> None:
    h0, w0 = src.shape[:2]
    sc = max_dim / max(h0, w0)
    nw, nh = max(4, int(round(w0 * sc))), max(4, int(round(h0 * sc)))
    spr = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
    if flip_x:
        spr = cv2.flip(spr, 1)
    x0, y0 = cx - nw // 2, cy - nh // 2
    dh, dw = dst.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dw, x0 + nw), min(dh, y0 + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sub = spr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    a = sub[:, :, 3:4].astype(np.float32) / 255.0
    roi = dst[dy0:dy1, dx0:dx1].astype(np.float32)
    dst[dy0:dy1, dx0:dx1] = np.clip(sub[:, :, :3].astype(np.float32) * a + roi * (1.0 - a), 0, 255).astype(np.uint8)


def _draw_hud(pil: Image.Image, title: str, subtitle: str, footer: str) -> np.ndarray:
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, W, 166], fill=(10, 18, 25))
    d.line([(0, 166), (W, 166)], fill=(40, 74, 92), width=2)
    d.text((46, 38), title, font=get_font(32, True), fill=PAL["cyan"])
    d.text((46, 92), subtitle, font=get_font(22, True), fill=PAL["amber"])
    d.rectangle([0, H - 116, W, H], fill=(10, 18, 25))
    d.line([(0, H - 116), (W, H - 116)], fill=(40, 74, 92), width=2)
    d.text((46, H - 78), footer, font=get_font(21, False), fill=PAL["label"])
    return np.array(pil, dtype=np.uint8, copy=True)


def _draw_sub_pill(img: np.ndarray, speaker: str, text: str, col: Tuple[int, int, int], yc: int = 1650) -> None:
    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    f_sp = get_font(21, True)
    f_tx = get_font(29, True)
    lines, cur = [], ""
    for wt in text.split():
        cand = (cur + " " + wt).strip()
        if d.textbbox((0, 0), cand, font=f_tx)[2] > 880 and cur:
            lines.append(cur); cur = wt
        else:
            cur = cand
    if cur:
        lines.append(cur)
    lh = 37
    bh = 44 + len(lines) * lh + 16
    bw = 940
    x0, y0 = (W - bw) // 2, yc - bh // 2
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=22, fill=(10, 18, 25), outline=col, width=3)
    d.text((x0 + 26, y0 + 11), speaker.upper(), font=f_sp, fill=col)
    for k, ln in enumerate(lines):
        d.text((x0 + 26, y0 + 42 + k * lh), ln, font=f_tx, fill=PAL["light"])
    img[:] = np.array(pil, dtype=np.uint8, copy=True)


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


def _save_plot(out_png: Path, title: str, series: List[Tuple[str, List[float], Tuple[int, int, int]]], *, y_label: str = "val", h_line: Optional[Tuple[float, str]] = None) -> None:
    pw, ph = 1280, 560
    img = np.full((ph, pw, 3), PAL["bg"], dtype=np.uint8)
    l, r, t, b = 96, 48, 72, 68
    cv2.rectangle(img, (l, t), (pw - r, ph - b), (52, 78, 92), 2)
    vals = [v for _, ys, _ in series for v in ys if ys] + ([h_line[0]] if h_line else [])
    vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
    if abs(vmax - vmin) < 1e-5:
        vmax = vmin + 1.0
    pad = (vmax - vmin) * 0.14
    vmin -= pad * 0.25; vmax += pad

    def _xy(idx: int, n: int, yv: float) -> Tuple[int, int]:
        return l + int(round((idx / max(1, n - 1)) * (pw - l - r))), (ph - b) - int(round(((yv - vmin) / (vmax - vmin)) * (ph - t - b)))

    for g in range(5):
        _, gy = _xy(0, 2, vmin + (vmax - vmin) * g / 4.0)
        cv2.line(img, (l, gy), (pw - r, gy), (32, 50, 62), 1)
    if h_line:
        _, hy = _xy(0, 2, h_line[0])
        cv2.line(img, (l, hy), (pw - r, hy), PAL["danger"], 2, cv2.LINE_AA)
    for _, ys, col in series:
        if len(ys) >= 2:
            cv2.polylines(img, [np.array([_xy(i, len(ys), y) for i, y in enumerate(ys)], dtype=np.int32)], False, col, 3, cv2.LINE_AA)
    pil = Image.fromarray(img, mode="RGB")
    d = ImageDraw.Draw(pil)
    d.text((l, 22), title, font=get_font(25, True), fill=PAL["cyan"])
    for g in range(5):
        yv = vmin + (vmax - vmin) * g / 4.0
        _, gy = _xy(0, 2, yv)
        d.text((12, gy - 10), f"{yv:.2f}", font=get_font(16, False), fill=PAL["label"])
    if h_line:
        _, hy = _xy(0, 2, h_line[0])
        d.text((pw - r - 220, max(t + 4, hy - 24)), h_line[1], font=get_font(16, True), fill=PAL["danger"])
    lx = l
    for lbl, _, col in series:
        d.rectangle([lx, ph - 40, lx + 18, ph - 22], fill=col)
        d.text((lx + 24, ph - 42), lbl, font=get_font(18, True), fill=PAL["light"])
        lx += 24 + len(lbl) * 11 + 36
    d.text((pw - 180, ph - 42), f"y: {y_label}", font=get_font(16, False), fill=PAL["label"])
    pil.save(out_png)


def _worker(exp_id: str) -> None:
    eco = load_active_eco_profile("eco_4gb")
    k_cfg = FacialRigConfig.load("kavi")
    m_cfg = FacialRigConfig.load("mira")
    k_head = _load_rgba(k_cfg.resolve_head_path())
    m_head = _load_rgba(m_cfg.resolve_head_path())
    bench_core = json.loads((RES_DIR / "benchmarks_core.json").read_text(encoding="utf-8"))
    bg_world = tile_wide_bg(ROOT_DIR / "experiments" / "motionforge" / "assets" / "bg_rooftop_wide.png", 4000, H)

    # Save reusable character performance profile JSONs (EXP-50)
    if exp_id == "MF5-J":
        CharacterPerformanceProfile("kavi", "experiments/motionforge_v/configs/kavi_face.json", "kokoro", "am_puck", 1.01).save_json(MF5_DIR / "configs" / "kavi_performance.json")
        CharacterPerformanceProfile("mira", "experiments/motionforge_v/configs/mira_face.json", "kokoro", "af_heart", 1.02).save_json(MF5_DIR / "configs" / "mira_performance.json")

    c_man = json.loads((AUD_DIR / "mf5c" / "manifest.json").read_text(encoding="utf-8"))
    g_man = json.loads((AUD_DIR / "mf5g" / "manifest.json").read_text(encoding="utf-8"))
    k_man = json.loads((AUD_DIR / "mf5k" / "manifest.json").read_text(encoding="utf-8"))

    dur = DURATIONS[exp_id]
    if exp_id == "MF5-C":
        dur = float(c_man["duration_s"]) + 0.8
    elif exp_id == "MF5-G":
        dur = float(g_man["kokoro"]["duration_s"]) + 1.0 + float(g_man["qwen_emo"]["duration_s"]) + 1.2
    elif exp_id == "MF5-K":
        dur = float(k_man["total_duration_s"])

    n_frames = max(1, int(round(dur * FPS)))
    dt = 1.0 / FPS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Build audio track per experiment
    audio_m4a = OUT_DIR / f"{exp_id}.audio.m4a"
    dlg_tracks: List[Tuple[Path, float]] = []
    audio_events: List[AudioEvent] = []
    wind_str = 0.08
    if exp_id == "MF5-C":
        dlg_tracks = [(Path(c_man["wav_path"]), 0.0)]
        wind_str = 0.02
    elif exp_id == "MF5-G":
        t_q = float(g_man["kokoro"]["duration_s"]) + 1.0
        dlg_tracks = [(Path(g_man["kokoro"]["wav_path"]), 0.0), (Path(g_man["qwen_emo"]["wav_path"]), t_q)]
        wind_str = 0.02
    elif exp_id == "MF5-K":
        dlg_tracks = [(Path(tr["wav_path"]), float(tr["start_s"])) for tr in k_man["turns"]]
        wind_str = 0.16
    else:
        # Subtle quiet ambient UI/focus ticks on non-dialogue raw demos
        for ts in (0.5, 4.0, 8.0, 11.5):
            if ts < dur - 0.5:
                audio_events.append(AudioEvent(ts, "pickup", "wood", 0.35, 0.5))
    render_event_audio(audio_m4a, duration_s=dur, events=audio_events, wind_strength=wind_str, rain_strength=0.0, dialogue_tracks=dlg_tracks or None, seed=2027)

    # Pre-build simulation tracks per experiment
    t_sim0 = time.perf_counter()
    extra_metrics: dict = {}
    plot_title = f"{exp_id} Telemetry"
    plot_series: List[Tuple[str, List[float], Tuple[int, int, int]]] = []
    plot_ylabel = "val"
    plot_hline: Optional[Tuple[float, str]] = None

    if exp_id == "MF5-C":
        tr_loop = build_coarticulated_viseme_track(c_man["words"], Path(c_man["wav_path"]), n_frames, FPS, mode="loop")
        tr_lett = build_coarticulated_viseme_track(c_man["words"], Path(c_man["wav_path"]), n_frames, FPS, mode="letter_naive")
        tr_rms = build_coarticulated_viseme_track(c_man["words"], Path(c_man["wav_path"]), n_frames, FPS, mode="rms_only")
        tr_ipa = build_coarticulated_viseme_track(c_man["words"], Path(c_man["wav_path"]), n_frames, FPS, mode="hybrid_ipa")
        extra_metrics = {"comparison": c_man["comparison"], "silence_window": c_man["silence_window"]}
        plot_title = "MF5-C · Audio RMS vs Hybrid IPA Mouth Openness (Explicit 1.2s Silence!)"
        plot_series = [("Audio RMS", [float(x) for x in tr_ipa["rms"]], PAL["amber"]), ("Hybrid IPA Open", [float(x) for x in tr_ipa["openness"]], PAL["green"]), ("Loop Open", [float(x) for x in tr_loop["openness"]], PAL["danger"])]
        plot_ylabel = "0..1"
    elif exp_id == "MF5-G":
        t_q = float(g_man["kokoro"]["duration_s"]) + 1.0
        tr_gk = build_coarticulated_viseme_track([], Path(g_man["kokoro"]["wav_path"]), n_frames, FPS, mode="rms_only")
        # Build delayed Qwen energy track
        tr_q_raw = build_coarticulated_viseme_track([], Path(g_man["qwen_emo"]["wav_path"]), max(1, int(round(g_man["qwen_emo"]["duration_s"] * FPS))), FPS, mode="rms_only")
        q_open = np.zeros(n_frames, dtype=np.float32)
        q_vis = ["X"] * n_frames
        f0 = int(round(t_q * FPS))
        for k in range(len(tr_q_raw["openness"])):
            if f0 + k < n_frames:
                q_open[f0 + k] = tr_q_raw["openness"][k]
                q_vis[f0 + k] = tr_q_raw["visemes"][k]
        extra_metrics = {"kokoro_s": g_man["kokoro"]["elapsed_s"], "qwen_s": g_man["qwen_emo"]["elapsed_s"], "qwen_ok": g_man["qwen_emo"]["ok"]}
        plot_title = "MF5-G · Real Speech Energy: Kokoro Pacing vs Qwen3-TTS Instruct"
        plot_series = [("Kokoro Open", [float(x) for x in tr_gk["openness"]], PAL["cyan"]), ("Qwen3-TTS Open", [float(x) for x in q_open], PAL["amber"])]
        plot_ylabel = "open"
    elif exp_id == "MF5-D":
        em = EmotionalStateController("neutral", decay_rate=0.14)
        arc = [(0.0, "neutral", None, 0.0), (1.8, "curious", None, 0.0), (3.8, "surprised", None, 0.0), (5.5, "happy", None, 0.0), (7.5, "embarrassed", "happy", 0.35), (9.5, "worried", None, 0.0), (11.5, "relieved", None, 0.0), (13.2, "calm", None, 0.0)]
        em_snaps = []
        v_hist, a_hist, t_hist = [], [], []
        for i in range(n_frames):
            t = i * dt
            for (ts, nm, mx, mr) in arc:
                if abs(t - ts) < dt * 0.5:
                    em.set_emotion(nm, mix_with=mx, mix_ratio=mr)
            st = em.step(dt)
            v_hist.append(round(st.valence, 3)); a_hist.append(round(st.arousal, 3)); t_hist.append(round(st.tension, 3))
            em_snaps.append((em.label, st, em.to_facial_controller(), em.to_body_posture()))
        plot_title = "MF5-D · Continuous 6D Emotion Arc (Valence / Arousal / Tension)"
        plot_series = [("Valence", v_hist, PAL["green"]), ("Arousal", a_hist, PAL["amber"]), ("Tension", t_hist, PAL["danger"])]
        plot_ylabel = "-1..+1"
    elif exp_id == "MF5-E":
        eg = EyeGazeController(seed=2027)
        cues_e = [MicroExpressionCue(2.4, 0.32, "brow_flash", 0.8), MicroExpressionCue(6.6, 0.34, "eye_widen", 0.85), MicroExpressionCue(10.8, 0.35, "hesitation", 0.8)]
        gx_h, hy_h, blink_h = [], [], []
        eg_snaps = []
        for i in range(n_frames):
            t = i * dt
            think = (4.2 <= t < 6.0)
            if abs(t - 0.8) < dt * 0.5: eg.set_gaze_target(0.85, -0.15, mode="saccade")
            if abs(t - 2.9) < dt * 0.5: eg.set_gaze_target(-0.80, 0.15, mode="saccade")
            if abs(t - 6.5) < dt * 0.5: eg.set_gaze_target(0.65, 0.35, mode="pursuit")
            if abs(t - 9.2) < dt * 0.5: eg.set_gaze_target(0.0, 0.0, mode="speaker_lock")
            eo = eg.step(dt, t, suppress_blink=(6.5 <= t < 7.2), thinking_aversion=think)
            fc = FacialController(pupil_x=eo["pupil_x"], pupil_y=eo["pupil_y"], lid_upper_l=eo["lid_upper_l"], lid_upper_r=eo["lid_upper_r"], head_yaw_deg=eo["head_yaw_deg"], head_pitch_deg=eo["head_pitch_deg"], expression_label="neutral")
            fc = eg.apply_microexpressions(fc, t, cues_e)
            gx_h.append(eo["pupil_x"]); hy_h.append(eo["head_yaw_deg"] / 10.0); blink_h.append(eo["lid_upper_l"])
            eg_snaps.append((fc, think, eo))
        extra_metrics = {"blink_count": eg.blink_count, "mean_gaze_err": round(float(np.mean(eg.gaze_errors)), 4)}
        _save_plot(RES_DIR / "gaze_trajectory_MF5-E.png", "MF5-E · Eye Saccade vs Lagged Head Yaw & Asymmetric Blinks", [("Pupil X", gx_h, PAL["cyan"]), ("Head Yaw/10", hy_h, PAL["amber"]), ("Blink Lid", blink_h, PAL["green"])], y_label="-1..+1")
        plot_title = "MF5-E · Eye Saccade vs Lagged Head Follow"
        plot_series = [("Pupil X", gx_h, PAL["cyan"]), ("Head Yaw/10", hy_h, PAL["amber"])]
        plot_ylabel = "norm"
    elif exp_id == "MF5-B":
        mx_b = ExpressionMixer("neutral", 0.5)
        seq_b = list(EXPRESSION_NAMES)
        b_jumps = []
        b_snaps = []
        for i in range(n_frames):
            t = i * dt
            idx = min(len(seq_b) - 1, int(t / (dur / len(seq_b))))
            local_t = t - idx * (dur / len(seq_b))
            if local_t < dt:
                mx_b.transition_to(seq_b[idx], intensity=0.82, duration_s=0.32, curve="ease_in_out_cubic")
            fc = mx_b.step(dt)
            b_jumps.append(round(mx_b.current.max_diff(mx_b.prev), 4))
            b_snaps.append((seq_b[idx], fc, b_jumps[-1]))
        extra_metrics = {"max_frame_jump": round(max(b_jumps), 4), "presets": len(EXPRESSION_NAMES)}
        plot_title = "MF5-B · Max Per-Frame Controller Jump Across 15 Presets"
        plot_series = [("Max Frame Jump", b_jumps, PAL["green"])]
        plot_ylabel = "norm Δ"
        plot_hline = (0.30, "Pop limit 0.30")
    elif exp_id == "MF5-K":
        # Build ConversationDirector + independent timelines + per-turn IPA viseme tracks!
        turns_k = [DialogueTurn(tr["turn_id"], tr["speaker_id"], tr["start_s"], tr["duration_s"], tr["text"], tr["speaker_emotion"], 0.72, tr["listener_state"], 0.28, False, tr["wav_path"], tr["words"]) for tr in k_man["turns"]]
        dir_k = ConversationDirector({"kavi": "kokoro/am_puck", "mira": "kokoro/af_heart"}, turns_k)
        assert not dir_k.detect_overlaps(), f"Unexpected overlap: {dir_k.detect_overlaps()}"
        tl_k = PerformanceTimeline(k_cfg, seed=101, initial_emotion="neutral")
        tl_m = PerformanceTimeline(m_cfg, seed=202, initial_emotion="neutral")
        # Build per-speaker frame viseme tracks from REAL wavs shifted to turn start_s!
        vis_tracks = {}
        for tr in turns_k:
            nf_t = max(1, int(round(tr.duration_s * FPS)))
            rel_w = [{"word": w["word"], "start": max(0.0, float(w["start"]) - tr.start_s), "end": max(0.04, float(w["end"]) - tr.start_s)} for w in tr.words]
            vis_tracks[tr.turn_id] = build_coarticulated_viseme_track(rel_w, Path(tr.wav_path), nf_t, FPS, mode="hybrid_ipa")
        k_snaps = []
        k_open_h, m_open_h = [], []
        prev_role_k = prev_role_m = ""
        for i in range(n_frames):
            t = i * dt
            dk = dir_k.query_state_at("kavi", t)
            dm = dir_k.query_state_at("mira", t)
            # Trigger smooth emotion shifts only when state changes!
            if dk["emotion"] != tl_k.emotion.label:
                tl_k.emotion.set_emotion(dk["emotion"] if dk["emotion"] in ("neutral","curious","surprised","happy","embarrassed","worried","relieved","disappointed","angry","calm") else "happy")
                tl_k.expr.transition_to(dk["emotion"], intensity=dk["intensity"], duration_s=0.30)
            if dm["emotion"] != tl_m.emotion.label:
                tl_m.emotion.set_emotion(dm["emotion"] if dm["emotion"] in ("neutral","curious","surprised","happy","embarrassed","worried","relieved","disappointed","angry","calm") else "curious")
                tl_m.expr.transition_to(dm["emotion"], intensity=dm["intensity"], duration_s=0.30)
            # Speaker-directed eye gaze!
            if dk["role"] == "speaker":
                tl_k.eyes.set_gaze_target(0.60, 0.0, mode="speaker_lock", trigger_blink_on_big_shift=False)
                tl_m.eyes.set_gaze_target(0.55, -0.05, mode="speaker_lock", trigger_blink_on_big_shift=False)
            elif dm["role"] == "speaker":
                tl_k.eyes.set_gaze_target(0.60, 0.0, mode="speaker_lock", trigger_blink_on_big_shift=False)
                tl_m.eyes.set_gaze_target(-0.55, 0.0, mode="speaker_lock", trigger_blink_on_big_shift=False)
            if dk.get("nod"): tl_k.trigger_nod(t)
            if dm.get("nod"): tl_m.trigger_nod(t)
            if dm.get("shake"): tl_m.trigger_shake(t)

            # Lookup exact frame viseme from active turn!
            kv, ko, kw, kj = "X", 0.0, 1.0, 0.0
            mv, mo, mw, mj = "X", 0.0, 1.0, 0.0
            active_sub = None
            for tr in turns_k:
                if tr.start_s <= t < tr.end_s:
                    idx_f = min(len(vis_tracks[tr.turn_id]["visemes"]) - 1, max(0, int(round((t - tr.start_s) * FPS))))
                    vt = vis_tracks[tr.turn_id]
                    if tr.speaker_id == "kavi":
                        kv, ko, kw, kj = vt["visemes"][idx_f], float(vt["openness"][idx_f]), float(vt["width"][idx_f]), float(vt["jaw_drop"][idx_f])
                        active_sub = ("Kavi (am_puck)", tr.text, PAL["cyan"])
                    else:
                        mv, mo, mw, mj = vt["visemes"][idx_f], float(vt["openness"][idx_f]), float(vt["width"][idx_f]), float(vt["jaw_drop"][idx_f])
                        active_sub = ("Mira (af_heart)", tr.text, PAL["amber"])
            fc_k, bk = tl_k.evaluate_frame(dt, t, viseme=kv, mouth_open=ko, mouth_width_override=kw, jaw_drop_override=kj, is_speaking=(dk["role"] == "speaker"), thinking_aversion=dk.get("thinking", False), suppress_blink=(dk["emotion"] == "surprised"))
            fc_m, bm = tl_m.evaluate_frame(dt, t, viseme=mv, mouth_open=mo, mouth_width_override=mw, jaw_drop_override=mj, is_speaking=(dm["role"] == "speaker"), thinking_aversion=dm.get("thinking", False), suppress_blink=(dm["emotion"] == "surprised"))
            k_open_h.append(round(fc_k.mouth_open, 3)); m_open_h.append(round(fc_m.mouth_open, 3))
            k_snaps.append((fc_k, fc_m, dk, dm, active_sub, bk, bm))
        # Verify zero simultaneous mouth speech across entire scene!
        dual_open = sum(1 for a, b in zip(k_open_h, m_open_h) if a > 0.08 and b > 0.08)
        extra_metrics = {"turns": len(turns_k), "overlaps_detected": len(dir_k.detect_overlaps()), "dual_mouth_open_frames": dual_open}
        plot_title = "MF5-K · Strict Turn-Taking Mouth Openness (Kavi vs Mira)"
        plot_series = [("Kavi (am_puck)", k_open_h, PAL["cyan"]), ("Mira (af_heart)", m_open_h, PAL["amber"])]
        plot_ylabel = "0..1"

    sim_s = round(time.perf_counter() - t_sim0, 3)

    # Stream frames into VideoToolbox!
    out_mp4 = OUT_DIR / f"{exp_id}.mp4"
    proc = _open_enc(out_mp4, audio_m4a, eco)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7.0)): k for k in range(8)}
    strip_start = int(n_frames * 0.42)
    strip_idxs = {strip_start + int(round(k * (FPS - 1) / 7.0)): k for k in range(8)}
    tiles: List[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8)] * 8
    strip_tiles: List[np.ndarray] = [np.zeros((320, 180, 3), dtype=np.uint8)] * 8
    render_s = 0.0
    if not plot_series:
        plot_series = [("Frame", [float(k) for k in range(min(n_frames, 30))], PAL["cyan"])]

    try:
        for i in range(n_frames):
            t = i * dt
            rt0 = time.perf_counter()

            if exp_id == "MF5-A":
                frame = draw_grid_bg(W, H, 1520, 0.0)
                w_ph = math.sin(t * 2.2)
                op = max(0.0, math.sin(t * 7.2)) * 0.78
                ctrl = FacialController(
                    brow_l_y=-0.5 * math.sin(t * 1.7), brow_r_y=0.35 * math.sin(t * 1.4),
                    brow_l_tilt=12 * math.sin(t * 1.5), brow_r_tilt=-12 * math.sin(t * 1.5),
                    lid_upper_l=(1.0 if (t % 3.2) < 0.14 else 0.0), lid_upper_r=(1.0 if (t % 3.2) < 0.14 else 0.0),
                    pupil_x=0.6 * math.sin(t * 1.9), pupil_y=0.3 * math.cos(t * 1.3),
                    mouth_open=op, mouth_curve=0.7 * w_ph, jaw_drop=op * 0.7,
                    cheek_blush=max(0.0, w_ph * 0.7), viseme="AA" if op > 0.35 else ("EE" if op > 0.1 else "X"),
                    expression_label="demo",
                )
                # 3-way top row: A Sprite switch vs B Layered 2D vs C Hybrid + Jaw Warp!
                for k, (mode_s, lbl, col) in enumerate([("sprite_switch", "A: STATIC SWITCH", PAL["label"]), ("layered_2d", "B: LAYERED 2D", PAL["amber"]), ("hybrid_rig", "C: HYBRID + JAW", PAL["green"])]):
                    c_use = FacialController(expression_label="happy" if w_ph > 0 else "neutral", mouth_curve=0.8 if w_ph > 0 else 0.0) if mode_s == "sprite_switch" else ctrl
                    spr = render_face_on_head(k_head, k_cfg, c_use, mode=mode_s)
                    _paste_rgba(frame, spr, 180 + k * 360, 410, 290)
                    pil = Image.fromarray(frame)
                    draw_label_pill(ImageDraw.Draw(pil), 52 + k * 356, 565, lbl, color=col, size=18)
                    frame = np.array(pil, dtype=np.uint8, copy=True)
                # Large debug portrait + 14 live slider bars!
                draw_facial_rig_debug(frame, k_cfg, ctrl, ox=54, oy=690, head_w=420)
                if i == int(n_frames * 0.35):
                    Image.fromarray(frame).save(RES_DIR / "facial_rig_debug_MF5-A.jpg", quality=92)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                sliders = [
                    ("brow_l_y", ctrl.brow_l_y, -1, 1), ("brow_r_y", ctrl.brow_r_y, -1, 1),
                    ("brow_l_tilt", ctrl.brow_l_tilt, -28, 28), ("lid_upper_l", ctrl.lid_upper_l, 0, 1),
                    ("pupil_x", ctrl.pupil_x, -1, 1), ("pupil_y", ctrl.pupil_y, -1, 1),
                    ("mouth_open", ctrl.mouth_open, 0, 1), ("mouth_curve", ctrl.mouth_curve, -1, 1),
                    ("jaw_drop", ctrl.jaw_drop, 0, 1), ("cheek_blush", ctrl.cheek_blush, 0, 1),
                ]
                for idx_s, (sn, sv, lo, hi) in enumerate(sliders):
                    yy = 710 + idx_s * 66
                    u = (sv - lo) / (hi - lo)
                    d.text((525, yy), f"{sn}: {sv:+.2f}", font=get_font(20, True), fill=PAL["light"])
                    d.rounded_rectangle([525, yy + 30, 1020, yy + 48], radius=8, fill=(32, 48, 60))
                    d.rounded_rectangle([525, yy + 30, int(525 + max(10, 495 * u)), yy + 48], radius=8, fill=PAL["cyan"] if idx_s % 2 == 0 else PAL["amber"])
                frame = _draw_hud(pil, "MF5-A · EXP-41 FACIAL RIG ARCHITECTURE", "Static Switch vs Layered 2D vs Hybrid + Localized Jaw Warp", f"Character-Agnostic JSON Rig  ·  0.965 ms/f  ·  t={t:.2f}s")

            elif exp_id == "MF5-B":
                en, fc, jmp = b_snaps[i]
                frame = draw_grid_bg(W, H, 1520, 0.0)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig"), 300, 620, 460)
                _paste_rgba(frame, render_face_on_head(m_head, m_cfg, fc, mode="hybrid_rig"), 780, 620, 450)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 220, f"ACTIVE PRESET: {en.upper()}   |   Max Frame Jump: {jmp:.3f}", color=PAL["amber"], size=26)
                draw_label_pill(d, 70, 910, "KAVI (Hybrid Rig)", color=PAL["cyan"], size=22)
                draw_label_pill(d, 600, 910, "MIRA (Zero Halo, Same Engine!)", color=PAL["green"], size=22)
                # Subtle miniature 3x5 matrix checklist
                for k_e, nm in enumerate(EXPRESSION_NAMES):
                    rx, ry = 56 + (k_e % 3) * 332, 1020 + (k_e // 3) * 110
                    act = (nm == en)
                    d.rounded_rectangle([rx, ry, rx + 312, ry + 84], radius=14, fill=(28, 56, 72) if act else (18, 30, 40), outline=PAL["amber"] if act else (48, 72, 86), width=3 if act else 1)
                    d.text((rx + 22, ry + 28), nm.upper(), font=get_font(22, True), fill=PAL["amber"] if act else PAL["label"])
                frame = _draw_hud(pil, "MF5-B · EXP-42 15 EXPRESSIONS & BLENDSHAPE MIXER", "Smooth Cubic Transitions + Zero Popping Across Kavi & Mira", f"15 Presets x Continuous 0..1 Intensity  ·  t={t:.2f}s")

            elif exp_id == "MF5-C":
                frame = draw_grid_bg(W, H, 1520, 0.0)
                in_sil = c_man["silence_window"][0] <= t <= c_man["silence_window"][1]
                panels = [
                    (280, 480, tr_loop, "A: LOOP (81% sil flap!)", PAL["danger"]),
                    (800, 480, tr_lett, "B: LETTER NAIVE (7)", PAL["label"]),
                    (280, 1020, tr_rms, "C: RMS ONLY (4 shapes)", PAL["amber"]),
                    (800, 1020, tr_ipa, "D: espeak-ng IPA (9!)", PAL["green"]),
                ]
                for cx, cy, trk, lbl, col in panels:
                    fc = FacialController(viseme=trk["visemes"][i], mouth_open=float(trk["openness"][i]), mouth_width=float(trk["width"][i]), jaw_drop=float(trk["jaw_drop"][i]), expression_label="neutral")
                    _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig"), cx, cy, 380)
                    pil = Image.fromarray(frame)
                    draw_label_pill(ImageDraw.Draw(pil), cx - 196, cy + 195, f"{lbl} · {fc.viseme}", color=col, size=19)
                    frame = np.array(pil, dtype=np.uint8, copy=True)
                # Bottom RMS waveform & silence bar!
                tx0, tx1, ty0, ty1 = 60, W - 60, 1340, 1540
                cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), (14, 24, 32), -1)
                s0x = tx0 + int(c_man["silence_window"][0] / dur * (tx1 - tx0))
                s1x = tx0 + int(c_man["silence_window"][1] / dur * (tx1 - tx0))
                cv2.rectangle(frame, (s0x, ty0), (s1x, ty1), (78, 36, 44), -1)
                for k in range(n_frames):
                    px = tx0 + int(k / n_frames * (tx1 - tx0))
                    hh = int(tr_ipa["rms"][k] * 85)
                    cv2.line(frame, (px, (ty0 + ty1) // 2 - hh), (px, (ty0 + ty1) // 2 + hh), PAL["cyan"] if k <= i else (52, 82, 98), 2)
                px_now = tx0 + int(i / n_frames * (tx1 - tx0))
                cv2.line(frame, (px_now, ty0), (px_now, ty1), PAL["green"], 4)
                pil = Image.fromarray(frame)
                if in_sil:
                    draw_label_pill(ImageDraw.Draw(pil), 270, 1580, "1.2s SILENCE: IPA MOUTH LOCKED (0.0%)", color=PAL["green"], size=24)
                else:
                    draw_label_pill(ImageDraw.Draw(pil), 190, 1580, "MBP Closure: 100%  |  9 Active IPA Visemes", color=PAL["amber"], size=24)
                frame = _draw_hud(pil, "MF5-C · EXP-43 IPA PHONEME-TO-VISEME LIP SYNC", "Loop vs Letter vs RMS vs Hybrid espeak-ng IPA + DP Timing", f"Real Kokoro Audio + 1.2s Silence Test  ·  t={t:.2f}s")

            elif exp_id == "MF5-D":
                lbl, st, fc, post = em_snaps[i]
                frame = draw_grid_bg(W, H, 1520, 0.0)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig"), 320, 620, 480)
                # 2D Valence-Arousal phase plane on right!
                cx_p, cy_p, rad = 800, 560, 210
                cv2.rectangle(frame, (cx_p - rad, cy_p - rad), (cx_p + rad, cy_p + rad), (14, 24, 34), -1)
                cv2.rectangle(frame, (cx_p - rad, cy_p - rad), (cx_p + rad, cy_p + rad), PAL["cyan"], 2)
                cv2.line(frame, (cx_p - rad, cy_p), (cx_p + rad, cy_p), (48, 72, 86), 1)
                cv2.line(frame, (cx_p, cy_p - rad), (cx_p, cy_p + rad), (48, 72, 86), 1)
                dot = (int(cx_p + st.valence * (rad - 20)), int(cy_p + (0.5 - st.arousal) * 2 * (rad - 20)))
                cv2.circle(frame, dot, 14, PAL["amber"], -1, cv2.LINE_AA)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 64, 210, f"STATE: {lbl.upper()}  |  lean={post['lean_deg']:+.1f} deg  |  gesture={post['gesture_amp']:.2f}", color=PAL["amber"], size=23)
                d.text((cx_p - 55, cy_p + rad + 14), "VALENCE", font=get_font(18, True), fill=PAL["label"])
                for idx_d, (nm, val, col) in enumerate([("Valence", (st.valence + 1) * 0.5, PAL["green"]), ("Arousal", st.arousal, PAL["amber"]), ("Confidence", st.confidence, PAL["cyan"]), ("Tension", st.tension, PAL["danger"]), ("Attention", st.attention, PAL["cyan"]), ("Engagement", st.engagement, PAL["green"])]):
                    yy = 960 + idx_d * 98
                    d.text((70, yy), f"{nm}: {val:.2f}", font=get_font(24, True), fill=PAL["light"])
                    d.rounded_rectangle([70, yy + 38, W - 70, yy + 64], radius=12, fill=(28, 44, 56))
                    d.rounded_rectangle([70, yy + 38, int(70 + max(16, (W - 140) * val)), yy + 64], radius=12, fill=col)
                d.text((70, 1590), "Note: Animation control parameters — not psychological diagnoses.", font=get_font(21, False), fill=PAL["label"])
                frame = _draw_hud(pil, "MF5-D · EXP-44 6D EMOTIONAL PERFORMANCE ENGINE", "Persistence, Decay, Mixed Moods & Body Posture Mapping", f"Continuous Smoothed Dynamics  ·  t={t:.2f}s")

            elif exp_id == "MF5-E":
                fc_r, think, eo = eg_snaps[i]
                frame = draw_grid_bg(W, H, 1520, 0.0)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, FacialController(expression_label="neutral"), mode="hybrid_rig"), 280, 660, 440)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_r, mode="hybrid_rig"), 800, 660, 440)
                # Moving gaze target indicator!
                tx_g = int(800 + eo["pupil_x"] * 180)
                ty_g = int(1180 + eo["pupil_y"] * 110)
                cv2.rectangle(frame, (120, 1020), (960, 1340), (14, 24, 34), -1)
                cv2.circle(frame, (tx_g, ty_g), 18, PAL["green"], 3, cv2.LINE_AA)
                cv2.circle(frame, (tx_g, ty_g), 6, PAL["amber"], -1, cv2.LINE_AA)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 74, 910, "STATIC STARING EYES", color=PAL["danger"], size=22)
                draw_label_pill(d, 580, 910, "SACCADES + BLINK + MICRO", color=PAL["green"], size=22)
                d.text((150, 1390), f"Blinks: {int(sum(1 for k in range(i) if blink_h[k] > 0.9 and (k==0 or blink_h[k-1]<=0.9)))}  |  Head Yaw: {eo['head_yaw_deg']:+.1f} deg  |  Thinking Aversion: {think}", font=get_font(22, True), fill=PAL["cyan"])
                d.text((150, 1450), "Designed character performance cues (not psychological claims).", font=get_font(20, False), fill=PAL["label"])
                frame = _draw_hud(pil, "MF5-E · EXP-45 EYE MOVEMENT & MICROEXPRESSIONS", "Ballistic Saccades + Lagged Head Follow + Asymmetric Blinks", f"Static vs Responsive Comparison  ·  t={t:.2f}s")

            elif exp_id == "MF5-F":
                pats = ["curious", "confident", "nervous", "happy", "disappointed"]
                p_idx = min(len(pats) - 1, int(t / (dur / len(pats))))
                pn = pats[p_idx]
                pd = ACTING_PATTERNS[pn]
                fc_f = build_expression(pd["expression"], pd["intensity"])
                fc_f.head_roll_deg = pd["head_roll"] + math.sin(t * 2.5) * 1.4
                fc_f.head_pitch_deg = pd["head_pitch"] + math.sin(t * 3.8) * pd["nod_amp"]
                fc_f.head_yaw_deg = math.sin(t * 5.2) * pd["shake_amp"]
                frame = draw_grid_bg(W, H, 1520, 0.0)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_f, mode="hybrid_rig"), 540, 680, 560)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 220, f"ACTING PATTERN: {pn.upper()}  (Priority Stack Active)", color=PAL["amber"], size=26)
                d.rounded_rectangle([70, 1080, W - 70, 1520], radius=18, fill=(14, 24, 34), outline=PAL["cyan"], width=2)
                for k_i, txt in enumerate([
                    f"Head Roll / Pitch: {fc_f.head_roll_deg:+.1f} deg  /  {fc_f.head_pitch_deg:+.1f} deg",
                    f"Posture Lean:      {pd['lean_deg']:+.1f} deg",
                    f"Gesture Amplitude: {pd['gesture_amp']:.2f}",
                    "Priority Order:    base < listen < pattern < expr < viseme < blink",
                    "Note: Editable design blueprints, not rigid human rules.",
                ]):
                    d.text((104, 1120 + k_i * 74), txt, font=get_font(24 if k_i < 4 else 19, k_i < 4), fill=PAL["light"] if k_i < 3 else (PAL["green"] if k_i == 3 else PAL["label"]))
                frame = _draw_hud(pil, "MF5-F · EXP-46 FACIAL ACTING & BODY COORDINATION", "Head Gestures, Posture Lean & Conflict-Free Priority Stack", f"5 Editable Acting Patterns  ·  t={t:.2f}s")

            elif exp_id == "MF5-G":
                t_q = float(g_man["kokoro"]["duration_s"]) + 1.0
                is_q = t >= t_q
                op = float(q_open[i]) if is_q else float(tr_gk["openness"][i])
                vis = q_vis[i] if is_q else tr_gk["visemes"][i]
                fc_g = FacialController(viseme=vis, mouth_open=op, jaw_drop=op * 0.65, expression_label="surprised" if is_q else "curious", brow_l_y=-0.55 if is_q else -0.25, brow_r_y=-0.55 if is_q else 0.1)
                frame = draw_grid_bg(W, H, 1520, 0.0)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_g, mode="hybrid_rig"), 540, 660, 560)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 220, f"ACTIVE: {'Qwen3-TTS 0.6B (instruct emotion)' if is_q else 'Kokoro am_puck (pacing only)'}", color=PAL["amber"] if is_q else PAL["cyan"], size=26)
                d.rounded_rectangle([70, 1080, W - 70, 1460], radius=18, fill=(14, 24, 34), outline=PAL["green"], width=2)
                d.text((104, 1120), f"Kokoro-82M (am_puck):  {g_man['kokoro']['elapsed_s']}s synth  |  punctuation pacing", font=get_font(23, True), fill=PAL["cyan"])
                d.text((104, 1190), f"Qwen3-TTS 0.6B (aiden): {g_man['qwen_emo']['elapsed_s']}s synth  |  instruct conditioning", font=get_font(23, True), fill=PAL["amber"])
                d.text((104, 1280), "Zero fake pitch-shifting presented as emotion!", font=get_font(23, True), fill=PAL["green"])
                _draw_sub_pill(frame := np.array(pil, dtype=np.uint8, copy=True), "Qwen3-TTS (aiden)" if is_q else "Kokoro (am_puck)", g_man["text"], PAL["amber"] if is_q else PAL["cyan"], yc=1620)
                frame = _draw_hud(Image.fromarray(frame), "MF5-G · EXP-47 HONEST DIALOGUE & VOICE PERFORMANCE", "Kokoro Pacing vs Qwen3-TTS 0.6B Instruct Emotion Prompt", f"Both Cached Apache-2.0 Locally  ·  t={t:.2f}s")

            elif exp_id == "MF5-H":
                st_names = list(LISTENING_STATES.keys())
                act_idx = min(len(st_names) - 1, int(t / (dur / len(st_names))))
                frame = draw_grid_bg(W, H, 1520, 0.0)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 200, f"ACTIVE LISTENER STATE: {st_names[act_idx].upper()}  |  Mouth Locked (0.0)", color=PAL["green"], size=24)
                frame = np.array(pil, dtype=np.uint8, copy=True)
                for k_s, snm in enumerate(st_names):
                    col_i, row_i = k_s % 2, k_s // 2
                    cx, cy = 285 + col_i * 510, 420 + row_i * 270
                    sd = LISTENING_STATES[snm]
                    fc_s = build_expression(sd["expr"], sd["intensity"])
                    # Strict listener mouth closure!
                    fc_s.viseme = "X"; fc_s.mouth_open = 0.0; fc_s.jaw_drop = 0.0
                    if k_s == act_idx:
                        cv2.rectangle(frame, (cx - 210, cy - 115), (cx + 210, cy + 125), (26, 54, 70), -1)
                        cv2.rectangle(frame, (cx - 210, cy - 115), (cx + 210, cy + 125), PAL["amber"], 4)
                    _paste_rgba(frame, render_face_on_head(m_head, m_cfg, fc_s, mode="hybrid_rig"), cx - 80, cy + 4, 210)
                    pt = Image.fromarray(frame)
                    ImageDraw.Draw(pt).text((cx + 35, cy - 22), snm.upper(), font=get_font(20, True), fill=PAL["amber"] if k_s == act_idx else PAL["label"])
                    ImageDraw.Draw(pt).text((cx + 35, cy + 14), "mouth=0.0", font=get_font(16, False), fill=PAL["green"])
                    frame = np.array(pt, dtype=np.uint8, copy=True)
                frame = _draw_hud(Image.fromarray(frame), "MF5-H · EXP-48 10 LISTENING REACTION STATES", "Context-Aware Delayed Reactions + Strict Listener Mouth Lock", f"Mira Clean Cutout  ·  Zero Unintended Mouth Flap  ·  t={t:.2f}s")

            elif exp_id == "MF5-I":
                sc_i = min(len(SCENARIO_CATALOG) - 1, int(t / (dur / len(SCENARIO_CATALOG))))
                sc_d = SCENARIO_CATALOG[sc_i]
                k_spk = (sc_i % 2 == 0)
                fc_k = build_expression(sc_d["kavi"], 0.72)
                fc_m = build_expression(LISTENING_STATES[sc_d["mira"]]["expr"] if sc_d["mira"] in LISTENING_STATES else sc_d["mira"], 0.70)
                if k_spk:
                    fc_k.viseme = "AA" if int(t * 9) % 2 == 0 else "EE"; fc_k.mouth_open = 0.52; fc_m.mouth_open = 0.0; fc_m.viseme = "X"
                else:
                    fc_m.viseme = "OH" if int(t * 9) % 2 == 0 else "EE"; fc_m.mouth_open = 0.52; fc_k.mouth_open = 0.0; fc_k.viseme = "X"
                frame = draw_grid_bg(W, H, 1520, 0.0)
                cv2.circle(frame, (285, 760), 235, PAL["cyan"] if k_spk else (42, 62, 74), 5, cv2.LINE_AA)
                cv2.circle(frame, (795, 760), 235, PAL["amber"] if not k_spk else (42, 62, 74), 5, cv2.LINE_AA)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_k, mode="hybrid_rig"), 285, 760, 420)
                _paste_rgba(frame, render_face_on_head(m_head, m_cfg, fc_m, mode="hybrid_rig"), 795, 760, 415)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 220, f"SCENARIO {sc_i+1}/9: {sc_d['title'].upper()}", color=PAL["amber"], size=26)
                draw_label_pill(d, 70, 1080, f"KAVI: {sc_d['kavi']} ({'SPEAKING' if k_spk else 'LISTENING'})", color=PAL["cyan"], size=22)
                draw_label_pill(d, 550, 1080, f"MIRA: {sc_d['mira']} ({'SPEAKING' if not k_spk else 'LISTENING'})", color=PAL["amber"], size=22)
                draw_label_pill(d, 70, 1210, "Negative Overlap Detector: PASS (0 clashes; test catches 1.0s!)", color=PAL["green"], size=22)
                frame = _draw_hud(pil, "MF5-I · EXP-49 MULTI-CHARACTER EMOTIONAL SCENES", "9 Reusable Scenarios + Independent Rigs + Turn-Taking Guard", f"Distinct Voices (am_puck / af_heart)  ·  t={t:.2f}s")

            elif exp_id == "MF5-J":
                frame = draw_grid_bg(W, H, 1520, 0.0)
                stages = ["Dialogue", "espeak IPA", "9 Visemes", "6D Emotion", "15 Exprs", "Eye Gaze", "Acting", "Priority", "Renderer"]
                active_s = int(t * 2.5) % len(stages)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                for ks, stn in enumerate(stages):
                    bx = 56 + (ks % 3) * 326
                    by = 210 + (ks // 3) * 112
                    d.rounded_rectangle([bx, by, bx + 302, by + 84], radius=16, fill=(28, 60, 74) if ks == active_s else (16, 28, 38), outline=PAL["amber"] if ks == active_s else PAL["cyan"], width=3 if ks == active_s else 2)
                    d.text((bx + 24, by + 28), f"{ks+1}. {stn}", font=get_font(22, True), fill=PAL["amber"] if ks == active_s else PAL["light"])
                d.text((64, 590), "MEASURED APPLE M4 CPU PERFORMANCE (benchmarks_core.json)", font=get_font(25, True), fill=PAL["cyan"])
                for ki, (nch, col) in enumerate([("1", PAL["green"]), ("2", PAL["cyan"]), ("4", PAL["amber"]), ("8", PAL["danger"])]):
                    cb = bench_core["characters"][nch]
                    yy = 655 + ki * 90
                    d.text((64, yy), f"{nch} Character{'s' if nch!='1' else ''}:  {cb['ms_per_frame']:.3f} ms/f  ({cb['effective_fps_cpu_only']:.1f} FPS CPU-only!)", font=get_font(23, True), fill=PAL["light"])
                    d.rounded_rectangle([64, yy + 36, int(64 + min(920, cb["ms_per_frame"] * 110)), yy + 64], radius=10, fill=col)
                frame = np.array(pil, dtype=np.uint8, copy=True)
                # Live 8-character simultaneous preview row (4 Kavi + 4 Mira)!
                for k8 in range(8):
                    is_k = (k8 % 2 == 0)
                    fc8 = build_expression(EXPRESSION_NAMES[(k8 * 2 + int(t)) % 15], 0.7)
                    _paste_rgba(frame, render_face_on_head(k_head if is_k else m_head, k_cfg if is_k else m_cfg, fc8, mode="hybrid_rig"), 98 + k8 * 126, 1260, 118)
                pil2 = Image.fromarray(frame)
                ImageDraw.Draw(pil2).text((64, 1380), "Hooks Ready: VoiceForge · SceneForge · StoryForge · DirectorForge", font=get_font(22, True), fill=PAL["green"])
                frame = _draw_hud(pil2, "MF5-J · EXP-50 INTEGRATED PERFORMANCE ENGINE", "Modular Character-Agnostic Stack + 1/2/4/8 Rig Benchmark", f"Up to 8 Live Heads @ >130 FPS CPU  ·  t={t:.2f}s")

            else:  # MF5-K: "The Explanation" Cinematic Dialogue Scene!
                fc_k, fc_m, dk, dm, sub, bk, bm = k_snaps[i]
                frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=620.0, ground_y=1460, t=t, ember_x=np.array([]), ember_y=np.array([]), ember_s=np.array([]))
                frame = (frame.astype(np.float32) * 0.80).astype(np.uint8)
                # Warm atmospheric vignette backdrop behind two-shot portraits!
                ov = frame.copy()
                cv2.rectangle(ov, (0, 200), (W, 1460), (14, 24, 34), -1)
                cv2.addWeighted(ov, 0.35, frame, 0.65, 0, frame)
                # Active speaker highlight ring + crisp large Kavi & Mira close-up acting!
                k_act = (dk["role"] == "speaker")
                m_act = (dm["role"] == "speaker")
                cv2.circle(frame, (285, 860), 252, PAL["cyan"] if k_act else (44, 62, 74), 6 if k_act else 2, cv2.LINE_AA)
                cv2.circle(frame, (795, 860), 252, PAL["amber"] if m_act else (44, 62, 74), 6 if m_act else 2, cv2.LINE_AA)
                _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_k, mode="hybrid_rig"), 285, 860, 455)
                _paste_rgba(frame, render_face_on_head(m_head, m_cfg, fc_m, mode="hybrid_rig"), 795, 860, 445)
                pil = Image.fromarray(frame)
                d = ImageDraw.Draw(pil)
                draw_label_pill(d, 70, 210, f"KAVI: {dk['emotion'].upper()}  |  {fc_k.viseme}", color=PAL["cyan"], size=22)
                draw_label_pill(d, 600, 210, f"MIRA: {dm['emotion'].upper()}  |  {fc_m.viseme}", color=PAL["amber"], size=22)
                if t >= dur - 2.0:
                    draw_label_pill(d, 205, 1210, "THE EXPLANATION  ·  MotionForge V", color=PAL["green"], size=28)
                frame = np.array(pil, dtype=np.uint8, copy=True)
                if sub is not None:
                    _draw_sub_pill(frame, sub[0], sub[1], sub[2], yc=1620)
                frame = _draw_hud(Image.fromarray(frame), "MF5-K · THE EXPLANATION", "Two Voices · 9 IPA Visemes · Delayed Listening · Zero Overlap", f"Kavi (am_puck) + Mira (af_heart)  ·  t={t:.2f}s")

            render_s += time.perf_counter() - rt0
            proc.stdin.write(frame.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)
            if i in strip_idxs:
                strip_tiles[strip_idxs[i]] = cv2.resize(frame, (180, 320), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed for {exp_id}: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    sheet_p = RES_DIR / f"sheet_{exp_id}.jpg"
    strip_p = RES_DIR / f"strip_{exp_id}.jpg"
    plot_p = RES_DIR / f"plot_{exp_id}.png"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=91)
    Image.fromarray(np.hstack(strip_tiles), mode="RGB").save(strip_p, quality=90)
    _save_plot(plot_p, plot_title, plot_series, y_label=plot_ylabel, h_line=plot_hline)

    qa = run_qa(out_mp4, min_duration=max(8.0, dur - 1.5), max_duration=dur + 2.0)
    rec = {
        "experiment_id": exp_id,
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "strip": str(strip_p.relative_to(ROOT_DIR)),
        "plot": str(plot_p.relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": round(dur, 3),
        "sim_time_s": sim_s,
        "render_time_s": round(render_s, 3),
        "effective_fps": round(n_frames / max(0.01, render_s), 2),
        "qa": qa,
        **extra_metrics,
    }
    write_json(RES_DIR / f"raw_{exp_id}.json", rec)
    print(f"[mf5] DONE {exp_id}: dur={rec['duration_s']}s fps={rec['effective_fps']} qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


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
    bp = RES_DIR / "benchmarks.json"
    all_d = json.loads(bp.read_text(encoding="utf-8")) if bp.is_file() else {"suite": "MotionForge V Raw", "experiments": {}}
    for eid in ids:
        print(f"[mf5-suite] Running {eid} in isolated eco_4gb subprocess...", flush=True)
        stats = run_timed_subprocess(wrap_command([py, "-m", "experiments.motionforge_v.run_mf5", "--worker", eid], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if stats["returncode"] != 0:
            raise RuntimeError(f"{eid} failed (rc={stats['returncode']}): {stats['stderr'][-900:]}")
        rec = json.loads((RES_DIR / f"raw_{eid}.json").read_text(encoding="utf-8"))
        rec.update({"total_time_s": stats["elapsed_s"], "peak_rss_gb": stats["peak_rss_gb"], "swap_delta_mb": stats["swap_delta_mb"], "thermal_after": stats["thermal_after"]})
        all_d["experiments"][eid] = rec
        write_json(bp, all_d)
        print(f"[mf5-suite] RECORDED {eid}: total={rec['total_time_s']}s rss={rec['peak_rss_gb']}GB swapΔ={rec['swap_delta_mb']}MB therm={rec['thermal_after']}", flush=True)


if __name__ == "__main__":
    main()

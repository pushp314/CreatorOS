"""Project AnimeForge Genesis — Scene, Video A (Raw Engineering), & Video B (10-Q EDU) Builder.

Commands:
  .venv-core/bin/python -m experiments.animeforge_genesis.build_media --narrate
  .venv-mflux/bin/python -m experiments.animeforge_genesis.build_media --render-raw
  .venv-mflux/bin/python -m experiments.animeforge_genesis.build_media --render-edu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from experiments.motionforge.metrics import write_json

AG_DIR = Path(__file__).resolve().parent
VID_DIR = AG_DIR / "videos"
RES_DIR = AG_DIR / "results"
AUD_DIR = AG_DIR / "audio"
EDU_DIR = AG_DIR / "edu"
W, H, FPS = 1080, 1920, 30

# Original 10-question Constitution educational script (standalone, beginner-friendly, honest!)
EDU_SEGMENTS = [
    {"id": "s1", "q": "Q1/Q3 · What & Problem", "text": "We built AnimeForge Genesis to stop CreatorOS from inventing walking from scratch and to fix foot sliding, floor sinking, stiff arms, and abrupt stops.", "pause_after": 0.16},
    {"id": "s2", "q": "Q2 · Why Necessary", "text": "Good anime needs consistent motion across dozens of shots. Fixing one video by hand never scales unless successful improvements are saved permanently.", "pause_after": 0.16},
    {"id": "s3", "q": "Q4 · How It Works", "text": "Instead of training a giant neural video model, we pair an un-clamped kinematic critic with a bounded loop: generate, evaluate, fix one defect, compare, and keep only real wins.", "pause_after": 0.16},
    {"id": "s4", "q": "Q5 · How Implemented", "text": "We added AnimeForge schemas, a character-agnostic walk engine, a skill library, and a SQLite LearnForge database that logs every parameter, defect, and decision.", "pause_after": 0.16},
    {"id": "s5", "q": "Q6 · Tests Run", "text": "We ran ten controlled iterations from an open-loop baseline, added a deliberately bad bounce test, then tested the winner untouched on a taller rig named Taro, three speeds, and a rainy SceneForge alley.", "pause_after": 0.16},
    {"id": "s6", "q": "Q7 · Actual Results", "text": "Automated motion score rose from twelve point two to ninety-five point zero. Foot sliding dropped from eleven point nine to zero point zero pixels per frame, ground penetration hit zero, and stop snap fell from one hundred three to one point two pixels.", "pause_after": 0.16},
    {"id": "s7", "q": "Q8 · What Failed", "text": "Iteration six hurt slightly and was rejected. Iteration nine, our bad-bounce control, crashed to seventy-three and was rejected. At brisk speed, a mild knee velocity warning still appears.", "pause_after": 0.16},
    {"id": "s8", "q": "Q9 · What We Learned", "text": "Parameter tuning is not neural network training, yet it delivers huge reproducible gains when paired with world-space foot locks, sole-pivot math, and strict regression rejection.", "pause_after": 0.16},
    {"id": "s9", "q": "Q10 · What Next", "text": "Next come human playback ratings for future preference learning, running, jumping, sword drawing, and multi-view character rigs.", "pause_after": 0.22},
]

SCENE_LINE = "Wait... this signal isn't coming from the tower. It's from below."


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_rain_beacon_sfx(out_wav: Path, dur_s: float, *, beacon_t: float = 9.0, sr: int = AUDIO_SAMPLE_RATE) -> None:
    """100% original NumPy stereo rain ambience + subtle footsteps + beacon ping SFX."""
    import soundfile as sf

    n = int(round(dur_s * sr))
    rng = np.random.default_rng(707)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Soft filtered rain noise bed
    white_l = rng.normal(0.0, 0.04, n).astype(np.float32)
    white_r = rng.normal(0.0, 0.04, n).astype(np.float32)
    kern = np.ones(18, dtype=np.float32) / 18.0
    l = np.convolve(white_l, kern, mode="same")
    r = np.convolve(white_r, kern, mode="same")
    # Subtle soft puddle footsteps during Kavi's walk (1.8..6.2s)
    for st in np.arange(2.0, 6.2, 0.56):
        idx = int(st * sr)
        ln = min(int(0.09 * sr), n - idx)
        if ln > 0:
            lt = np.arange(ln, dtype=np.float32) / float(sr)
            th = (np.sin(2.0 * math.pi * 115.0 * lt) * 0.09 + rng.normal(0.0, 0.02, ln)) * np.exp(-lt * 34.0)
            l[idx : idx + ln] += th
            r[idx : idx + ln] += th * 0.92
    # Transceiver beacon pulses near reveal
    for bt in (beacon_t, beacon_t + 1.15, beacon_t + 2.3):
        idx = int(bt * sr)
        ln = min(int(0.28 * sr), n - idx)
        if ln > 0:
            lt = np.arange(ln, dtype=np.float32) / float(sr)
            ping = np.sin(2.0 * math.pi * 1320.0 * lt) * 0.14 * np.exp(-lt * 11.0)
            l[idx : idx + ln] += ping * 0.85
            r[idx : idx + ln] += ping
    # Low warm mystery pad drone
    pad = (np.sin(2.0 * math.pi * 73.42 * t) * 0.04 + np.sin(2.0 * math.pi * 110.0 * t) * 0.025)
    l += pad; r += pad
    sf.write(str(out_wav), np.stack([np.clip(l, -0.95, 0.95), np.clip(r, -0.95, 0.95)], axis=1), sr, subtype="PCM_16")


def _narrate() -> None:
    import soundfile as sf
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments
    from creatoros.voiceforge.alignment import align_script_to_whisper_dp
    from creatoros.voiceforge.audio_enhance import MasteringConfig, master_audio
    from creatoros.voiceforge.pronunciation import PronunciationEngine
    from experiments.motionforge_iii.edu_composer import _write_quiet_research_bed

    AUD_DIR.mkdir(parents=True, exist_ok=True)
    EDU_DIR.mkdir(parents=True, exist_ok=True)
    pe = PronunciationEngine()

    # 1. Scene dialogue line (Kavi am_puck) + 14.0s scene master audio
    v_scene = VoiceProfile("kavi_af_scene", "kokoro", "am_puck", 1.0, lang_code="a")
    s_txt, _ = pe.prepare(SCENE_LINE, provider="kokoro")
    s_man = synthesize_project_segments([{"id": "line1", "narration": s_txt, "pause_after": 0.1}], v_scene, AUD_DIR / "scene_tts", device="mps", timeout=180.0)
    line_wav, sr_in = sf.read(s_man["segments"][0]["wav_path"], dtype="float32")
    if line_wav.ndim > 1:
        line_wav = line_wav.mean(axis=1)
    # Resample to 48kHz via ffmpeg & place at t=9.0s inside 14.0s scene track
    line_48k = AUD_DIR / "line1_48k.wav"
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", s_man["segments"][0]["wav_path"], "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(line_48k)], check=True, timeout=30)
    lw, _ = sf.read(str(line_48k), dtype="float32")
    scene_dur = 14.0
    v_track = np.zeros(int(round(scene_dur * AUDIO_SAMPLE_RATE)), dtype=np.float32)
    off = int(9.0 * AUDIO_SAMPLE_RATE)
    end = min(v_track.size, off + lw.size)
    v_track[off:end] = lw[: end - off]
    scene_voice_wav = AUD_DIR / "scene_voice_14s.wav"
    sf.write(str(scene_voice_wav), v_track, AUDIO_SAMPLE_RATE, subtype="PCM_16")
    scene_sfx_wav = AUD_DIR / "scene_sfx_14s.wav"
    _write_rain_beacon_sfx(scene_sfx_wav, scene_dur, beacon_t=8.6)
    scene_m4a = AUD_DIR / "scene_master.m4a"
    sm = master_audio(scene_voice_wav, scene_m4a, bgm_wav=scene_sfx_wav, config=MasteringConfig(target_lufs=-14.6, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.32))
    # Build 30 FPS amplitude envelope for Kavi's lip sync inside the scene
    hop = AUDIO_SAMPLE_RATE // FPS
    env = [float(np.sqrt(np.mean(v_track[i * hop : (i + 1) * hop] ** 2))) for i in range(int(scene_dur * FPS))]
    peak_e = max(env) + 1e-6
    env_norm = [round(min(1.0, e / peak_e), 4) for e in env]
    write_json(AUD_DIR / "scene_audio_plan.json", {
        "duration_s": scene_dur, "line_start_s": 9.0, "line_end_s": round(9.0 + (end - off) / float(AUDIO_SAMPLE_RATE), 3),
        "line_text": SCENE_LINE, "master_m4a": str(scene_m4a), "env_30fps": env_norm, "mastering": sm,
    })

    # 2. Raw Video A bed (42.0s: 0-28s subtle lab bed + 28-42s scene audio!)
    raw_sfx_head = AUD_DIR / "raw_head_28s.wav"
    _write_quiet_research_bed(raw_sfx_head, 28.0)
    raw_master = AUD_DIR / "raw_master.m4a"
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(raw_sfx_head), "-i", str(scene_m4a),
        "-filter_complex", "[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.55[a0];[1:a]aresample=48000,aformat=channel_layouts=stereo[a1];[a0][a1]concat=n=2:v=0:a=1[out]",
        "-map", "[out]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(raw_master),
    ], check=True, timeout=60)
    raw_sfx_head.unlink(missing_ok=True)

    # 3. Separate Video B EDU narration (Kavi am_puck @ 1.15x so crisp ~70s 10-question explainer)
    v_edu = VoiceProfile("kavi_af_edu", "kokoro", "am_puck", 1.14, lang_code="a")
    tts_segs = []
    for s in EDU_SEGMENTS:
        t_in, _ = pe.prepare(s["text"], provider="kokoro")
        tts_segs.append({"id": s["id"], "narration": t_in, "pause_after": s["pause_after"]})
    (EDU_DIR / "script.txt").write_text("\n\n".join(f"[{s['q']}] {s['text']}" for s in EDU_SEGMENTS) + "\n", encoding="utf-8")
    t_man = synthesize_project_segments(tts_segs, v_edu, EDU_DIR / "tts", device="mps", timeout=240.0)

    offset = 0.0
    seg_t, wavs, dp_words = [], [], []
    for scfg, sout in zip(EDU_SEGMENTS, t_man["segments"]):
        dur = float(sout["duration"])
        raw_asr = align_segments_words([{"id": scfg["id"], "wav_path": sout["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in raw_asr]
        dp_words.extend(align_script_to_whisper_dp(scfg["text"], shifted, offset, dur))
        seg_t.append({**scfg, "start_s": round(offset, 3), "end_s": round(offset + dur, 3), "duration_s": round(dur, 3)})
        wavs.append(sout["wav_path"])
        offset += dur
    edu_dur = round(offset, 3)
    full_w = EDU_DIR / "narration_full.wav"
    lst = EDU_DIR / "concat.txt"
    lst.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wavs) + "\n", encoding="utf-8")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_w)], check=True, timeout=60)
    lst.unlink(missing_ok=True)
    write_srt_and_ass(dp_words, EDU_DIR / "subtitles.srt", EDU_DIR / "subtitles.ass", EDU_DIR / "alignment.json", width=W, height=H, font_name="DM Sans", font_size=50, style="pill")
    bed = EDU_DIR / "bed.tmp.wav"
    _write_quiet_research_bed(bed, edu_dur)
    edu_m4a = EDU_DIR / "audio_master.m4a"
    em = master_audio(full_w, edu_m4a, bgm_wav=bed, config=MasteringConfig(target_lufs=-14.6, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.09))
    bed.unlink(missing_ok=True)
    write_json(EDU_DIR / "narration_plan.json", {"total_duration_s": edu_dur, "narration_wav": str(full_w), "audio_master_m4a": str(edu_m4a), "segments": seg_t, "words": dp_words, "mastering": em})
    print(f"[af-narr] DONE scene={sm['master_stats']['integrated_lufs']}LUFS edu={edu_dur:.2f}s words={len(dp_words)} edu_lufs={em['master_stats']['integrated_lufs']} tp={em['master_stats']['true_peak_dbtp']}", flush=True)


def _probe_dur(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True, timeout=15).stdout.strip())


def _render_raw() -> None:
    import cv2
    from PIL import Image, ImageDraw
    from creatoros.animeforge.schema import WalkSkillParams
    from creatoros.animeforge.skill_library import load_skill
    from creatoros.animeforge.walk_engine import (
        KAVI_RIG_SPEC,
        TARO_RIG_SPEC,
        ParameterizedWalkRig,
        draw_procedural_rig,
        simulate_walk_sequence,
    )
    from creatoros.qa import run_qa
    from creatoros.sceneforge import SceneForgeEngine, SceneWeather, get_scene_spec
    from experiments.motionforge_ii.compositor import get_font
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.locomotion import extract_body_anchors
    from experiments.motionforge_iii.mf3_render import PAL, build_character_meshes, draw_character_rig, draw_ribbon
    from experiments.motionforge_iii.secondary_physics import VerletRibbon
    from experiments.motionforge_v.expressions import ExpressionMixer
    from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, render_face_on_head

    VID_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RES_DIR / "learning_summary.json").read_text(encoding="utf-8"))
    s_audio = json.loads((AUD_DIR / "scene_audio_plan.json").read_text(encoding="utf-8"))
    best_skill = load_skill("walk", "locomotion")
    best_p = WalkSkillParams.from_dict(best_skill.params)
    base_p = WalkSkillParams()

    k_pack = load_character_pack("kavi")
    parts_rgba, parts_meta = k_pack.load_parts()
    meshes = build_character_meshes(parts_rgba, parts_meta)
    k_fcfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/kavi_face.json")
    k_head_raw = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_ii/parts/head.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)

    # Pre-simulate baseline & best & taro sequences!
    sn_base = simulate_walk_sequence(KAVI_RIG_SPEC, base_p, fps=FPS, duration_s=12.0, speed_px_s=155.0, include_idle_until_s=0.35, include_stop_at_s=10.5)
    sn_best = simulate_walk_sequence(KAVI_RIG_SPEC, best_p, fps=FPS, duration_s=12.0, speed_px_s=155.0, include_idle_until_s=0.35, include_stop_at_s=10.5)
    sn_tk = simulate_walk_sequence(KAVI_RIG_SPEC, best_p, fps=FPS, duration_s=8.0, speed_px_s=155.0, include_idle_until_s=0.8, include_stop_at_s=6.0)
    sn_tt = simulate_walk_sequence(TARO_RIG_SPEC, best_p, fps=FPS, duration_s=8.0, speed_px_s=155.0, include_idle_until_s=0.8, include_stop_at_s=6.0)

    # Pre-render 14.0s original anime scene frames (`The Beacon in the Rain`) inside SceneForge `city_alley_rain`!
    sf = SceneForgeEngine()
    scene = get_scene_spec("city_alley_rain")
    weather = SceneWeather(preset_id="rain", width=W, height=H, ground_y=1460, seed=42)
    sc_rig = ParameterizedWalkRig(KAVI_RIG_SPEC, best_p, ground_y=1460.0)
    sc_rig.reset(200.0)
    scarf = VerletRibbon(200.0, 960.0, n_nodes=9, seg_len=16.0, trail_dir=-1.0)
    expr_mix = ExpressionMixer("curious")
    cur_expr_name = "curious"
    scene_mp4 = VID_DIR / "AF-SCENE-SIGNAL.mp4"
    sc_cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", s_audio["master_m4a"], "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "6000k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(scene_mp4),
    ]
    sc_proc = subprocess.Popen(sc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_mp4 = VID_DIR / "AF-GENESIS-RAW.mp4"
    raw_m4a = AUD_DIR / "raw_master.m4a"
    raw_dur = min(42.0, _probe_dur(raw_m4a))
    raw_cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(raw_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "5500k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(raw_mp4),
    ]
    raw_proc = subprocess.Popen(raw_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    f_t, f_h, f_b, f_s = get_font(34, True), get_font(26, True), get_font(22, False), get_font(20, True)
    t0 = time.perf_counter()
    raw_tiles, sc_tiles = [], []
    raw_tile_ts = [2.5, 6.5, 11.2, 16.0, 22.8, 26.8, 32.0, 39.2]
    sc_tile_ts = [0.6, 3.0, 5.2, 6.8, 8.2, 10.2, 11.8, 13.4]
    raw_idx_set = {int(ts * FPS) for ts in raw_tile_ts}
    sc_idx_set = {int(ts * FPS) for ts in sc_tile_ts}

    def _draw_chart(fr: np.ndarray, t_local: float) -> None:
        pil = Image.fromarray(fr)
        d = ImageDraw.Draw(pil)
        d.text((58, 72), "ANIMEFORGE GENESIS  ·  BOUNDED LEARNING LOOP", font=f_s, fill=PAL["cyan"])
        d.text((58, 112), "AF-WALK-00..10  Score Progression", font=f_t, fill=PAL["light"])
        d.text((58, 162), "Strict gate: reject regressions (AF-WALK-09) & non-gains (AF-WALK-10)", font=f_b, fill=PAL["label"])
        iters = summary["iterations"]
        shown = min(len(iters), int(1 + t_local * 1.6))
        bx0, by0, bw, bh = 80, 290, 920, 760
        d.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(16, 26, 36), outline=(58, 86, 102), width=2)
        for gval in (0, 25, 50, 75, 100):
            gy = by0 + bh - int(bh * gval / 100.0)
            d.line([(bx0, gy), (bx0 + bw, gy)], fill=(34, 52, 66), width=1)
            d.text((28, gy - 12), str(gval), font=f_s, fill=PAL["label"])
        slot = bw / float(len(iters))
        for k, row in enumerate(iters[:shown]):
            sc = row["auto_score"]
            bh_i = int(bh * sc / 100.0)
            x0 = int(bx0 + k * slot + 8)
            x1 = int(bx0 + (k + 1) * slot - 8)
            col = PAL["amber"] if row["status"] == "BASELINE" else (PAL["green"] if row["status"] == "RETAINED" else PAL["danger"])
            d.rectangle([x0, by0 + bh - bh_i, x1, by0 + bh], fill=col)
            d.text((x0 + 4, by0 + bh - bh_i - 28), f"{sc:.0f}", font=f_s, fill=col)
            d.text((x0 + 10, by0 + bh + 12), f"{k:02d}", font=f_s, fill=PAL["light"])
        # Summary card
        d.rounded_rectangle([64, 1130, 1016, 1490], radius=20, fill=(18, 30, 42), outline=PAL["cyan"], width=2)
        d.text((92, 1158), "Measured Before -> After  (Un-Clamped Critic)", font=f_h, fill=PAL["amber"])
        lines_t = [
            f"Auto Motion Score:   12.19  ->  95.01 / 100  (+82.82 pts)",
            f"Foot Sliding Mean:   11.89  ->  0.00 px/f",
            f"Ground Penetration:  19.80  ->  0.00 px",
            f"Max Knee Velocity:   50.60  ->  12.60 deg/f",
            f"Stop Foot Jump:     103.00  ->  1.20 px",
            f"Detected Defects:       6   ->    0  (AF-WALK-08)",
            f"Negative Ctrl (09):  73.28 REJECTED · Polish (10): 91.42 REJECTED",
        ]
        for j, lt in enumerate(lines_t):
            d.text((92, 1214 + j * 38), lt, font=f_b, fill=PAL["green"] if j < 6 else PAL["danger"])
        d.text((64, 1550), "NOTE: Parameter optimization & code fixes — NOT neural network weight training.", font=f_b, fill=PAL["label"])
        fr[:] = np.asarray(pil, dtype=np.uint8)

    try:
        # ---- PART 1 (0..12s, 360f): BEFORE (FK) vs AFTER (VALIDATED SKILL) KAVI SIDE-BY-SIDE! ----
        for i in range(12 * FPS):
            sb, sg = sn_base[i], sn_best[i]
            fr = np.full((H, W, 3), (12, 20, 29), dtype=np.uint8)
            for y_off, sn, label, col, badge in (
                (0, sb, "BASELINE · AF-WALK-00 (Open-Loop FK)", PAL["danger"], "12.19/100 · slide=11.89 px/f · 6 defects"),
                (960, sg, "BEST · AF-WALK-08 (Validated Skill v1.0)", PAL["green"], "95.01/100 · slide=0.00 px/f · 0 defects"),
            ):
                panel = np.full((960, W, 3), (16, 26, 36), dtype=np.uint8)
                cam_x = max(0.0, sn["world_x"] - 540.0)
                gy = 835
                ox = -(int(round(cam_x)) % 120)
                for gx in range(ox, W + 120, 120):
                    cv2.line(panel, (gx, 0), (gx, gy), (30, 46, 62), 1)
                cv2.line(panel, (0, gy), (W, gy), (102, 138, 152), 4)
                # Shift world bones vertically into 960px panel cleanly at scale 0.80 relative to ground_y=1460
                wb_shift = {
                    k: type(v)(v.name, (v.start[0], v.start[1] - 1460 + gy), (v.end[0], v.end[1] - 1460 + gy), v.world_deg, v.local_deg, v.length, v.z_order, v.sprite_key)
                    for k, v in sn["wb"].items()
                }
                draw_character_rig(panel, k_pack, wb_shift, parts_rgba, parts_meta, meshes=meshes, mode="lbs", scale=0.90, cam_x=cam_x)
                # Foot lock / slide marker rings!
                for g_flag, fname in ((sn["contacts"][0], "foot_l"), (sn["contacts"][1], "foot_r")):
                    fx = int(round(wb_shift[fname].start[0] - cam_x))
                    cv2.circle(panel, (fx, gy), 13, PAL["green"] if (g_flag and col == PAL["green"]) else PAL["danger"], 3, cv2.LINE_AA)
                fr[y_off : y_off + 960] = panel
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                d.rounded_rectangle([32, y_off + 24, 980, y_off + 104], radius=14, fill=(10, 16, 24), outline=col, width=2)
                d.text((52, y_off + 34), label, font=f_h, fill=col)
                d.text((52, y_off + 68), badge, font=f_s, fill=PAL["light"])
                fr = np.array(pil, dtype=np.uint8, copy=True)
            cv2.line(fr, (0, 960), (W, 960), PAL["cyan"], 4)
            raw_proc.stdin.write(fr.tobytes())
            if i in raw_idx_set:
                raw_tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))

        # ---- PART 2 (12..20s, 240f): ITERATION CHART ----
        for j in range(8 * FPS):
            gi = 12 * FPS + j
            fr = np.full((H, W, 3), (12, 20, 29), dtype=np.uint8)
            _draw_chart(fr, j / float(FPS))
            raw_proc.stdin.write(fr.tobytes())
            if gi in raw_idx_set:
                raw_tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))

        # ---- PART 3 (20..28s, 240f): TRANSFER VALIDATION (`Kavi` vs `Taro` taller rig!) ----
        for j in range(8 * FPS):
            gi = 20 * FPS + j
            sk, st = sn_tk[j], sn_tt[j]
            fr = np.full((H, W, 3), (12, 20, 29), dtype=np.uint8)
            cam_x = max(0.0, sk["world_x"] - 420.0)
            for gx in range(-(int(round(cam_x)) % 120), W + 120, 120):
                cv2.line(fr, (gx, 0), (gx, 1460), (26, 42, 56), 1)
            cv2.line(fr, (0, 1460), (W, 1460), (102, 138, 152), 4)
            # Draw Taro slightly ahead on right, Kavi on left — EXACT SAME `walk.json`!
            draw_character_rig(fr, k_pack, sk["wb"], parts_rgba, parts_meta, meshes=meshes, mode="lbs", scale=0.90, cam_x=cam_x)
            wb_t = {
                k: type(v)(v.name, (v.start[0] + 290, v.start[1]), (v.end[0] + 290, v.end[1]), v.world_deg, v.local_deg, v.length, v.z_order, v.sprite_key)
                for k, v in st["wb"].items()
            }
            draw_procedural_rig(fr, wb_t, TARO_RIG_SPEC, cam_x=cam_x, ground_y=1460.0, show_skeleton=True, show_pins=True, contacts=st["contacts"])
            pil = Image.fromarray(fr)
            d = ImageDraw.Draw(pil)
            d.text((54, 68), "PHASE AF-05  ·  SKILL TRANSFER (NO RETUNING)", font=f_s, fill=PAL["cyan"])
            d.text((54, 108), "Same walk.json -> Kavi & Taro (+18% legs)", font=f_t, fill=PAL["light"])
            d.text((54, 160), f"state={sk['state'].upper()} · T1 Taro=94.46 · T2 Speeds=PASS · T3 Scene=94.27 · T4 Stop=93.0/93.5", font=f_s, fill=PAL["green"])
            d.text((54, 1520), "KAVI (14-part sprite, slide=0.00 px/f)", font=f_b, fill=PAL["cyan"])
            d.text((560, 1520), "TARO (tall procedural, slide=0.003 px/f)", font=f_b, fill=PAL["amber"])
            fr = np.asarray(pil, dtype=np.uint8)
            raw_proc.stdin.write(fr.tobytes())
            if gi in raw_idx_set:
                raw_tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))

        # ---- PART 4 (28..42s, 420f): ORIGINAL 14.0s ANIME SCENE (`The Beacon in the Rain`) ----
        wx = 200.0
        beacon_wx, beacon_wy = 995.0, 1315.0
        env_30 = s_audio["env_30fps"]
        l_start, l_end = float(s_audio["line_start_s"]), float(s_audio["line_end_s"])
        for j in range(14 * FPS):
            t_sc = j / float(FPS)
            dt = 1.0 / float(FPS)
            gi = 28 * FPS + j
            if t_sc < 1.5:
                sc_rig.set_state("idle", blend_s=0.14); vx = 0.0
                target_expr = "curious"
            elif t_sc < 6.2:
                sc_rig.set_state("walk", blend_s=0.16)
                u = min(1.0, (t_sc - 1.5) / 0.45)
                vx = 152.0 * (u * u * (3.0 - 2.0 * u))
                target_expr = "curious"
            elif t_sc < 7.0:
                sc_rig.set_state("stop", blend_s=0.14)
                u = min(1.0, (t_sc - 6.2) / 0.45)
                vx = 152.0 * ((1.0 - u) * 0.25)
                target_expr = "surprised"
            else:
                sc_rig.set_state("stop", blend_s=0.14); vx = 0.0
                target_expr = "determined" if t_sc >= 9.0 else "surprised"
            wx += vx * dt
            # Arm reach toward glowing beacon during 7.1..9.1s!
            reach_tgt = None
            if 7.1 <= t_sc <= 9.1:
                ru = math.sin(math.pi * min(1.0, (t_sc - 7.1) / 2.0))
                reach_tgt = (wx + 60.0 + (beacon_wx - (wx + 60.0)) * ru, 1140.0 + (beacon_wy - 1140.0) * ru)
            res_sc = sc_rig.step(dt, world_x=wx, vx=vx, head_pitch_extra_deg=(12.0 if 6.6 <= t_sc <= 9.2 else -2.0), arm_reach_target=reach_tgt)
            # SceneForge background + weather!
            cam_x = max(0.0, min(420.0, wx - 420.0))
            wind_vx = weather.step(dt, t_sc)
            fr, lrig, _ = sf.render_background(scene, lighting_id="night", cam_x=cam_x, t_s=t_sc, weather=weather)
            # Draw glowing dropped transceiver beacon on alley ground!
            bx, by = int(round(beacon_wx - cam_x)), int(round(beacon_wy))
            alert = (t_sc >= 8.6 and ((int(t_sc * 4.0) % 2) == 0))
            b_col = (255, 88, 96) if alert else (71, 232, 224)
            ov = fr.copy()
            cv2.circle(ov, (bx, by), 72 if alert else 52, b_col, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.28, fr, 0.72, 0.0, fr)
            cv2.rectangle(fr, (bx - 24, by + 115), (bx + 24, by + 145), (32, 40, 52), -1)
            cv2.circle(fr, (bx, by + 118), 9, b_col, -1, cv2.LINE_AA)

            # Update Verlet scarf strictly from evaluated world collar!
            anc = extract_body_anchors(res_sc["wb"], scale=0.90, facing=1)
            scarf.step(anc["collar_xy"][0], anc["collar_xy"][1], dt, wind_x=wind_vx * 0.55 - vx * 0.35, floor_y=1460.0, colliders=[anc["torso_capsule"]], collide_start_idx=3, keep_below_head_y=anc["head_top_y"])
            draw_ribbon(fr, scarf, cam_x=cam_x, color_rgb=PAL["scarf"], shade_rgb=PAL["scarf_shade"])

            # MF5 14-channel face + lip sync!
            if target_expr != cur_expr_name:
                expr_mix.transition_to(target_expr, duration_s=0.35)
                cur_expr_name = target_expr
            fc = expr_mix.step(dt)
            m_open = float(env_30[j]) if j < len(env_30) and l_start <= t_sc <= l_end else 0.0
            if (j % 98) < 4:
                fc.lid_upper_l = 0.95; fc.lid_upper_r = 0.92
            fc.mouth_open = max(fc.mouth_open * 0.20, m_open)
            fc.mouth_width = 0.72 + 0.25 * m_open
            fc.jaw_drop = m_open * 0.65
            k_head_live = render_face_on_head(k_head_raw, k_fcfg, fc, mode="hybrid_rig")
            p_live = {**parts_rgba, "head": k_head_live}
            draw_character_rig(fr, k_pack, res_sc["wb"], p_live, parts_meta, meshes=meshes, mode="lbs", scale=0.90, cam_x=cam_x)
            sf.render_foreground(fr, scene, lrig, cam_x=cam_x, t_s=t_sc, weather=weather)

            # Minimal cinematic header & dialogue subtitle!
            pil = Image.fromarray(fr)
            d = ImageDraw.Draw(pil)
            d.text((48, 54), "AF-06  ·  THE BEACON IN THE RAIN", font=f_s, fill=PAL["cyan"])
            d.text((48, 86), "Kavi · Validated walk.json + SceneForge + MF5 Face + VoiceForge", font=f_s, fill=PAL["amber"])
            if l_start - 0.1 <= t_sc <= l_end + 0.3:
                d.rounded_rectangle([54, 1545, 1026, 1685], radius=18, fill=(8, 14, 22), outline=PAL["cyan"], width=2)
                d.text((82, 1558), "KAVI", font=f_s, fill=PAL["cyan"])
                d.text((82, 1590), "Wait... this signal isn't coming from the tower.", font=f_b, fill=(250, 252, 255))
                d.text((82, 1624), "It's from below.", font=f_b, fill=(250, 252, 255))
            fr = np.asarray(pil, dtype=np.uint8)
            sc_proc.stdin.write(fr.tobytes())
            if gi < int(round(raw_dur * FPS)):
                raw_proc.stdin.write(fr.tobytes())
            if j in sc_idx_set:
                sc_tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))
            if gi in raw_idx_set:
                raw_tiles.append(cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA))

        for p_obj in (sc_proc, raw_proc):
            p_obj.stdin.close()
            err = p_obj.stderr.read().decode("utf-8", errors="ignore")
            if p_obj.wait(timeout=240) != 0:
                raise RuntimeError(f"FFmpeg encode failed: {err[-400:]}")
    finally:
        for p_obj in (sc_proc, raw_proc):
            if p_obj.stdin and not p_obj.stdin.closed:
                p_obj.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    while len(raw_tiles) < 8:
        raw_tiles.append(raw_tiles[-1])
    while len(sc_tiles) < 8:
        sc_tiles.append(sc_tiles[-1])
    Image.fromarray(np.vstack([np.hstack(raw_tiles[:4]), np.hstack(raw_tiles[4:8])]), mode="RGB").save(RES_DIR / "sheet_raw.jpg", quality=92)
    Image.fromarray(np.vstack([np.hstack(sc_tiles[:4]), np.hstack(sc_tiles[4:8])]), mode="RGB").save(RES_DIR / "sheet_scene.jpg", quality=92)

    qa_raw = run_qa(raw_mp4, min_duration=35.0, max_duration=50.0)
    qa_sc = run_qa(scene_mp4, min_duration=12.0, max_duration=16.0)
    write_json(RES_DIR / "raw_qa.json", {"video": str(raw_mp4.relative_to(ROOT_DIR)), "sha256": _sha256(raw_mp4), "file_size_bytes": raw_mp4.stat().st_size, "duration_s": qa_raw["format_duration_s"], "render_time_s": ren_s, "qa": qa_raw})
    write_json(RES_DIR / "scene_qa.json", {"video": str(scene_mp4.relative_to(ROOT_DIR)), "sha256": _sha256(scene_mp4), "file_size_bytes": scene_mp4.stat().st_size, "duration_s": qa_sc["format_duration_s"], "qa": qa_sc})
    print(f"[af-raw] DONE raw={qa_raw['format_duration_s']}s ({qa_raw['passed']}, {qa_raw['integrated_lufs']}LUFS) scene={qa_sc['format_duration_s']}s ({qa_sc['passed']}) ren={ren_s:.1f}s", flush=True)


def _render_edu() -> None:
    import cv2
    from PIL import Image, ImageDraw
    from creatoros.qa import run_qa
    from experiments.motionforge_ii.compositor import get_font
    from experiments.motionforge_iii.mf3_render import PAL
    from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, render_face_on_head
    from experiments.motionforge_v.lip_sync import build_coarticulated_viseme_track
    from experiments.motionforge_v.run_mf5 import _paste_rgba

    plan = json.loads((EDU_DIR / "narration_plan.json").read_text(encoding="utf-8"))
    edu_m4a = Path(plan["audio_master_m4a"])
    dur = min(float(plan["total_duration_s"]), _probe_dur(edu_m4a))
    n_frames = int(round(dur * FPS))
    segs, words = plan["segments"], plan["words"]
    k_cfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/kavi_face.json")
    k_head = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_ii/parts/head.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    vt = build_coarticulated_viseme_track(words, Path(plan["narration_wav"]), n_frames, FPS, mode="hybrid_ipa")

    cap = cv2.VideoCapture(str(VID_DIR / "AF-GENESIS-RAW.mp4"))
    out_mp4 = VID_DIR / "AF-GENESIS_edu.mp4"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(edu_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "4200k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7)): k for k in range(8)}
    tiles = [None] * 8
    f_b, f_t, f_h, f_tx, f_sm, f_sub = get_font(20, True), get_font(33, True), get_font(25, True), get_font(22, False), get_font(19, False), get_font(40, True)
    vw, vh, vx0, vy0 = 540, 960, (W - 540) // 2, 200
    t0 = time.perf_counter()

    def _wrap(d, txt, font, max_w):
        lines, cur = [], ""
        for wd in txt.split():
            c = f"{cur} {wd}".strip()
            if d.textbbox((0, 0), c, font=font)[2] <= max_w:
                cur = c
            else:
                if cur:
                    lines.append(cur)
                cur = wd
        if cur:
            lines.append(cur)
        return lines

    def _sub_at(ts: float) -> str:
        for k in range(0, len(words), 4):
            grp = words[k : k + 4]
            if float(grp[0]["start"]) - 0.04 <= ts <= float(grp[-1]["end"]) + 0.12:
                return " ".join(w["word"] for w in grp)
        return ""

    try:
        for i in range(n_frames):
            t = i / float(FPS)
            ok, bgr = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
            vp = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (vw, vh), interpolation=cv2.INTER_AREA)
            seg = next((s for s in segs if s["start_s"] <= t < s["end_s"]), segs[-1])
            fr = np.full((H, W, 3), (12, 20, 29), dtype=np.uint8)
            fr[vy0 : vy0 + vh, vx0 : vx0 + vw] = vp
            cv2.rectangle(fr, (vx0 - 3, vy0 - 3), (vx0 + vw + 3, vy0 + vh + 3), PAL["cyan"], 3)

            fc = FacialController(viseme=vt["visemes"][i], mouth_open=float(vt["openness"][i]), mouth_width=float(vt["width"][i]), jaw_drop=float(vt["jaw_drop"][i]))
            if (i % 105) < 4:
                fc.lid_upper_l = 0.95; fc.lid_upper_r = 0.92
            cv2.rectangle(fr, (800, 1200), (1032, 1480), (18, 32, 44), -1)
            cv2.rectangle(fr, (800, 1200), (1032, 1480), PAL["cyan"], 3)
            _paste_rgba(fr, render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig"), 916, 1326, 198)

            pil = Image.fromarray(fr)
            d = ImageDraw.Draw(pil)
            d.text((52, 46), "RENDER SANDBOX  ·  ANIMEFORGE GENESIS", font=f_b, fill=PAL["cyan"])
            d.text((775, 46), seg["q"].split("·")[0].strip(), font=f_b, fill=PAL["amber"])
            d.line([(52, 82), (1028, 82)], fill=(45, 72, 86), width=2)
            d.text((52, 102), "Teaching CreatorOS How to Walk", font=f_t, fill=PAL["light"])
            d.rectangle([vx0, vy0 + vh - 6, vx0 + int(vw * min(1.0, t / max(0.1, dur))), vy0 + vh], fill=PAL["amber"])

            d.rounded_rectangle([48, 1200, 778, 1480], radius=18, fill=(18, 30, 42), outline=(56, 86, 102), width=2)
            d.text((74, 1220), seg["q"], font=f_h, fill=PAL["amber"])
            for ki, ln in enumerate(_wrap(d, seg["text"], f_tx, 668)[:5]):
                d.text((74, 1274 + ki * 34), ln, font=f_tx, fill=PAL["light"])
            d.text((828, 1440), f"KAVI · {vt['visemes'][i]}", font=f_sm, fill=PAL["cyan"])

            sub = _sub_at(t)
            if sub:
                bb = d.textbbox((0, 0), sub, font=f_sub)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                sx0 = max(48, (W - tw) // 2 - 26)
                d.rounded_rectangle([sx0, 1528, sx0 + tw + 52, 1528 + th + 28], radius=20, fill=(10, 16, 22), outline=PAL["cyan"], width=2)
                d.text((sx0 + 26, 1538), sub, font=f_sub, fill=(255, 255, 255))
            d.text((52, 1646), "github.com/pushp314/creatoros  ·  12.19 -> 95.01 · Local M4", font=f_sm, fill=PAL["label"])
            out_rgb = np.asarray(pil, dtype=np.uint8)
            proc.stdin.write(out_rgb.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(out_rgb, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait(timeout=240) != 0:
            raise RuntimeError(f"FFmpeg EDU encode failed: {err[-400:]}")
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    Image.fromarray(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]), mode="RGB").save(RES_DIR / "sheet_edu.jpg", quality=92)
    qa = run_qa(out_mp4, min_duration=45.0, max_duration=120.0)
    write_json(RES_DIR / "edu_qa.json", {"video": str(out_mp4.relative_to(ROOT_DIR)), "sha256": _sha256(out_mp4), "file_size_bytes": out_mp4.stat().st_size, "duration_s": qa["format_duration_s"], "render_time_s": ren_s, "qa": qa})
    print(f"[af-edu] DONE dur={qa['format_duration_s']}s ren={ren_s:.1f}s qa={qa['passed']} lufs={qa['integrated_lufs']} tp={qa['true_peak_dbfs']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--narrate", action="store_true")
    p.add_argument("--render-raw", action="store_true")
    p.add_argument("--render-edu", action="store_true")
    a = p.parse_args()
    if a.narrate:
        _narrate(); return
    if a.render_raw:
        _render_raw(); return
    if a.render_edu:
        _render_edu(); return
    raise SystemExit("Pass --narrate (.venv-core), --render-raw, or --render-edu (.venv-mflux)")


if __name__ == "__main__":
    main()

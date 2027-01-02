"""Phase 12A: 'Inside the CreatorOS Laboratory' — Integrated VoiceForge + Core + MotionForge V Scene.

Step 1 (`--audio`, runs in `.venv-core`):
  Runs `VoiceForgeEngine` end-to-end (CharacterRegistry -> PronunciationEngine -> Kokoro-82M
  isolated worker -> DialogueDirector -> AudioEnhancer raw + mastered w/ ducked lab room bed
  -> faster-whisper tiny.en word spans -> DP script-forced alignment -> cached espeak-ng 9-viseme
  tracks -> SRT -> TimelineEngine JSON -> AssetRegistry SHA-256 JSON -> EventBus trace JSON).

Step 2 (`--render`, runs in `.venv-mflux`):
  Reuses MotionForge V's verified `render_face_on_head`, `ExpressionMixer`, `EyeBehaviorController`,
  `kavi_face.json`, `mira_face.json`, and zero-halo `mira_head_clean.png` driven strictly from the
  Core `TimelineEngine` + `viseme_tracks` output (ZERO circular dependency!) to produce `VF-LAB.mp4`
  (1080x1920, 30 FPS, h264_videotoolbox, -14.8 LUFS, <= -1.0 dBTP).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from creatoros.config import ROOT_DIR, resolve_ffmpeg
from creatoros.core import (
    AssetRegistry,
    EventBus,
    TimelineEngine,
    build_default_character_registry,
)
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json

VF_DIR = Path(__file__).resolve().parent
LAB_DIR = VF_DIR / "lab_scene"
VID_DIR = VF_DIR / "videos"
RES_DIR = VF_DIR / "results"
W, H, FPS = 1080, 1920, 30

LAB_TURNS: List[dict] = [
    {
        "turn_id": "t1",
        "character_id": "kavi",
        "text": "Welcome inside the CreatorOS Laboratory! Today Mira and I are testing VoiceForge, our new local speech system.",
        "emotion": "happy",
        "emotion_intensity": 0.68,
        "listener_state": "attentive",
        "listener_delay_s": 0.25,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t2",
        "character_id": "mira",
        "text": "Wait, why rebuild speech when text to speech already worked before?",
        "emotion": "curious",
        "emotion_intensity": 0.70,
        "listener_state": "curious",
        "listener_delay_s": 0.26,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t3",
        "character_id": "kavi",
        "text": "Speed wasn't enough! Default Kokoro mispronounced both our names and botched acronyms. Plus we needed one shared timeline tying voices, visemes, and captions together.",
        "emotion": "confident",
        "emotion_intensity": 0.72,
        "listener_state": "confused",
        "listener_delay_s": 0.30,
        "pause_after_s": 0.24,
    },
    {
        "turn_id": "t4",
        "character_id": "mira",
        "text": "Hold on, I'm lost. How do you fix pronunciation without downloading a giant model?",
        "emotion": "worried",
        "emotion_intensity": 0.62,
        "listener_state": "attentive",
        "listener_delay_s": 0.24,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t5",
        "character_id": "kavi",
        "text": "Simple! We feed exact phoneme symbols right into Kokoro for names like Mira and Kavi, while keeping clean captions on screen. Zero extra weights.",
        "emotion": "calm",
        "emotion_intensity": 0.60,
        "listener_state": "curious",
        "listener_delay_s": 0.28,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t6",
        "character_id": "mira",
        "text": "Oh, now I get it! And while you talk, my mouth stays locked until my turn?",
        "emotion": "excited",
        "emotion_intensity": 0.72,
        "listener_state": "happy",
        "listener_delay_s": 0.24,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t7",
        "character_id": "kavi",
        "text": "Exactly! Zero overlap, natural pauses, loudness near minus fourteen point eight LUFS, all flowing through CreatorOS Core.",
        "emotion": "happy",
        "emotion_intensity": 0.66,
        "listener_state": "agreeing",
        "listener_delay_s": 0.26,
        "pause_after_s": 0.22,
    },
    {
        "turn_id": "t8",
        "character_id": "mira",
        "text": "Now we sound like a real lab team. Nice work, Kavi!",
        "emotion": "happy",
        "emotion_intensity": 0.70,
        "listener_state": "happy",
        "listener_delay_s": 0.22,
        "pause_after_s": 0.15,
    },
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _audio_stage() -> None:
    from creatoros.subtitles import align_segments_words
    from creatoros.voiceforge import (
        MasteringConfig,
        VoiceForgeEngine,
        build_clean_lab_room_bed,
    )

    LAB_DIR.mkdir(parents=True, exist_ok=True)
    chars = build_default_character_registry()
    assets = AssetRegistry()
    bus = EventBus()
    tl = TimelineEngine(scene_id="vf_lab_scene", fps=FPS)
    vf = VoiceForgeEngine(characters=chars, asset_registry=assets, event_bus=bus, device="mps")

    # Pre-build subtle room bed (65s cover — trimmed cleanly by `duration=first`)
    bgm_wav = build_clean_lab_room_bed(LAB_DIR / "lab_room_bed.wav", 68.0, seed=505)

    # First run without Whisper words to synthesize audio, then align each isolated turn with Whisper!
    # We do a clean 2-step: synthesize turns -> whisper timestamps -> re-align visemes & SRT (reusing WAVs directly!).
    result = vf.synthesize_dialogue(
        LAB_TURNS,
        LAB_DIR,
        scene_id="vf_lab_scene",
        fps=FPS,
        timeline=tl,
        bgm_path=bgm_wav,
        mastering=MasteringConfig(target_lufs=-14.8, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.10),
        tail_pad_s=0.45,
        progress_cb=lambda msg, frac: print(f"[vf-lab-audio] ({frac*100:.0f}%) {msg}", flush=True),
    )

    # Now enrich words using real faster-whisper tiny.en timestamps on each synthesized turn WAV
    from creatoros.voiceforge.alignment import align_script_to_whisper_dp, build_viseme_track_cached, write_srt
    from creatoros.voiceforge.audio_enhance import mix_turns_to_raw_wav
    import soundfile as sf

    whisper_segs = [
        {"id": t["turn_id"], "wav_path": str(LAB_DIR / "tts_kokoro_a" / f"{t['turn_id']}.wav"), "duration": t["duration_s"]}
        for t in result["turns"]
    ]
    raw_asr_all = align_segments_words(whisper_segs, model_size="tiny.en", device="cpu", compute_type="int8")
    # Also compute exact transcript-level pronunciation check on combined mastered WAV!
    from faster_whisper import WhisperModel
    wm = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    seg_objs, _ = wm.transcribe(result["mastered_audio_path"], language="en", beam_size=1)
    master_transcript = " ".join(s.text.strip() for s in seg_objs).strip()
    del wm

    # Recompute DP words per turn (matching each turn WAV individually for zero drift!)
    srt_cues = []
    for t in result["turns"]:
        tw = LAB_DIR / "tts_kokoro_a" / f"{t['turn_id']}.wav"
        t_asr = align_segments_words([{"id": t["turn_id"], "wav_path": str(tw), "duration": t["duration_s"]}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted = [{"word": w["word"], "start": t["start_s"] + float(w["start"]), "end": t["start_s"] + float(w["end"])} for w in t_asr]
        t["words"] = align_script_to_whisper_dp(t["text"], shifted, t["start_s"], t["duration_s"])
        name = chars.get(t["character_id"]).name
        srt_cues.append({"start_s": t["start_s"], "end_s": t["end_s"], "text": t["text"], "words": t["words"], "speaker_label": name})

    n_frames = int(round(result["duration_s"] * FPS))
    for cid in ("kavi", "mira"):
        char_words = [w for t in result["turns"] if t["character_id"] == cid for w in t["words"]]
        char_raw = LAB_DIR / f"vf_lab_scene_{cid}_iso.wav"
        vt = build_viseme_track_cached(char_words, char_raw, n_frames, FPS)
        result["viseme_tracks"][cid] = {
            "fps": FPS,
            "visemes": vt["visemes"],
            "openness": [round(float(x), 4) for x in vt["openness"]],
            "width": [round(float(x), 4) for x in vt["width"]],
            "jaw_drop": [round(float(x), 4) for x in vt["jaw_drop"]],
            "metrics": vt["metrics"],
        }

    write_srt(srt_cues, LAB_DIR / "vf_lab_scene.srt", max_words=5)
    result["whisper_master_transcript"] = master_transcript
    result["core_events"] = [e.to_dict() for e in bus.history()]
    result["event_count"] = len(bus.history())
    result["character_registry_path"] = str(chars.save_json(LAB_DIR / "character_registry.json"))
    result["asset_registry_path"] = str(assets.save_json(LAB_DIR / "asset_registry.json"))
    write_json(LAB_DIR / "vf_lab_scene_voice_result.json", result)
    print(f"[vf-lab-audio] DONE dur={result['duration_s']}s overlaps={len(result['overlaps_detected'])} "
          f"lufs={result['mastering']['master_stats']['integrated_lufs']} tp={result['mastering']['master_stats']['true_peak_dbtp']} "
          f"events={result['event_count']}", flush=True)
    print(f"[vf-lab-audio] Whisper transcript: {master_transcript}", flush=True)


def _render_stage() -> None:
    """Render VF-LAB.mp4 inside `.venv-mflux` strictly consuming VoiceForge/Core JSON outputs!"""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from creatoros.qa import run_qa
    from experiments.motionforge_v.dialogue_perf import LISTENING_STATES
    from experiments.motionforge_ii.compositor import get_font, render_rooftop_layers, tile_wide_bg
    from experiments.motionforge_iii.mf3_render import PAL, draw_label_pill
    from experiments.motionforge_v.expressions import ExpressionMixer
    from experiments.motionforge_v.eye_behavior import EyeGazeController
    from experiments.motionforge_v.facial_rig import FacialRigConfig, render_face_on_head
    from experiments.motionforge_v.run_mf5 import _draw_hud, _draw_sub_pill, _paste_rgba

    vr = json.loads((LAB_DIR / "vf_lab_scene_voice_result.json").read_text(encoding="utf-8"))
    dur = float(vr["duration_s"])
    n_frames = int(round(dur * FPS))
    turns = vr["turns"]
    vt_k = vr["viseme_tracks"]["kavi"]
    vt_m = vr["viseme_tracks"]["mira"]
    events = vr.get("core_events", [])

    # Reuse MF5's exact verified Kavi + zero-halo Mira assets (no redesign!)
    # CRITICAL: cv2.imread returns BGRA; convert strictly to RGBA before RGB compositing!
    k_cfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/kavi_face.json")
    m_cfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/mira_face.json")
    k_head = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_ii/parts/head.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    m_head = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_v/assets/mira_head_clean.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    bg_world = tile_wide_bg(ROOT_DIR / "experiments" / "motionforge" / "assets" / "bg_rooftop_wide.png", world_w=4000, height=H)

    mix_k, mix_m = ExpressionMixer("neutral", 0.35), ExpressionMixer("neutral", 0.35)
    eye_k, eye_m = EyeGazeController(seed=910), EyeGazeController(seed=920)
    dt = 1.0 / FPS

    VID_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = VID_DIR / "VF-LAB.mp4"
    audio_path = Path(vr["mastered_audio_path"])
    ffmpeg = resolve_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "4200k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7)): k for k in range(8)}
    tiles = [None] * 8
    dual_mouth_open = 0
    t_ren0 = time.perf_counter()

    def _turn_at(ts: float):
        for tr in turns:
            if tr["start_s"] <= ts < tr["end_s"]:
                return tr
        return None

    def _active_sub(tr: dict | None, ts: float):
        if not tr:
            return None
        ws = tr.get("words") or []
        for k in range(0, len(ws), 5):
            grp = ws[k : k + 5]
            s0, s1 = float(grp[0]["start"]), float(grp[-1]["end"]) + 0.08
            if s0 <= ts <= s1:
                col = PAL["cyan"] if tr["character_id"] == "kavi" else PAL["amber"]
                return (tr["character_id"].upper(), " ".join(w["word"] for w in grp), col)
        return None

    _EMO_TO_EXPR = {"confident": "determined", "calm": "neutral", "hesitant": "confused"}
    try:
        for i in range(n_frames):
            t = i * dt
            tr = _turn_at(t)
            k_spk = bool(tr and tr["character_id"] == "kavi")
            m_spk = bool(tr and tr["character_id"] == "mira")

            if k_spk:
                k_emo = _EMO_TO_EXPR.get(tr["emotion"], tr["emotion"])
                k_int = float(tr["emotion_intensity"])
                reacted = t >= float(tr["start_s"]) + float(tr["listener_delay_s"])
                lst = LISTENING_STATES.get(tr["listener_state"] if reacted else "attentive", LISTENING_STATES["attentive"])
                m_emo, m_int, m_gaze, m_think = lst["expr"], lst["intensity"], lst["gaze"], lst["thinking"]
                k_gaze, k_think = (0.30, 0.0), False
            elif m_spk:
                m_emo = _EMO_TO_EXPR.get(tr["emotion"], tr["emotion"])
                m_int = float(tr["emotion_intensity"])
                reacted = t >= float(tr["start_s"]) + float(tr["listener_delay_s"])
                lst = LISTENING_STATES.get(tr["listener_state"] if reacted else "attentive", LISTENING_STATES["attentive"])
                k_emo, k_int, k_gaze, k_think = lst["expr"], lst["intensity"], lst["gaze"], lst["thinking"]
                m_gaze, m_think = (-0.30, 0.0), False
            else:
                k_emo, k_int, k_gaze, k_think = "neutral", 0.35, (0.20, 0.0), False
                m_emo, m_int, m_gaze, m_think = "neutral", 0.35, (-0.20, 0.0), False

            if k_emo != mix_k.target.expression_label:
                mix_k.transition_to(k_emo, intensity=k_int, duration_s=0.28)
            if m_emo != mix_m.target.expression_label:
                mix_m.transition_to(m_emo, intensity=m_int, duration_s=0.28)
            fc_k = mix_k.step(dt)
            fc_m = mix_m.step(dt)

            # Strict listener mouth closure + real VoiceForge viseme tracking
            if k_spk and i < len(vt_k["openness"]):
                fc_k.viseme = vt_k["visemes"][i]
                fc_k.mouth_open = float(vt_k["openness"][i])
                fc_k.mouth_width = float(vt_k["width"][i])
                fc_k.jaw_drop = float(vt_k["jaw_drop"][i])
            else:
                fc_k.viseme, fc_k.mouth_open, fc_k.jaw_drop = "X", 0.0, 0.0
            if m_spk and i < len(vt_m["openness"]):
                fc_m.viseme = vt_m["visemes"][i]
                fc_m.mouth_open = float(vt_m["openness"][i])
                fc_m.mouth_width = float(vt_m["width"][i])
                fc_m.jaw_drop = float(vt_m["jaw_drop"][i])
            else:
                fc_m.viseme, fc_m.mouth_open, fc_m.jaw_drop = "X", 0.0, 0.0
            if fc_k.mouth_open > 0.05 and fc_m.mouth_open > 0.05:
                dual_mouth_open += 1

            eye_k.set_gaze_target(k_gaze[0], k_gaze[1], mode="speaker_lock" if m_spk else "fixation")
            eye_m.set_gaze_target(m_gaze[0], m_gaze[1], mode="speaker_lock" if k_spk else "fixation")
            ek = eye_k.step(dt, t, suppress_blink=(k_emo == "excited"), thinking_aversion=k_think)
            em = eye_m.step(dt, t, suppress_blink=(m_emo == "excited"), thinking_aversion=m_think)
            fc_k.pupil_x, fc_k.pupil_y, fc_k.head_yaw_deg, fc_k.head_pitch_deg = ek["pupil_x"], ek["pupil_y"], ek["head_yaw_deg"], ek["head_pitch_deg"]
            fc_k.lid_upper_l, fc_k.lid_upper_r = ek["lid_upper_l"], ek["lid_upper_r"]
            fc_m.pupil_x, fc_m.pupil_y, fc_m.head_yaw_deg, fc_m.head_pitch_deg = em["pupil_x"], em["pupil_y"], em["head_yaw_deg"], em["head_pitch_deg"]
            fc_m.lid_upper_l, fc_m.lid_upper_r = em["lid_upper_l"], em["lid_upper_r"]

            frame = render_rooftop_layers(bg_world, w=W, h=H, cam_x=640.0 + 18.0 * float(np.sin(t * 0.14)), ground_y=1460, t=t, ember_x=np.array([]), ember_y=np.array([]), ember_s=np.array([]))
            frame = (frame.astype(np.float32) * 0.72).astype(np.uint8)
            ov = frame.copy()
            cv2.rectangle(ov, (0, 175), (W, 1480), (11, 20, 30), -1)
            cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)

            # Speaker focus rings
            cv2.circle(frame, (285, 780), 252, PAL["cyan"] if k_spk else (44, 62, 74), 6 if k_spk else 2, cv2.LINE_AA)
            cv2.circle(frame, (795, 780), 252, PAL["amber"] if m_spk else (44, 62, 74), 6 if m_spk else 2, cv2.LINE_AA)
            _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc_k, mode="hybrid_rig"), 285, 780, 455)
            _paste_rgba(frame, render_face_on_head(m_head, m_cfg, fc_m, mode="hybrid_rig"), 795, 780, 445)

            pil = Image.fromarray(frame)
            d = ImageDraw.Draw(pil)
            draw_label_pill(d, 58, 198, f"KAVI  |  {k_emo.upper()}  |  {fc_k.viseme if k_spk else 'LOCKED'}", color=PAL["cyan"], size=22)
            draw_label_pill(d, 560, 198, f"MIRA  |  {m_emo.upper()}  |  {fc_m.viseme if m_spk else 'LOCKED'}", color=PAL["amber"], size=22)

            # Live Core EventBus & Timeline bar (shows shared runtime driving MotionForge V!)
            past_ev = [e for e in events if e["t_s"] <= t]
            recent_ev = past_ev[-1] if past_ev else None
            ev_txt = f"CORE EVENT: {recent_ev['event_type']}  ({recent_ev.get('character_id') or 'sys'})" if recent_ev else "CORE EVENT: idle"
            d.rounded_rectangle([54, 1110, W - 54, 1345], radius=18, fill=(13, 23, 33), outline=PAL["cyan"], width=2)
            d.text((84, 1136), f"VOICEFORGE + CREATOROS CORE  ·  Turn {tr['turn_id'].upper() if tr else '--'}/T8", font=get_font(22, True), fill=PAL["cyan"])
            d.text((84, 1178), ev_txt, font=get_font(21, False), fill=PAL["light"])
            d.text((84, 1218), f"Active Profile: {tr['voice_profile_id'] if tr else 'idle'}  ·  Pronunciation: Misaki IPA", font=get_font(20, False), fill=PAL["green"])
            # Progress timeline bar
            d.rounded_rectangle([84, 1272, W - 84, 1296], radius=10, fill=(32, 48, 60))
            pw = int((W - 168) * min(1.0, t / max(dur, 1.0)))
            d.rounded_rectangle([84, 1272, 84 + max(8, pw), 1296], radius=10, fill=PAL["cyan"] if k_spk else PAL["amber"])
            for tk in turns:
                x0 = 84 + int((W - 168) * (tk["start_s"] / dur))
                d.line([(x0, 1268), (x0, 1300)], fill=PAL["light"], width=2)
            d.text((84, 1308), f"Overlap Guard: {len(vr['overlaps_detected'])} clashes  ·  Dual-Mouth-Open: {dual_mouth_open} f", font=get_font(18, False), fill=PAL["label"])

            frame = np.array(pil, dtype=np.uint8, copy=True)
            sub = _active_sub(tr, t)
            if sub is not None:
                _draw_sub_pill(frame, sub[0], sub[1], sub[2], yc=1565)
            frame = _draw_hud(Image.fromarray(frame), "VF-LAB · INSIDE THE CREATOROS LABORATORY", "VoiceForge + Core Runtime + MotionForge V Integrated Scene", f"Kavi (am_puck) + Mira (af_heart)  ·  t={t:.2f}s / {dur:.1f}s")

            proc.stdin.write(frame.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(frame, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    render_s = round(time.perf_counter() - t_ren0, 3)
    sheet_p = RES_DIR / "sheet_VF-LAB.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    qa = run_qa(out_mp4, min_duration=40.0, max_duration=70.0)
    rec = {
        "experiment_id": "VF-LAB",
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "raw_wav": vr["raw_audio_path"],
        "mastered_wav": vr["mastered_audio_path"],
        "srt_path": str(LAB_DIR / "vf_lab_scene.srt"),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": round(dur, 3),
        "render_time_s": render_s,
        "effective_fps": round(n_frames / max(0.01, render_s), 2),
        "overlaps_detected": len(vr["overlaps_detected"]),
        "dual_mouth_open_frames": dual_mouth_open,
        "viseme_metrics": {cid: vr["viseme_tracks"][cid]["metrics"] for cid in ("kavi", "mira")},
        "mastering": vr["mastering"],
        "qa": qa,
    }
    write_json(RES_DIR / "raw_VF-LAB.json", rec)
    print(f"[vf-lab-ren] DONE dur={rec['duration_s']}s size={rec['file_size_bytes']/1e6:.2f}MB fps={rec['effective_fps']} "
          f"qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')} dual_mouth={dual_mouth_open}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--audio", action="store_true")
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    if args.audio:
        _audio_stage(); return
    if args.render:
        _render_stage(); return

    eco = load_active_eco_profile("eco_4gb")
    py_c = str(ROOT_DIR / ".venv-core" / "bin" / "python")
    py_m = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    print("[vf-lab] Stage 1: VoiceForge + Core audio/timeline/visemes (.venv-core)...", flush=True)
    sa = run_timed_subprocess(wrap_command([py_c, "-m", "experiments.voiceforge.build_lab_scene", "--audio"], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=420.0)
    if sa["returncode"] != 0:
        raise RuntimeError(f"Audio stage failed: {sa['stderr'][-900:]}")
    print("[vf-lab] Stage 2: MotionForge V render (.venv-mflux, VideoToolbox)...", flush=True)
    sr = run_timed_subprocess(wrap_command([py_m, "-m", "experiments.voiceforge.build_lab_scene", "--render"], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=420.0)
    if sr["returncode"] != 0:
        raise RuntimeError(f"Render stage failed: {sr['stderr'][-900:]}")
    rec = json.loads((RES_DIR / "raw_VF-LAB.json").read_text(encoding="utf-8"))
    rec.update({"audio_elapsed_s": sa["elapsed_s"], "render_elapsed_s": sr["elapsed_s"], "peak_rss_gb": max(sa["peak_rss_gb"] or 0.0, sr["peak_rss_gb"] or 0.0), "swap_delta_mb": max(sa["swap_delta_mb"] or 0.0, sr["swap_delta_mb"] or 0.0), "thermal_after": sr["thermal_after"]})
    write_json(RES_DIR / "raw_VF-LAB.json", rec)
    print(f"[vf-lab] COMPLETE total_audio={sa['elapsed_s']}s total_ren={sr['elapsed_s']}s rss={rec['peak_rss_gb']}GB therm={rec['thermal_after']}", flush=True)


if __name__ == "__main__":
    main()

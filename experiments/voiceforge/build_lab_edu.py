"""Phase 12B: Educational Render Sandbox Twin (`VF-LAB_edu.mp4`) — Kavi Explains VoiceForge.

Answers all 6 required VoiceForge questions (plus the 7-question Render Sandbox format)
using real measured numbers loaded directly from `vf_benchmarks.json` and `raw_VF-LAB.json`!
Uses VoiceForge's new Kokoro Misaki pronunciation overrides so Kavi, Mira, LUFS, and viseme
are spoken accurately while captions stay 100% clean via DP script-forced alignment.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_iii.edu_composer import _write_quiet_research_bed

VF_DIR = Path(__file__).resolve().parent
EDU_DIR = VF_DIR / "edu_lab"
VID_DIR = VF_DIR / "videos"
RES_DIR = VF_DIR / "results"
W, H = 1080, 1920


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_spec(vb: dict, lab: dict) -> dict:
    kp = vb["vf01"]["kokoro_am_puck"]
    kh = vb["vf01"]["kokoro_af_heart"]
    qa = vb["vf01"]["qwen3_aiden"]
    p_raw = vb["vf03_pronunciation"]["raw"]["wer"]
    p_pat = vb["vf03_pronunciation"]["patched"]["wer"]
    lufs = lab["qa"].get("integrated_lufs")
    tp = lab["qa"].get("true_peak_dbfs")
    return {
        "edu_id": "VF-LAB_edu",
        "title": "Inside VoiceForge and CreatorOS Core",
        "segments": [
            {
                "id": "s1",
                "beat": "hook",
                "expression": "curious",
                "heading": "Why Fix Speech?",
                "text": "Default text to speech was calling Mira Myra, and Kavi Cavy. We built VoiceForge and CreatorOS Core to fix that locally.",
                "pause_after": 0.28,
            },
            {
                "id": "s2",
                "beat": "comparison",
                "expression": "neutral",
                "heading": "How Local TTS Works",
                "text": f"Text turns into phonemes, then into waveforms on Apple M4. Kokoro ran at {kp['standard_rtf']:.2f} real time factor, while Qwen3-TTS took {qa['standard_rtf']:.2f}.",
                "pause_after": 0.28,
            },
            {
                "id": "s3",
                "beat": "IDENTITY",
                "expression": "happy",
                "heading": "Voice Identity & IPA",
                "text": f"CreatorOS Core locks Kavi to am_puck and Mira to af_heart, with inline phoneme overrides dropping pronunciation error from {p_raw:.2f} to {p_pat:.2f}.",
                "pause_after": 0.28,
            },
            {
                "id": "s4",
                "beat": "EMOTION",
                "expression": "surprised",
                "heading": "Honest Emotion Control",
                "text": "We never fake emotion with pitch shifts. Kokoro uses phrasing only, while Qwen3-TTS natively steers all ten moods using text instructions.",
                "pause_after": 0.28,
            },
            {
                "id": "s5",
                "beat": "SYNC",
                "expression": "neutral",
                "heading": "Speech to Animation",
                "text": "Every dialogue event flows through one shared Core timeline into nine espeak-ng visemes, keeping listening mouths closed with zero speech overlap.",
                "pause_after": 0.28,
            },
            {
                "id": "s6",
                "beat": "results",
                "expression": "happy",
                "heading": "Measured Lab Results",
                "text": f"Our laboratory scene mastered cleanly at {lufs} LUFS and {tp} dBTP. Full human listening review is still pending before final lock.",
                "pause_after": 0.35,
            },
        ],
        "metric_bars": [
            ("Kokoro RTF", float(kp["standard_rtf"]), "x", (71, 216, 220)),
            ("Mira RTF", float(kh["standard_rtf"]), "x", (112, 238, 156)),
            ("Qwen3 RTF", float(qa["standard_rtf"]), "x", (255, 189, 89)),
            ("Pron WER Raw", float(p_raw), "", (244, 120, 120)),
            ("Pron WER Fix", float(p_pat), "", (112, 238, 156)),
        ],
        "qa_notes": {
            "Problem": "Default TTS mispronounced Kavi & Mira and lacked a shared timeline tying audio, visemes, and captions.",
            "How TTS Works": "Text -> phonemes -> acoustic waveform locally on M4 (Kokoro-82M & Qwen3-TTS-0.6B, Apache-2.0).",
            "Voice Identity": "Versioned CharacterRegistry profiles lock Kavi (am_puck) and Mira (af_heart) + Misaki IPA overrides.",
            "Emotion Control": "Honest separation: Kokoro phrasing-only vs Qwen3-TTS native instruct conditioning across 10 emotions.",
            "Facial Sync": "Core TimelineEngine + EventBus feed cached 9-viseme espeak-ng tracks directly to MotionForge V.",
            "Results & Limits": f"{lab['duration_s']}s lab demo, 0 overlaps, {lufs} LUFS / {tp} dBTP. Human listening sign-off pending.",
        },
    }


def _narrate() -> None:
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments
    from creatoros.voiceforge.alignment import align_script_to_whisper_dp
    from creatoros.voiceforge.pronunciation import PronunciationEngine

    vb = json.loads((RES_DIR / "vf_benchmarks.json").read_text(encoding="utf-8"))
    lab = json.loads((RES_DIR / "raw_VF-LAB.json").read_text(encoding="utf-8"))
    spec = _build_spec(vb, lab)
    EDU_DIR.mkdir(parents=True, exist_ok=True)
    pe = PronunciationEngine()
    voice = VoiceProfile(name="kavi_vf_edu", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.01)

    tts_segs = []
    for s in spec["segments"]:
        tts_txt, _ = pe.prepare(s["text"], provider="kokoro")
        tts_segs.append({"id": s["id"], "narration": tts_txt, "pause_after": float(s["pause_after"])})
    (EDU_DIR / "script.txt").write_text("\n\n".join(f"[{s['beat']}] {s['text']}" for s in spec["segments"]) + "\n", encoding="utf-8")
    tts_man = synthesize_project_segments(tts_segs, voice, EDU_DIR / "tts", device="mps", timeout=240.0)

    offset = 0.0
    seg_timings, wav_list, dp_words = [], [], []
    for s_cfg, s_out in zip(spec["segments"], tts_man["segments"]):
        dur = float(s_out["duration"])
        raw_asr = align_segments_words([{"id": s_cfg["id"], "wav_path": s_out["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in raw_asr]
        dp_words.extend(align_script_to_whisper_dp(s_cfg["text"], shifted, offset, dur))
        seg_timings.append({
            "id": s_cfg["id"], "beat": s_cfg["beat"], "expression": s_cfg["expression"],
            "heading": s_cfg["heading"], "text": s_cfg["text"],
            "start_s": round(offset, 3), "end_s": round(offset + dur, 3), "duration_s": round(dur, 3), "wav_path": s_out["wav_path"],
        })
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset, 3)  # match narration_full.wav & audio_master.m4a exactly (zero BrokenPipeError!)
    full_wav = EDU_DIR / "narration_full.wav"
    lst = EDU_DIR / "concat.txt"
    lst.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wav_list) + "\n", encoding="utf-8")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav)], check=True, timeout=60)
    lst.unlink(missing_ok=True)

    srt_p, ass_p = EDU_DIR / "subtitles.srt", EDU_DIR / "subtitles.ass"
    write_srt_and_ass(dp_words, srt_p, ass_p, EDU_DIR / "alignment.json", width=W, height=H, font_name="DM Sans", font_size=52, style="pill")

    # Reusable VoiceForge AudioEnhancer mastering (preserves narration_full.wav untouched!)
    from creatoros.voiceforge.audio_enhance import MasteringConfig, master_audio
    bed_w = EDU_DIR / "bed.tmp.wav"
    _write_quiet_research_bed(bed_w, total_dur)
    master_m4a = EDU_DIR / "audio_master.m4a"
    m_info = master_audio(full_wav, master_m4a, bgm_wav=bed_w, config=MasteringConfig(target_lufs=-14.6, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.10))
    bed_w.unlink(missing_ok=True)

    write_json(EDU_DIR / "audio_config.json", {"edu_id": "VF-LAB_edu", "provider": "kokoro", "voice_id": "am_puck", "pronunciation": "VoiceForge Misaki IPA", "subtitle_mode": "dp_script_forced_whisper", "license": "Apache-2.0", "duration_s": total_dur, "word_count": len(dp_words), "mastering": m_info})
    write_json(EDU_DIR / "narration_plan.json", {"edu_id": "VF-LAB_edu", "total_duration_s": total_dur, "narration_wav": str(full_wav), "audio_master_m4a": str(master_m4a), "srt_path": str(srt_p), "ass_path": str(ass_p), "script_path": str(EDU_DIR / "script.txt"), "audio_config_path": str(EDU_DIR / "audio_config.json"), "segments": seg_timings, "words": dp_words})
    write_json(EDU_DIR / "storyboard.json", {"edu_id": "VF-LAB_edu", "title": spec["title"], "duration_s": total_dur, "segments": seg_timings, "metric_bars": [{"label": l, "value": v, "unit": u, "color_rgb": list(c)} for l, v, u, c in spec["metric_bars"]]})
    (EDU_DIR / "explanation.md").write_text("\n".join([f"# VF-LAB_edu — {spec['title']}", ""] + [f"- **{k}:** {v}" for k, v in spec["qa_notes"].items()]) + "\n", encoding="utf-8")
    write_json(EDU_DIR / "licenses.json", {"edu_id": "VF-LAB_edu", "status": "COMMERCIAL_SAFE", "components": {"artwork": "flux2-klein-4b-mflux-q4 (Apache-2.0)", "voices": "Kokoro-82M am_puck + af_heart; Qwen3-TTS-0.6B benchmarked (Apache-2.0)", "g2p": "espeak-ng 1.52.0 CLI", "alignment": "faster-whisper tiny.en / small (MIT)", "font": "DM Sans (SIL OFL 1.1)", "code_and_audio": "Original CreatorOS MIT/CC0"}})
    print(f"[vf-edu-narr] DONE dur={total_dur}s words={len(dp_words)} lufs={m_info['master_stats']['integrated_lufs']} tp={m_info['master_stats']['true_peak_dbtp']}", flush=True)


def _render() -> None:
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.edu_composer import render_educational_video

    vb = json.loads((RES_DIR / "vf_benchmarks.json").read_text(encoding="utf-8"))
    lab = json.loads((RES_DIR / "raw_VF-LAB.json").read_text(encoding="utf-8"))
    spec = _build_spec(vb, lab)
    pack = load_character_pack("kavi")
    out_mp4 = VID_DIR / "VF-LAB_edu.mp4"
    res = render_educational_video(
        edu_id="VF-LAB_edu",
        title=spec["title"],
        raw_mp4=VID_DIR / "VF-LAB.mp4",
        edu_dir=EDU_DIR,
        pack=pack,
        metric_bars=spec["metric_bars"],
        question_answers=spec["qa_notes"],
        out_mp4=out_mp4,
        sheet_path=RES_DIR / "sheet_VF-LAB_edu.jpg",
        eco_id="eco_4gb",
    )
    res["sha256"] = _sha256(out_mp4)
    res["file_size_bytes"] = out_mp4.stat().st_size
    write_json(RES_DIR / "edu_VF-LAB.json", res)
    print(f"[vf-edu-ren] DONE dur={res['duration_s']}s qa={res['qa']['passed']} lufs={res['qa'].get('integrated_lufs')} tp={res['qa'].get('true_peak_dbfs')}", flush=True)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--narrate", action="store_true")
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    if args.narrate:
        _narrate(); return
    if args.render:
        _render(); return

    eco = load_active_eco_profile("eco_4gb")
    py_c = str(ROOT_DIR / ".venv-core" / "bin" / "python")
    py_m = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    sn = run_timed_subprocess(wrap_command([py_c, "-m", "experiments.voiceforge.build_lab_edu", "--narrate"], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=420.0)
    if sn["returncode"] != 0:
        raise RuntimeError(f"VF edu narrate failed: {sn['stderr'][-900:]}")
    sr = run_timed_subprocess(wrap_command([py_m, "-m", "experiments.voiceforge.build_lab_edu", "--render"], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
    if sr["returncode"] != 0:
        raise RuntimeError(f"VF edu render failed: {sr['stderr'][-900:]}")
    rec = json.loads((RES_DIR / "edu_VF-LAB.json").read_text(encoding="utf-8"))
    rec.update({"narrate_time_s": sn["elapsed_s"], "render_total_time_s": sr["elapsed_s"], "peak_rss_gb": max(sn["peak_rss_gb"] or 0.0, sr["peak_rss_gb"] or 0.0), "swap_delta_mb": max(sn["swap_delta_mb"] or 0.0, sr["swap_delta_mb"] or 0.0), "thermal_after": sr["thermal_after"]})
    write_json(RES_DIR / "edu_VF-LAB.json", rec)
    print(f"[vf-edu] COMPLETE narr={sn['elapsed_s']}s ren={sr['elapsed_s']}s rss={rec['peak_rss_gb']}GB qa={rec['qa']['passed']}", flush=True)


if __name__ == "__main__":
    main()

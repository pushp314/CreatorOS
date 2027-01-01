"""MotionForge V Educational Twin Suite Runner (`MF5-A_edu` .. `MF5-K_edu`).

Upgrades MF4's proportional script-forced alignment to **DP token matching**
(`align_script_to_whisper_dp`) — preserving 100% clean original script text (0 ASR typos!)
while locking matched words directly to real Whisper timestamps!
Reuses `experiments.motionforge_iii.edu_composer.render_educational_video()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import List, Optional

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_iii.edu_composer import _write_quiet_research_bed
from experiments.motionforge_iii.voice_and_face import normalize_for_tts
from experiments.motionforge_v.lip_sync import align_script_to_whisper_dp
from experiments.motionforge_v.mf5_edu_scripts import build_mf5_edu_specs

MF5_DIR = Path(__file__).resolve().parent
EDU_DIR = MF5_DIR / "edu"
OUT_DIR = MF5_DIR / "videos"
RES_DIR = MF5_DIR / "results"
AUD_DIR = RES_DIR / "audio"
W, H = 1080, 1920


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _narrate_worker(exp_id: str) -> None:
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments

    core_b = json.loads((RES_DIR / "benchmarks_core.json").read_text(encoding="utf-8"))
    c_man = json.loads((AUD_DIR / "mf5c" / "manifest.json").read_text(encoding="utf-8"))
    g_man = json.loads((AUD_DIR / "mf5g" / "manifest.json").read_text(encoding="utf-8"))
    spec = next(s for s in build_mf5_edu_specs(core_b, c_man, g_man) if s["exp_id"] == exp_id)
    out_d = EDU_DIR / exp_id
    out_d.mkdir(parents=True, exist_ok=True)
    voice = VoiceProfile(name="kavi_edu_v5", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.02)

    tts_segs = [{"id": s["id"], "narration": normalize_for_tts(s["text"]), "pause_after": float(s.get("pause_after", 0.24))} for s in spec["segments"]]
    (out_d / "script.txt").write_text("\n\n".join(f"[{s['beat']}] {s['text']}" for s in spec["segments"]) + "\n", encoding="utf-8")
    tts_man = synthesize_project_segments(tts_segs, voice, out_d / "tts", device="mps", timeout=240.0)

    offset = 0.0
    seg_timings, wav_list, dp_words = [], [], []
    for s_cfg, s_out in zip(spec["segments"], tts_man["segments"]):
        dur = float(s_out["duration"])
        raw_asr = align_segments_words([{"id": s_cfg["id"], "wav_path": s_out["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted_asr = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in raw_asr]
        dp_words.extend(align_script_to_whisper_dp(s_cfg["text"], shifted_asr, offset, dur))
        seg_timings.append({
            "id": s_cfg["id"], "beat": s_cfg["beat"], "expression": s_cfg.get("expression", "neutral"),
            "heading": s_cfg.get("heading", ""), "text": s_cfg["text"],
            "start_s": round(offset, 3), "end_s": round(offset + dur, 3), "duration_s": round(dur, 3), "wav_path": s_out["wav_path"],
        })
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset + 0.6, 3)
    full_wav = out_d / "narration_full.wav"
    lst = out_d / "concat.txt"
    lst.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wav_list) + "\n", encoding="utf-8")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav)], check=True, timeout=60)
    lst.unlink(missing_ok=True)

    srt_p = out_d / "subtitles.srt"
    ass_p = out_d / "subtitles.ass"
    write_srt_and_ass(dp_words, srt_p, ass_p, out_d / "alignment.json", width=W, height=H, font_name="DM Sans", font_size=52, style="pill")

    # Two-pass loudnorm mastering (-14.5 LUFS, alimiter=0.76 -> <= -1.2 dBTP!)
    master_m4a = out_d / "audio_master.m4a"
    bed_w, mix_w = out_d / "bed.tmp.wav", out_d / "mix.tmp.wav"
    _write_quiet_research_bed(bed_w, total_dur)
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(bed_w), "-i", str(full_wav), "-filter_complex", f"[0:a]volume=0.10,aresample={AUDIO_SAMPLE_RATE}[bg];[1:a]aresample={AUDIO_SAMPLE_RATE},apad[vo];[bg][vo]amix=inputs=2:duration=first:dropout_transition=0[out]", "-map", "[out]", "-t", f"{total_dur:.3f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", str(mix_w)], check=True, timeout=60)
    p1 = subprocess.run([resolve_ffmpeg(), "-hide_banner", "-y", "-i", str(mix_w), "-af", "loudnorm=I=-14.5:TP=-2.0:LRA=11:print_format=json", "-f", "null", "-"], capture_output=True, text=True, check=True, timeout=60)
    st = json.loads(re.search(r"\{[\s\S]*?\}", p1.stderr).group(0))
    af = f"loudnorm=I=-14.5:TP=-2.0:LRA=11:measured_I={st['input_i']}:measured_TP={st['input_tp']}:measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']}:linear=true,alimiter=limit=0.76:level=disabled"
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(mix_w), "-af", af, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(master_m4a)], check=True, timeout=60)
    bed_w.unlink(missing_ok=True); mix_w.unlink(missing_ok=True)

    (out_d / "audio_config.json").write_text(json.dumps({"edu_id": f"{exp_id}_edu", "provider": "kokoro", "voice_id": "am_puck", "subtitle_mode": "dp_script_forced_whisper", "license": "Apache-2.0", "target_lufs": -14.5, "true_peak_limit": 0.76, "duration_s": total_dur, "word_count": len(dp_words)}, indent=2) + "\n", encoding="utf-8")
    (out_d / "narration_plan.json").write_text(json.dumps({"edu_id": f"{exp_id}_edu", "total_duration_s": total_dur, "narration_wav": str(full_wav), "audio_master_m4a": str(master_m4a), "srt_path": str(srt_p), "ass_path": str(ass_p), "script_path": str(out_d / "script.txt"), "audio_config_path": str(out_d / "audio_config.json"), "segments": seg_timings, "words": dp_words}, indent=2) + "\n", encoding="utf-8")
    (out_d / "storyboard.json").write_text(json.dumps({"edu_id": f"{exp_id}_edu", "title": spec["title"], "tag2": spec["tag2"], "duration_s": total_dur, "segments": seg_timings, "metric_bars": [{"label": l, "value": v, "unit": u, "color_rgb": list(c)} for l, v, u, c in spec["metric_bars"]]}, indent=2) + "\n", encoding="utf-8")
    (out_d / "explanation.md").write_text("\n".join([f"# {exp_id} — {spec['title']}", "", "## 8-Question Research Breakdown", ""] + [f"- **{q}:** {a}" for q, a in spec["qa_notes"].items()]) + "\n", encoding="utf-8")
    (out_d / "licenses.json").write_text(json.dumps({"edu_id": f"{exp_id}_edu", "status": "COMMERCIAL_SAFE", "components": {"artwork": "flux2-klein-4b-mflux-q4 (Apache-2.0)", "voices": "Kokoro-82M am_puck + af_heart; Qwen3-TTS-0.6B aiden in MF5-G (Apache-2.0)", "g2p": "espeak-ng 1.52.0 (CLI read-only)", "alignment": "faster-whisper tiny.en (MIT, timing only — DP clean script text displayed)", "font": "DM Sans (SIL OFL 1.1)", "code_and_sfx": "Original CreatorOS MIT/CC0"}}, indent=2) + "\n", encoding="utf-8")
    print(f"[edu-v5-narr] DONE {exp_id}: dur={total_dur}s words={len(dp_words)}", flush=True)


def _render_worker(exp_id: str) -> None:
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.edu_composer import render_educational_video

    core_b = json.loads((RES_DIR / "benchmarks_core.json").read_text(encoding="utf-8"))
    c_man = json.loads((AUD_DIR / "mf5c" / "manifest.json").read_text(encoding="utf-8"))
    g_man = json.loads((AUD_DIR / "mf5g" / "manifest.json").read_text(encoding="utf-8"))
    spec = next(s for s in build_mf5_edu_specs(core_b, c_man, g_man) if s["exp_id"] == exp_id)
    pack = load_character_pack("kavi")
    out_mp4 = OUT_DIR / f"{exp_id}_edu.mp4"
    res = render_educational_video(
        edu_id=f"{exp_id}_edu", title=spec["title"], raw_mp4=OUT_DIR / f"{exp_id}.mp4",
        edu_dir=EDU_DIR / exp_id, pack=pack, metric_bars=spec["metric_bars"],
        question_answers=spec["qa_notes"], out_mp4=out_mp4, sheet_path=RES_DIR / f"sheet_{exp_id}_edu.jpg", eco_id="eco_4gb",
    )
    res["sha256"] = _sha256(out_mp4)
    res["file_size_bytes"] = out_mp4.stat().st_size
    write_json(RES_DIR / f"edu_{exp_id}.json", res)
    print(f"[edu-v5-ren] DONE {exp_id}: dur={res['duration_s']}s qa={res['qa']['passed']} lufs={res['qa'].get('integrated_lufs')} tp={res['qa'].get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--narrate", default="")
    p.add_argument("--render", default="")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()
    if args.narrate:
        _narrate_worker(args.narrate); return
    if args.render:
        _render_worker(args.render); return

    ids = args.only or [f"MF5-{c}" for c in "ABCDEFGHIJK"]
    eco = load_active_eco_profile("eco_4gb")
    py_c = str(ROOT_DIR / ".venv-core" / "bin" / "python")
    py_m = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    eb_p = RES_DIR / "edu_benchmarks.json"
    all_e = json.loads(eb_p.read_text(encoding="utf-8")) if eb_p.is_file() else {"suite": "MotionForge V Edu", "experiments": {}}
    for eid in ids:
        print(f"[mf5-edu] Narrating {eid} (.venv-core, DP script-forced)...", flush=True)
        sn = run_timed_subprocess(wrap_command([py_c, "-m", "experiments.motionforge_v.run_mf5_edu", "--narrate", eid], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=420.0)
        if sn["returncode"] != 0:
            raise RuntimeError(f"Narrate failed for {eid}: {sn['stderr'][-800:]}")
        print(f"[mf5-edu] Rendering {eid}_edu (.venv-mflux, VideoToolbox)...", flush=True)
        sr = run_timed_subprocess(wrap_command([py_m, "-m", "experiments.motionforge_v.run_mf5_edu", "--render", eid], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if sr["returncode"] != 0:
            raise RuntimeError(f"Render failed for {eid}: {sr['stderr'][-800:]}")
        rec = json.loads((RES_DIR / f"edu_{eid}.json").read_text(encoding="utf-8"))
        rec.update({"narrate_time_s": sn["elapsed_s"], "render_total_time_s": sr["elapsed_s"], "peak_rss_gb": max(sn["peak_rss_gb"] or 0.0, sr["peak_rss_gb"] or 0.0), "swap_delta_mb": max(sn["swap_delta_mb"] or 0.0, sr["swap_delta_mb"] or 0.0), "thermal_after": sr["thermal_after"]})
        all_e["experiments"][eid] = rec
        write_json(eb_p, all_e)
        print(f"[mf5-edu] RECORDED {eid}_edu: narr={sn['elapsed_s']}s ren={sr['elapsed_s']}s rss={rec['peak_rss_gb']}GB qa={rec['qa']['passed']}", flush=True)


if __name__ == "__main__":
    main()

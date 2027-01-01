"""MotionForge IV Educational Video Composer (`edu_composer_v4.py`).

Reuses MotionForge III's verified Render Sandbox blueprint template, Kokoro-82M voice pipeline,
Kavi lip-synced talking presenter, and `-14.5 LUFS` / `alimiter=0.76` mastering — WITH ONE
MAJOR UPGRADE fixing MotionForge III Lesson #25:
  **Script-Forced Subtitle Alignment!**
  Uses `faster-whisper tiny.en` strictly to obtain word timing anchors per segment, while
  displaying the EXACT original clean script words in `.srt`, `.ass`, AND burned mobile pills
  (eliminating ASR typos like `"Cavie"`, `"QN3TTS"`, `"without her bulge"`, `"3 -quarter"`!).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge_iii.character_pack import CharacterPack
from experiments.motionforge_iii.edu_composer import _write_quiet_research_bed, _wrap_text
from experiments.motionforge_iii.voice_and_face import (
    FaceState,
    build_viseme_track,
    draw_face_overlay_on_head,
    generate_blink_schedule,
    normalize_for_tts,
)

W, H, FPS = 1080, 1920, 30


def _force_script_words_to_whisper_span(script_text: str, asr_words: List[dict], start_offset: float, seg_dur: float) -> List[dict]:
    """Map clean original script words proportionally onto Whisper's detected speech window!"""
    clean_tokens = [tok for tok in script_text.strip().split() if tok]
    if not clean_tokens:
        return []
    if asr_words:
        t0 = max(start_offset, float(asr_words[0]["start"]))
        t1 = min(start_offset + seg_dur, max(t0 + 0.35, float(asr_words[-1]["end"])))
    else:
        t0 = start_offset + 0.05
        t1 = max(t0 + 0.35, start_offset + seg_dur - 0.15)
    # Weight each word duration slightly by character length (more natural than uniform!)
    weights = [max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", tok)))) + (2.5 if tok.endswith((",", ".", "?", "!")) else 0.0) for tok in clean_tokens]
    total_w = sum(weights)
    span = max(0.3, t1 - t0)
    out = []
    cur = t0
    for tok, wt in zip(clean_tokens, weights):
        wd = span * (wt / total_w)
        out.append({"word": tok, "start": round(cur, 3), "end": round(cur + wd, 3)})
        cur += wd
    return out


def prepare_edu_v4_narration(
    *,
    edu_id: str,
    script_segments: List[dict],
    out_dir: Path,
    voice_profile: VoiceProfile,
    pronunciation_map: Optional[dict] = None,
    device: str = "mps",
) -> dict:
    """Runs inside `.venv-core`! Synthesizes WAVs FIRST, aligns timing, writes CLEAN script SRT/ASS."""
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments

    out_dir.mkdir(parents=True, exist_ok=True)
    tts_segs = []
    raw_lines = []
    for seg in script_segments:
        raw_t = seg["text"].strip()
        raw_lines.append(f"[{seg['beat']}] {raw_t}")
        tts_segs.append({
            "id": seg["id"],
            "narration": normalize_for_tts(raw_t, pronunciation_map),
            "pause_after": float(seg.get("pause_after", 0.25)),
        })

    script_txt = out_dir / "script.txt"
    script_txt.write_text("\n\n".join(raw_lines) + "\n", encoding="utf-8")

    tts_manifest = synthesize_project_segments(tts_segs, voice_profile, out_dir / "tts", device=device, timeout=240.0)

    offset = 0.0
    seg_timings = []
    wav_list = []
    forced_words: List[dict] = []
    for s_cfg, s_out in zip(script_segments, tts_manifest["segments"]):
        dur = float(s_out["duration"])
        # Align each segment independently so Whisper bounds speech start/end accurately!
        asr_seg = align_segments_words([{"id": s_cfg["id"], "wav_path": s_out["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted_asr = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in asr_seg]
        forced_words.extend(_force_script_words_to_whisper_span(s_cfg["text"], shifted_asr, offset, dur))
        seg_timings.append({
            "id": s_cfg["id"], "beat": s_cfg["beat"], "expression": s_cfg.get("expression", "neutral"),
            "heading": s_cfg.get("heading", ""), "caption_note": s_cfg.get("caption_note", ""),
            "text": s_cfg["text"], "start_s": round(offset, 3), "end_s": round(offset + dur, 3),
            "duration_s": round(dur, 3), "wav_path": s_out["wav_path"],
        })
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset + 0.6, 3)
    full_wav = out_dir / "narration_full.wav"
    concat_txt = out_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wav_list) + "\n", encoding="utf-8")
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav),
    ], check=True, timeout=60)
    concat_txt.unlink(missing_ok=True)

    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    write_srt_and_ass(forced_words, srt_path, ass_path, out_dir / "alignment.json", width=W, height=H, font_name="DM Sans", font_size=52, style="pill")

    # Two-pass loudnorm mastering (-14.5 LUFS, alimiter=0.76 -> <= -1.2 dBTP!)
    master_m4a = out_dir / "audio_master.m4a"
    bed_wav = out_dir / "bed_tmp.wav"
    mixed_wav = out_dir / "mix_tmp.wav"
    _write_quiet_research_bed(bed_wav, total_dur)
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(bed_wav), "-i", str(full_wav),
        "-filter_complex", f"[0:a]volume=0.10,aresample={AUDIO_SAMPLE_RATE}[bg];[1:a]aresample={AUDIO_SAMPLE_RATE},apad[vo];[bg][vo]amix=inputs=2:duration=first:dropout_transition=0[out]",
        "-map", "[out]", "-t", f"{total_dur:.3f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", str(mixed_wav),
    ], check=True, timeout=60)
    p1 = subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-y", "-i", str(mixed_wav),
        "-af", "loudnorm=I=-14.5:TP=-2.0:LRA=11:print_format=json", "-f", "null", "-",
    ], capture_output=True, text=True, check=True, timeout=60)
    m = re.search(r"\{[\s\S]*?\}", p1.stderr)
    assert m
    st = json.loads(m.group(0))
    af = f"loudnorm=I=-14.5:TP=-2.0:LRA=11:measured_I={st['input_i']}:measured_TP={st['input_tp']}:measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']}:linear=true,alimiter=limit=0.76:level=disabled"
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(mixed_wav),
        "-af", af, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(master_m4a),
    ], check=True, timeout=60)
    bed_wav.unlink(missing_ok=True)
    mixed_wav.unlink(missing_ok=True)

    audio_cfg = {
        "edu_id": edu_id, "provider": voice_profile.provider, "voice_id": voice_profile.voice_id,
        "subtitle_mode": "script_forced_whisper_span", "license": "Apache-2.0",
        "target_lufs": -14.5, "true_peak_limit": 0.76, "bgm_gain": 0.10, "duration_s": total_dur, "word_count": len(forced_words),
    }
    (out_dir / "audio_config.json").write_text(json.dumps(audio_cfg, indent=2) + "\n", encoding="utf-8")
    plan = {
        "edu_id": edu_id, "total_duration_s": total_dur, "narration_wav": str(full_wav),
        "audio_master_m4a": str(master_m4a), "srt_path": str(srt_path), "ass_path": str(ass_path),
        "script_path": str(script_txt), "audio_config_path": str(out_dir / "audio_config.json"),
        "segments": seg_timings, "words": forced_words,
    }
    (out_dir / "narration_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan

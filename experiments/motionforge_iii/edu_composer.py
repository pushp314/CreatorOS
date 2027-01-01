"""Reusable Educational Research Video Composer (`edu_composer.py`, Phase 10).

Character-agnostic Render Sandbox template (`1080x1920`, `30 FPS`, Cyan/Amber on `#101C25`,
`DM Sans`, ASCII `Delta` only — zero missing glyph boxes!).

Enforces the NARRATION-FIRST workflow:
1. Normalize script using `character_pack` pronunciation rules.
2. Synthesize voiceover WAV (Kokoro-82M or Qwen3-TTS, Apache-2.0) FIRST.
3. Align exact word timestamps via `faster-whisper tiny.en` (`.venv-core`).
4. Build frame-synced `.srt` + `.ass` subtitles + 8-viseme mouth-shape track + blink track.
5. Render animated educational video (`30–60s`) combining:
   - Hook question over live motion clip
   - Visual algorithm diagram / baseline-vs-improved comparison viewport (actual raw benchmark!)
   - Animated Kavi (or any character) talking presenter corner inset with real lip-sync & expressions!
   - Measured benchmark bar chart (real JSON values — never fabricated!)
   - Conclusion + honest limitation + subtle Render Sandbox branding
6. Save complete sidecar package (`script.txt`, `storyboard.json`, `explanation.md`, `subtitles.srt`,
   `audio_config.json`, `licenses.json`) and master audio strictly to `-16..-14 LUFS`, `<= -1.0 dBTP`.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import AUDIO_SAMPLE_RATE, BT709_VIDEO_FILTER, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command
from experiments.motionforge_iii.character_pack import CharacterPack
from experiments.motionforge_iii.voice_and_face import (
    FaceState,
    build_viseme_track,
    draw_face_overlay_on_head,
    generate_blink_schedule,
    normalize_for_tts,
)

W, H, FPS = 1080, 1920, 30
CORE_PY = ROOT_DIR / ".venv-core" / "bin" / "python"


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def prepare_narration_assets(
    *,
    edu_id: str,
    script_segments: List[dict],
    out_dir: Path,
    voice_profile: VoiceProfile,
    pronunciation_map: Optional[dict] = None,
    device: str = "mps",
) -> dict:
    """Runs inside `.venv-core`! Synthesizes WAVs FIRST, aligns words, writes SRT/ASS/viseme JSON."""
    from creatoros.subtitles import write_srt_and_ass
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

    # Write human-readable narration script
    script_txt = out_dir / "script.txt"
    script_txt.write_text("\n\n".join(raw_lines) + "\n", encoding="utf-8")

    # Synthesize via isolated TTS worker
    tts_dir = out_dir / "tts"
    tts_manifest = synthesize_project_segments(tts_segs, voice_profile, tts_dir, device=device, timeout=240.0)

    # Build timeline of segment starts/ends
    offset = 0.0
    seg_timings = []
    wav_list = []
    for s_cfg, s_out in zip(script_segments, tts_manifest["segments"]):
        dur = float(s_out["duration"])
        seg_timings.append({
            "id": s_cfg["id"],
            "beat": s_cfg["beat"],
            "expression": s_cfg.get("expression", "neutral"),
            "heading": s_cfg.get("heading", ""),
            "caption_note": s_cfg.get("caption_note", ""),
            "text": s_cfg["text"],
            "start_s": round(offset, 3),
            "end_s": round(offset + dur, 3),
            "duration_s": round(dur, 3),
            "wav_path": s_out["wav_path"],
        })
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset + 0.6, 3)  # small clean tail hold

    # Concat all segment WAVs cleanly into one master narration WAV
    full_wav = out_dir / "narration_full.wav"
    concat_txt = out_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wav_list) + "\n", encoding="utf-8")
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav),
    ], check=True, timeout=60)
    concat_txt.unlink(missing_ok=True)

    # Align words per segment with faster-whisper tiny.en (accurate timing, zero hallucination!)
    from creatoros.subtitles import align_segments_words
    words = align_segments_words(
        [{"id": st["id"], "wav_path": st["wav_path"], "duration": st["duration_s"]} for st in seg_timings],
        model_size="tiny.en", device="cpu", compute_type="int8",
    )

    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    align_json = out_dir / "alignment.json"
    write_srt_and_ass(words, srt_path, ass_path, align_json, width=W, height=H, font_name="DM Sans", font_size=52, style="pill")

    # Master audio with quiet gentle synth bed ducked under narration (-14.5 LUFS, <= -1.2 dBTP!)
    master_m4a = out_dir / "audio_master.m4a"
    bed_wav = out_dir / "bed_temp.wav"
    _write_quiet_research_bed(bed_wav, total_dur)
    mixed_wav = out_dir / "mixed_temp.wav"
    fc = (
        f"[0:a]volume=0.11,aresample={AUDIO_SAMPLE_RATE}[bg];"
        f"[1:a]aresample={AUDIO_SAMPLE_RATE},apad[vo];"
        f"[bg][vo]amix=inputs=2:duration=first:dropout_transition=0[out]"
    )
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(bed_wav), "-i", str(full_wav),
        "-filter_complex", fc, "-map", "[out]", "-t", f"{total_dur:.3f}",
        "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", str(mixed_wav),
    ], check=True, timeout=60)
    p1 = subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-y", "-i", str(mixed_wav),
        "-af", "loudnorm=I=-14.5:TP=-2.0:LRA=11:print_format=json", "-f", "null", "-",
    ], capture_output=True, text=True, check=True, timeout=60)
    m = re.search(r"\{[\s\S]*?\}", p1.stderr)
    assert m, f"loudnorm pass 1 failed: {p1.stderr[-400:]}"
    st = json.loads(m.group(0))
    af = (
        f"loudnorm=I=-14.5:TP=-2.0:LRA=11:"
        f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
        f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
        f"offset={st['target_offset']}:linear=true,alimiter=limit=0.76:level=disabled"
    )
    subprocess.run([
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(mixed_wav),
        "-af", af, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(master_m4a),
    ], check=True, timeout=60)
    bed_wav.unlink(missing_ok=True)
    mixed_wav.unlink(missing_ok=True)

    audio_cfg = {
        "edu_id": edu_id,
        "provider": voice_profile.provider,
        "voice_id": voice_profile.voice_id,
        "speed": voice_profile.speed,
        "model": tts_manifest.get("model", voice_profile.provider),
        "license": "Apache-2.0",
        "target_lufs": -14.5,
        "true_peak_limit": 0.76,
        "bgm_gain": 0.11,
        "duration_s": total_dur,
        "word_count": len(words),
    }
    (out_dir / "audio_config.json").write_text(json.dumps(audio_cfg, indent=2) + "\n", encoding="utf-8")
    plan = {
        "edu_id": edu_id,
        "total_duration_s": total_dur,
        "narration_wav": str(full_wav),
        "audio_master_m4a": str(master_m4a),
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "script_path": str(script_txt),
        "audio_config_path": str(out_dir / "audio_config.json"),
        "segments": seg_timings,
        "words": words,
    }
    (out_dir / "narration_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def _write_quiet_research_bed(out_wav: Path, duration_s: float) -> None:
    """Gentle ambient harmonic pad (100% original procedural math, royalty-free, low distraction)."""
    import wave
    sr = AUDIO_SAMPLE_RATE
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Warm soft fifth chord (C3 + G3 + D4) with slow breathing amplitude
    lfo = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.14 * t)
    sig = (0.35 * np.sin(2.0 * math.pi * 130.81 * t) + 0.25 * np.sin(2.0 * math.pi * 196.00 * t) + 0.12 * np.sin(2.0 * math.pi * 293.66 * t)) * lfo
    # Gentle fade in/out
    fade = min(int(sr * 1.2), n // 4)
    if fade > 0:
        sig[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    pcm = np.clip(sig * 0.32 * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_educational_video(
    *,
    edu_id: str,
    title: str,
    raw_mp4: Path,
    edu_dir: Path,
    pack: CharacterPack,
    metric_bars: List[Tuple[str, float, str, Tuple[int, int, int]]],
    question_answers: Dict[str, str],
    out_mp4: Path,
    sheet_path: Path,
    eco_id: str = "eco_4gb",
) -> dict:
    """Runs inside `.venv-mflux` (OpenCV + Pillow)! Reads `narration_plan.json` + loops `raw_mp4`."""
    import cv2
    from experiments.motionforge_ii.compositor import get_font
    from experiments.motionforge_iii.mf3_render import PAL

    plan = json.loads((edu_dir / "narration_plan.json").read_text(encoding="utf-8"))
    dur = float(plan["total_duration_s"])
    n_frames = max(1, int(round(dur * FPS)))
    words = plan["words"]
    segments = plan["segments"]
    narr_wav = Path(plan["narration_wav"])
    audio_m4a = Path(plan["audio_master_m4a"])

    # Load presenter head sprite for real lip-synced talking avatar inset!
    parts, _ = pack.load_parts()
    head_rgba = parts["head"]
    fa = pack.face_anchors.get("three_quarter")
    visemes, openness = build_viseme_track(words, narr_wav, n_frames, FPS)
    blinks = generate_blink_schedule(n_frames, FPS, seed=2027)

    # Pre-read raw benchmark frames resized cleanly for crisp centered viewport (`984x760`)
    cap = cv2.VideoCapture(str(raw_mp4))
    raw_frames: List[np.ndarray] = []
    vw, vh = 984, 960
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Preserve aspect ratio cleanly inside (vw, vh) with dark slate letterbox
        sh, sw = rgb.shape[:2]
        sc = min(vw / sw, vh / sh)
        nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
        res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((vh, vw, 3), (12, 22, 30), dtype=np.uint8)
        ox, oy = (vw - nw) // 2, (vh - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = res
        raw_frames.append(canvas)
    cap.release()
    if not raw_frames:
        raise RuntimeError(f"Could not read frames from raw benchmark: {raw_mp4}")

    # Active-word chunk lookup for crisp mobile subtitles
    def _subtitle_chunk(t_s: float) -> Tuple[str, str]:
        idx = -1
        for i, w in enumerate(words):
            if float(w["start"]) - 0.08 <= t_s <= float(w["end"]) + 0.14:
                idx = i
                break
        if idx < 0:
            return "", ""
        start = max(0, (idx // 4) * 4)
        chunk = words[start : start + 4]
        return " ".join(x["word"] for x in chunk), words[idx]["word"]

    # Save required Phase 10.3 sidecar docs
    storyboard = {
        "edu_id": edu_id,
        "title": title,
        "raw_source": str(raw_mp4.relative_to(ROOT_DIR)) if raw_mp4.is_relative_to(ROOT_DIR) else str(raw_mp4),
        "total_duration_s": dur,
        "shots": [
            {
                "beat": s["beat"], "start_s": s["start_s"], "end_s": s["end_s"],
                "heading": s["heading"], "expression": s["expression"],
                "visual": "Raw benchmark playback + live metric card + Kavi lip-synced presenter",
            }
            for s in segments
        ],
    }
    (edu_dir / "storyboard.json").write_text(json.dumps(storyboard, indent=2) + "\n", encoding="utf-8")
    expl_lines = [f"# {title} ({edu_id})\n"]
    for q, a in question_answers.items():
        expl_lines.append(f"**{q}**\n{a}\n")
    (edu_dir / "explanation.md").write_text("\n".join(expl_lines), encoding="utf-8")
    (edu_dir / "licenses.json").write_text(json.dumps({
        "character_artwork": pack.license,
        "tts_model": "Apache-2.0 (Kokoro-82M / Qwen3-TTS-0.6B local)",
        "alignment": "MIT (faster-whisper tiny.en)",
        "fonts": "SIL OFL 1.1 (DM Sans)",
        "audio_bed": "Original CreatorOS procedural synthesis (CC0/MIT)",
        "rendering": "Original CreatorOS pure Python/NumPy/OpenCV/Pillow (MIT)",
    }, indent=2) + "\n", encoding="utf-8")

    # Stream frames directly to FFmpeg h264_videotoolbox!
    eco = load_active_eco_profile(eco_id)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = wrap_command([
        resolve_ffmpeg(), *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "h264_videotoolbox", "-b:v", "4500k", "-maxrate", "6500k", "-bufsize", "9000k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], eco)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None

    # Pre-load fonts once
    f_brand = get_font(22, True)
    f_title = get_font(40, True)
    f_head = get_font(30, True)
    f_body = get_font(25, False)
    f_sub = get_font(46, True)
    f_small = get_font(20, True)

    sheet_idxs = {int(round(i * (n_frames - 1) / 7.0)): i for i in range(8)}
    tiles: List[np.ndarray] = [np.zeros((569, 320, 3), dtype=np.uint8) for _ in range(8)]
    # Check lip openness correlation with actual RMS!
    mouth_open_samples = []

    try:
        for i in range(n_frames):
            t = i / FPS
            seg = segments[-1]
            for s in segments:
                if float(s["start_s"]) <= t <= float(s["end_s"]) + 0.05:
                    seg = s
                    break

            frame = np.full((H, W, 3), PAL["bg"], dtype=np.uint8)
            # Subtle blueprint grid background
            for gx in range(0, W, 96):
                cv2.line(frame, (gx, 0), (gx, H), (24, 40, 50), 1)
            for gy in range(0, H, 96):
                cv2.line(frame, (0, gy), (W, gy), (24, 40, 50), 1)

            # Embedded raw benchmark viewport (y: 230..1190, x: 48..1032)
            rf = raw_frames[i % len(raw_frames)]
            frame[230 : 230 + vh, 48 : 48 + vw] = rf
            cv2.rectangle(frame, (46, 228), (50 + vw, 232 + vh), PAL["cyan"], 2)

            pil = Image.fromarray(frame, mode="RGB")
            d = ImageDraw.Draw(pil)

            # Minimal top branding bar (zero long intro!)
            d.text((52, 46), "RENDER SANDBOX  ·  CREATOROS RESEARCH", font=f_brand, fill=PAL["cyan"])
            d.text((870, 46), f"{seg['beat'].upper()}", font=f_brand, fill=PAL["amber"])
            d.line([(52, 82), (1028, 82)], fill=(45, 72, 86), width=2)
            title_lines = _wrap_text(d, title, f_title, 960)[:2]
            ty = 98
            for ln in title_lines:
                d.text((52, ty), ln, font=f_title, fill=PAL["light"])
                ty += 48

            # Progress bar along viewport bottom
            prog = min(1.0, max(0.0, t / max(0.1, dur)))
            d.rectangle([48, 230 + vh - 6, 48 + int(vw * prog), 230 + vh], fill=PAL["amber"])

            # Lower info band (y: 1214..1560) — swaps cleanly between beat heading & measured bars!
            d.rounded_rectangle([48, 1212, 780, 1488], radius=18, fill=(20, 34, 45), outline=(56, 86, 102), width=2)
            d.text((74, 1232), seg["heading"][:42] or seg["beat"].upper(), font=f_head, fill=PAL["amber"])
            if metric_bars and seg["beat"] in ("comparison", "results", "conclusion"):
                max_val = max(max(0.001, abs(v)) for _, v, _, _ in metric_bars)
                by = 1286
                for lbl, val, unit, col in metric_bars[:3]:
                    d.text((74, by), lbl[:24], font=f_small, fill=PAL["light"])
                    bar_w = int(round((abs(val) / max_val) * 320))
                    d.rounded_rectangle([310, by + 2, 310 + max(8, bar_w), by + 26], radius=6, fill=col)
                    d.text((642, by), f"{val:g} {unit}"[:12], font=f_small, fill=col)
                    by += 54
            else:
                note = seg.get("caption_note") or seg["text"]
                for k, ln in enumerate(_wrap_text(d, note, f_body, 678)[:4]):
                    d.text((74, 1288 + k * 38), ln, font=f_body, fill=PAL["light"])

            # Lip-synced talking Kavi presenter badge (bottom right of info band, clear of Shorts buttons!)
            bx, by, bs = 804, 1212, 228
            d.rounded_rectangle([bx, by, bx + bs, by + 276], radius=18, fill=(22, 38, 50), outline=PAL["cyan"], width=3)
            if fa is not None:
                fs = FaceState(
                    expression=str(seg.get("expression", "neutral")),
                    viseme=visemes[i],
                    mouth_open=float(openness[i]),
                    blink=float(blinks[i]),
                )
                mouth_open_samples.append(float(openness[i]))
                head_mod = draw_face_overlay_on_head(head_rgba, fa, fs)
                sc_h = 198.0 / head_mod.shape[0]
                nw_h = max(1, int(round(head_mod.shape[1] * sc_h)))
                nh_h = int(round(head_mod.shape[0] * sc_h))
                hp = Image.fromarray(head_mod, mode="RGBA").resize((nw_h, nh_h), Image.Resampling.LANCZOS)
                pil.paste(hp, (bx + (bs - nw_h) // 2, by + 18), hp)
            d.text((bx + 20, by + 236), f"{pack.display_name.upper()} · {visemes[i]}", font=f_small, fill=PAL["cyan"])

            # Mobile-readable pill subtitle (safe zone: y=1520, well above bottom UI!)
            sub_txt, _ = _subtitle_chunk(t)
            if sub_txt:
                sw_box = d.textbbox((0, 0), sub_txt, font=f_sub)
                tw, th = sw_box[2] - sw_box[0], sw_box[3] - sw_box[1]
                sx0 = max(48, (W - tw) // 2 - 28)
                sy0 = 1528
                d.rounded_rectangle([sx0, sy0, sx0 + tw + 56, sy0 + th + 30], radius=22, fill=(10, 16, 22), outline=(71, 216, 220), width=2)
                d.text((sx0 + 28, sy0 + 11), sub_txt, font=f_sub, fill=(255, 255, 255))

            # Subtle bottom watermark (above Shorts caption area)
            d.text((52, 1646), "github.com/pushp314/creatoros   ·   Measured local Apple M4 R&D", font=f_small, fill=PAL["label"])

            out_rgb = np.asarray(pil, dtype=np.uint8)
            proc.stdin.write(out_rgb.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(out_rgb, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed for {edu_id}: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    # Save 8-tile contact sheet
    rows = [np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]
    sheet = np.vstack(rows)
    Image.fromarray(sheet, mode="RGB").save(sheet_path, quality=90)
    qa = run_qa(out_mp4, min_duration=max(10.0, dur - 2.0), max_duration=dur + 3.0)
    return {
        "edu_id": edu_id,
        "video": str(out_mp4),
        "sheet": str(sheet_path),
        "duration_s": dur,
        "word_count": len(words),
        "mean_mouth_open": round(float(np.mean(mouth_open_samples)), 4) if mouth_open_samples else 0.0,
        "talking_frames_pct": round(100.0 * sum(1 for x in mouth_open_samples if x > 0.08) / max(1, len(mouth_open_samples)), 1),
        "qa": qa,
    }

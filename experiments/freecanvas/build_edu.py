"""Separate 30–60s Educational Breakdown Video for Project FreeCanvas (`FreeCanvas_EDU.mp4`).

Narrated clearly by Kavi (`kokoro/am_puck` + VoiceForge Misaki IPA + DP script-forced captions),
explaining: (1) what was built, (2) why Ukiyo-Noir was chosen, (3) how procedural animation works,
(4) how 3 voices + original score/SFX were made, (5) how it rendered on M4, and (6) future upgrades.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, VoiceProfile, resolve_ffmpeg
from experiments.motionforge.metrics import write_json
from experiments.motionforge_iii.edu_composer import _write_quiet_research_bed

FC_DIR = Path(__file__).resolve().parent
EDU_DIR = FC_DIR / "edu"
VID_DIR = FC_DIR / "videos"
RES_DIR = FC_DIR / "results"
W, H, FPS = 1080, 1920, 30

SEGMENTS = [
    {"id": "s1", "beat": "hook", "heading": "1. What We Built", "text": "We built The Last Bell — an original 72-second supernatural anime short created entirely on an Apple M4 laptop with zero paid APIs.", "pause_after": 0.22},
    {"id": "s2", "beat": "style", "heading": "2. Why Ukiyo-Noir?", "text": "Instead of stiff pasted photos or smeared video AI, we invented Luminous Ukiyo-Noir: crisp angular cel silhouettes, bold ink lines, and dynamic rim lighting.", "pause_after": 0.22},
    {"id": "s3", "beat": "anim", "heading": "3. How the Animation Works", "text": "Every frame computes real two-bone IK limbs, cloth scarf waves, swinging bell physics, frozen rain particles, manga split panels, and two-frame impact flashes.", "pause_after": 0.22},
    {"id": "s4", "beat": "audio", "heading": "4. Voices, Music & SFX", "text": "Three distinct local voices play Rhea, Dev, and the echoing bell spirit in Hinglish with English subtitles, backed by an original synthesized koto, taiko, and bronze bell score.", "pause_after": 0.22},
    {"id": "s5", "beat": "render", "heading": "5. How It Rendered", "text": "Python streamed frames directly into Apple VideoToolbox H.264, mastered through VoiceForge sidechain ducking to broadcast-safe loudness.", "pause_after": 0.22},
    {"id": "s6", "beat": "next", "heading": "6. What Comes Next", "text": "Next upgrades include multi-angle character heads, hand-painted matte layers, and fuller native Hindi speech models when approved.", "pause_after": 0.24},
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _narrate() -> None:
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments
    from creatoros.voiceforge.alignment import align_script_to_whisper_dp
    from creatoros.voiceforge.audio_enhance import MasteringConfig, master_audio
    from creatoros.voiceforge.pronunciation import PronunciationEngine

    EDU_DIR.mkdir(parents=True, exist_ok=True)
    pe = PronunciationEngine()
    voice = VoiceProfile("kavi_fc_edu", "kokoro", "am_puck", 1.14, lang_code="a")
    tts_segs = []
    for s in SEGMENTS:
        t_in, _ = pe.prepare(s["text"], provider="kokoro")
        tts_segs.append({"id": s["id"], "narration": t_in, "pause_after": s["pause_after"]})
    (EDU_DIR / "script.txt").write_text("\n\n".join(f"[{s['beat'].upper()}] {s['text']}" for s in SEGMENTS) + "\n", encoding="utf-8")
    tts_man = synthesize_project_segments(tts_segs, voice, EDU_DIR / "tts", device="mps", timeout=240.0)

    offset = 0.0
    seg_timings, wav_list, dp_words = [], [], []
    for s_cfg, s_out in zip(SEGMENTS, tts_man["segments"]):
        dur = float(s_out["duration"])
        raw_asr = align_segments_words([{"id": s_cfg["id"], "wav_path": s_out["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in raw_asr]
        dp_words.extend(align_script_to_whisper_dp(s_cfg["text"], shifted, offset, dur))
        seg_timings.append({**s_cfg, "start_s": round(offset, 3), "end_s": round(offset + dur, 3), "duration_s": round(dur, 3), "wav_path": s_out["wav_path"]})
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset, 3)
    full_wav = EDU_DIR / "narration_full.wav"
    lst = EDU_DIR / "concat.txt"
    lst.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in wav_list) + "\n", encoding="utf-8")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav)], check=True, timeout=60)
    lst.unlink(missing_ok=True)
    write_srt_and_ass(dp_words, EDU_DIR / "subtitles.srt", EDU_DIR / "subtitles.ass", EDU_DIR / "alignment.json", width=W, height=H, font_name="DM Sans", font_size=52, style="pill")

    bed_w = EDU_DIR / "bed.tmp.wav"
    _write_quiet_research_bed(bed_w, total_dur)
    master_m4a = EDU_DIR / "audio_master.m4a"
    m_info = master_audio(full_wav, master_m4a, bgm_wav=bed_w, config=MasteringConfig(target_lufs=-14.6, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.10))
    bed_w.unlink(missing_ok=True)
    write_json(EDU_DIR / "narration_plan.json", {"total_duration_s": total_dur, "narration_wav": str(full_wav), "audio_master_m4a": str(master_m4a), "segments": seg_timings, "words": dp_words, "mastering": m_info})
    print(f"[fc-edu-narr] DONE dur={total_dur:.2f}s words={len(dp_words)} lufs={m_info['master_stats']['integrated_lufs']} tp={m_info['master_stats']['true_peak_dbtp']}", flush=True)


def _render() -> None:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from creatoros.qa import run_qa
    from experiments.motionforge_ii.compositor import get_font
    from experiments.motionforge_iii.mf3_render import PAL
    from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, render_face_on_head
    from experiments.motionforge_v.lip_sync import build_coarticulated_viseme_track
    from experiments.motionforge_v.run_mf5 import _paste_rgba

    plan = json.loads((EDU_DIR / "narration_plan.json").read_text(encoding="utf-8"))
    dur = float(plan["total_duration_s"])
    n_frames = int(round(dur * FPS))
    segs, words = plan["segments"], plan["words"]
    k_cfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/kavi_face.json")
    k_head = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_ii/parts/head.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    vt = build_coarticulated_viseme_track(words, Path(plan["narration_wav"]), n_frames, FPS, mode="hybrid_ipa")

    cap = cv2.VideoCapture(str(VID_DIR / "The_Last_Bell_FreeCanvas.mp4"))
    out_mp4 = VID_DIR / "FreeCanvas_EDU.mp4"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(plan["audio_master_m4a"]), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "4200k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7)): k for k in range(8)}
    tiles = [None] * 8
    f_brand, f_title, f_head, f_body, f_small, f_sub = get_font(20, True), get_font(34, True), get_font(26, True), get_font(23, False), get_font(19, False), get_font(40, True)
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
            d.text((52, 46), "RENDER SANDBOX  ·  PROJECT FREECANVAS BTS", font=f_brand, fill=PAL["cyan"])
            d.text((840, 46), seg["beat"].upper(), font=f_brand, fill=PAL["amber"])
            d.line([(52, 82), (1028, 82)], fill=(45, 72, 86), width=2)
            d.text((52, 102), "How We Built The Last Bell Locally", font=f_title, fill=PAL["light"])
            d.rectangle([vx0, vy0 + vh - 6, vx0 + int(vw * min(1.0, t / max(0.1, dur))), vy0 + vh], fill=PAL["amber"])

            d.rounded_rectangle([48, 1200, 778, 1480], radius=18, fill=(18, 30, 42), outline=(56, 86, 102), width=2)
            d.text((74, 1222), seg["heading"], font=f_head, fill=PAL["amber"])
            for ki, ln in enumerate(_wrap(d, seg["text"], f_body, 668)[:5]):
                d.text((74, 1278 + ki * 36), ln, font=f_body, fill=PAL["light"])
            d.text((828, 1440), f"KAVI · {vt['visemes'][i]}", font=f_small, fill=PAL["cyan"])

            sub = _sub_at(t)
            if sub:
                bb = d.textbbox((0, 0), sub, font=f_sub)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                sx0 = max(48, (W - tw) // 2 - 26)
                d.rounded_rectangle([sx0, 1528, sx0 + tw + 52, 1528 + th + 28], radius=20, fill=(10, 16, 22), outline=PAL["cyan"], width=2)
                d.text((sx0 + 26, 1538), sub, font=f_sub, fill=(255, 255, 255))
            d.text((52, 1646), "github.com/pushp314/creatoros  ·  Zero Paid APIs · Apple M4", font=f_small, fill=PAL["label"])
            out_rgb = np.asarray(pil, dtype=np.uint8)
            proc.stdin.write(out_rgb.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(out_rgb, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err[-600:]}")
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    sheet_p = RES_DIR / "sheet_edu.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    qa = run_qa(out_mp4, min_duration=30.0, max_duration=60.0)
    write_json(RES_DIR / "edu_qa.json", {"video": str(out_mp4.relative_to(ROOT_DIR)), "sheet": str(sheet_p.relative_to(ROOT_DIR)), "sha256": _sha256(out_mp4), "file_size_bytes": out_mp4.stat().st_size, "duration_s": dur, "render_time_s": ren_s, "qa": qa})
    print(f"[fc-edu-ren] DONE dur={dur:.2f}s ren={ren_s:.1f}s qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--narrate", action="store_true")
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    if args.narrate:
        _narrate(); return
    if args.render:
        _render(); return
    raise SystemExit("Pass --narrate (.venv-core) or --render (.venv-mflux)")


if __name__ == "__main__":
    main()

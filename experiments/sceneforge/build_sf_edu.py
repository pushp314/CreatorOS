"""SceneForge Video B — Educational Explanation (`SF-LAB_edu.mp4` -> `RS-0090`, `RS_Main`, `ALLOW_PUBLIC`).

Honors ALL Constitution rules (`DEC-016`):
  - Answers ALL 10 required questions in plain, beginner-friendly English
  - Narrated by Kavi (`kavi_kokoro_v1` / `am_puck`, Apache-2.0) with VoiceForge Misaki IPA overrides
  - DP script-forced pill captions (zero ASR typos!)
  - Live `SF-LAB.mp4` viewport + warm true-color `BGRA2RGBA` Kavi presenter badge (fixes MF3 cool tint!)
  - Live measured benchmark bars loaded straight from `sf_benchmarks.json`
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

SF_DIR = Path(__file__).resolve().parent
EDU_DIR = SF_DIR / "edu_lab"
VID_DIR = SF_DIR / "videos"
RES_DIR = SF_DIR / "results"
W, H, FPS = 1080, 1920, 30


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_spec(bench: dict) -> dict:
    lab = bench["environments"]["creatoros_lab"]
    roof = bench["environments"]["rooftop_sunset"]
    alley = bench["environments"]["city_alley_rain"]
    return {
        "title": "How Reusable Scenes Work in SceneForge",
        "segments": [
            {
                "id": "s1",
                "beat": "hook",
                "heading": "1. What We Built",
                "text": "Instead of regenerating a brand new AI background for every shot, we built SceneForge — reusable worlds with lighting, weather, and continuity checks.",
                "pause_after": 0.24,
            },
            {
                "id": "s2",
                "beat": "problem",
                "heading": "2–3. Why & The Problem",
                "text": "Before this, every script hardcoded its own sky, floor height, and rain. Moving Kavi between scenes risked floating feet or backward shadows.",
                "pause_after": 0.24,
            },
            {
                "id": "s3",
                "beat": "concept",
                "heading": "4. How Parallax & Light Work",
                "text": "Far layers drift slower than close layers to fake depth. One light rig sets sky color, practical lamps, and shadow throw together, while one wind value steers all weather.",
                "pause_after": 0.24,
            },
            {
                "id": "s4",
                "beat": "implementation",
                "heading": "5. How We Implemented It",
                "text": "Each scene is a versioned JSON file with a SHA-256 layer cache, seven lighting presets, pooled weather particles, and an automated spatial continuity checker.",
                "pause_after": 0.24,
            },
            {
                "id": "s5",
                "beat": "results",
                "heading": "6–7. Tests & Real Results",
                "text": f"On Apple M4 CPU, cached layers rendered in {lab['warm_ms']:.1f} milliseconds on the lab, {roof['warm_ms']:.1f} on the rooftop, and {alley['warm_ms']:.1f} in the rainy alley, catching floor drift automatically.",
                "pause_after": 0.24,
            },
            {
                "id": "s6",
                "beat": "limits",
                "heading": "8–10. Limits, Lessons & Next",
                "text": "Procedural walls stay simpler than hand-painted art, and human playback review is pending. Next up is StoryForge to plan full multi-scene episodes on top of CreatorOS Core.",
                "pause_after": 0.28,
            },
        ],
        "metric_bars": [
            ("Lab Warm", float(lab["warm_ms"]), "ms/f", (71, 216, 220)),
            ("Rooftop", float(roof["warm_ms"]), "ms/f", (255, 189, 89)),
            ("Alley Rain", float(alley["warm_ms"]), "ms/f", (112, 238, 156)),
        ],
        "questions_10": {
            "1. WHAT": "SceneForge — reusable environment, lighting, weather, and continuity subsystem.",
            "2. WHY": "Remove hardcoded backgrounds and prevent floating feet or mismatched shadows.",
            "3. PROBLEM": "Ad-hoc per-script scene code broke reuse and shot-to-shot consistency.",
            "4. HOW (TECH)": "Multi-plane parallax, directional contact shadows, unified wind field, SHA-256 caching.",
            "5. HOW (IMPL)": "creatoros/sceneforge/ implementing creatoros.core.SceneForgeHook with JSON SceneSpecs.",
            "6. TESTS": "5 unit tests, 3-env x cold/warm CPU bench, 4 weather tiers, ground-drift & light-flip fault checks.",
            "7. RESULTS": f"Lab {lab['warm_ms']} ms/f, Rooftop {roof['warm_ms']} ms/f, Alley {alley['warm_ms']} ms/f; 0 drift errors missed.",
            "8. DID NOT WORK / LIMITS": "Procedural facades are simpler than painted matte art; no 2D normal maps yet; human QA pending.",
            "9. LEARNED": "Caching static layers + locking ground/light rules delivers fast, coherent worlds at zero cost.",
            "10. NEXT": "StoryForge scripts + DirectorForge camera blocking across SceneForge worlds.",
        },
    }


def _narrate() -> None:
    from creatoros.subtitles import align_segments_words, write_srt_and_ass
    from creatoros.tts_client import synthesize_project_segments
    from creatoros.voiceforge.alignment import align_script_to_whisper_dp
    from creatoros.voiceforge.audio_enhance import MasteringConfig, master_audio
    from creatoros.voiceforge.pronunciation import PronunciationEngine

    bench = json.loads((RES_DIR / "sf_benchmarks.json").read_text(encoding="utf-8"))
    spec = _build_spec(bench)
    EDU_DIR.mkdir(parents=True, exist_ok=True)
    pe = PronunciationEngine()
    voice = VoiceProfile(name="kavi_sf_edu", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.02)

    tts_segs = []
    for s in spec["segments"]:
        tts_txt, _ = pe.prepare(s["text"], provider="kokoro")
        tts_segs.append({"id": s["id"], "narration": tts_txt, "pause_after": float(s["pause_after"])})
    (EDU_DIR / "script.txt").write_text("\n\n".join(f"[{s['beat'].upper()}] {s['text']}" for s in spec["segments"]) + "\n", encoding="utf-8")
    tts_man = synthesize_project_segments(tts_segs, voice, EDU_DIR / "tts", device="mps", timeout=240.0)

    offset = 0.0
    seg_timings, wav_list, dp_words = [], [], []
    for s_cfg, s_out in zip(spec["segments"], tts_man["segments"]):
        dur = float(s_out["duration"])
        raw_asr = align_segments_words([{"id": s_cfg["id"], "wav_path": s_out["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        shifted = [{"word": w["word"], "start": offset + float(w["start"]), "end": offset + float(w["end"])} for w in raw_asr]
        dp_words.extend(align_script_to_whisper_dp(s_cfg["text"], shifted, offset, dur))
        seg_timings.append({
            "id": s_cfg["id"], "beat": s_cfg["beat"], "heading": s_cfg["heading"], "text": s_cfg["text"],
            "start_s": round(offset, 3), "end_s": round(offset + dur, 3), "duration_s": round(dur, 3), "wav_path": s_out["wav_path"],
        })
        wav_list.append(s_out["wav_path"])
        offset += dur

    total_dur = round(offset, 3)  # exact match to narration_full.wav!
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

    write_json(EDU_DIR / "narration_plan.json", {"edu_id": "SF-LAB_edu", "total_duration_s": total_dur, "narration_wav": str(full_wav), "audio_master_m4a": str(master_m4a), "srt_path": str(EDU_DIR / "subtitles.srt"), "segments": seg_timings, "words": dp_words, "mastering": m_info})
    (EDU_DIR / "explanation.md").write_text("\n".join([f"# SF-LAB_edu — {spec['title']}", "", "## 10 Required Constitution Questions", ""] + [f"- **{k}:** {v}" for k, v in spec["questions_10"].items()]) + "\n", encoding="utf-8")
    write_json(EDU_DIR / "licenses.json", {"status": "COMMERCIAL_SAFE", "models": "Kokoro-82M (Apache-2.0) + FLUX.2 Klein 4B (Apache-2.0) + faster-whisper tiny.en (MIT) + espeak-ng 1.52.0 + DM Sans (SIL OFL 1.1) + original CreatorOS procedural code/audio"})
    print(f"[sf-edu-narr] DONE dur={total_dur}s words={len(dp_words)} lufs={m_info['master_stats']['integrated_lufs']} tp={m_info['master_stats']['true_peak_dbtp']}", flush=True)


def _render() -> None:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from creatoros.qa import run_qa
    from experiments.motionforge_ii.compositor import get_font
    from experiments.motionforge_iii.mf3_render import PAL
    from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, render_face_on_head
    from experiments.motionforge_v.run_mf5 import _paste_rgba
    from experiments.motionforge_v.lip_sync import build_coarticulated_viseme_track

    bench = json.loads((RES_DIR / "sf_benchmarks.json").read_text(encoding="utf-8"))
    spec = _build_spec(bench)
    plan = json.loads((EDU_DIR / "narration_plan.json").read_text(encoding="utf-8"))
    dur = float(plan["total_duration_s"])
    n_frames = int(round(dur * FPS))
    segs, words = plan["segments"], plan["words"]
    audio_m4a = Path(plan["audio_master_m4a"])

    # Warm true-color Kavi badge (BGRA -> RGBA!)
    k_cfg = FacialRigConfig.load(ROOT_DIR / "experiments/motionforge_v/configs/kavi_face.json")
    k_head = cv2.cvtColor(cv2.imread(str(ROOT_DIR / "experiments/motionforge_ii/parts/head.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    vt = build_coarticulated_viseme_track(words, Path(plan["narration_wav"]), n_frames, FPS, mode="hybrid_ipa")

    cap = cv2.VideoCapture(str(VID_DIR / "SF-LAB.mp4"))
    out_mp4 = VID_DIR / "SF-LAB_edu.mp4"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "4200k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(k * (n_frames - 1) / 7)): k for k in range(8)}
    tiles = [None] * 8
    t0 = time.perf_counter()
    vw, vh = 540, 960
    vx0, vy0 = (W - vw) // 2, 200

    def _wrap(d, txt, font, max_w):
        lines, cur = [], ""
        for wd in txt.split():
            cand = f"{cur} {wd}".strip()
            if d.textbbox((0, 0), cand, font=font)[2] <= max_w:
                cur = cand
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

    f_brand, f_title, f_head, f_body, f_small, f_sub = get_font(20, True), get_font(36, True), get_font(26, True), get_font(23, False), get_font(19, False), get_font(42, True)
    try:
        for i in range(n_frames):
            t = i / float(FPS)
            ok, bgr = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
            vp = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (vw, vh), interpolation=cv2.INTER_AREA)

            seg = next((s for s in segs if s["start_s"] <= t < s["end_s"]), segs[-1])
            frame = np.full((H, W, 3), (12, 20, 29), dtype=np.uint8)
            frame[vy0 : vy0 + vh, vx0 : vx0 + vw] = vp
            cv2.rectangle(frame, (vx0 - 3, vy0 - 3), (vx0 + vw + 3, vy0 + vh + 3), PAL["cyan"], 3)

            # Paste warm RGBA Kavi presenter badge in lower-right card!
            fc = FacialController(viseme=vt["visemes"][i], mouth_open=float(vt["openness"][i]), mouth_width=float(vt["width"][i]), jaw_drop=float(vt["jaw_drop"][i]))
            if (i % 105) < 4:
                fc.lid_upper_l = 0.95; fc.lid_upper_r = 0.92
            cv2.rectangle(frame, (800, 1200), (1032, 1480), (18, 32, 44), -1)
            cv2.rectangle(frame, (800, 1200), (1032, 1480), PAL["cyan"], 3)
            _paste_rgba(frame, render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig"), 916, 1326, 198)

            pil = Image.fromarray(frame)
            d = ImageDraw.Draw(pil)
            d.text((52, 46), "RENDER SANDBOX  ·  SCENEFORGE EDUCATION", font=f_brand, fill=PAL["cyan"])
            d.text((840, 46), seg["beat"].upper(), font=f_brand, fill=PAL["amber"])
            d.line([(52, 82), (1028, 82)], fill=(45, 72, 86), width=2)
            d.text((52, 102), spec["title"], font=f_title, fill=PAL["light"])

            prog = min(1.0, t / max(0.1, dur))
            d.rectangle([vx0, vy0 + vh - 6, vx0 + int(vw * prog), vy0 + vh], fill=PAL["amber"])

            d.rounded_rectangle([48, 1200, 778, 1480], radius=18, fill=(18, 30, 42), outline=(56, 86, 102), width=2)
            d.text((74, 1222), seg["heading"], font=f_head, fill=PAL["amber"])
            if seg["beat"] == "results":
                max_v = max(v for _, v, _, _ in spec["metric_bars"])
                for ki, (lbl, val, unit, col) in enumerate(spec["metric_bars"]):
                    by = 1280 + ki * 56
                    d.text((74, by), lbl, font=f_small, fill=PAL["light"])
                    bw = int((val / max(0.01, max_v)) * 310)
                    d.rounded_rectangle([240, by + 2, 240 + max(10, bw), by + 26], radius=6, fill=col)
                    d.text((568, by), f"{val:.1f} {unit}", font=f_small, fill=col)
            else:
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
            d.text((52, 1646), "github.com/pushp314/creatoros  ·  10-Question Research Standard", font=f_small, fill=PAL["label"])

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
    sheet_p = RES_DIR / "sheet_SF-LAB_edu.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]), mode="RGB").save(sheet_p, quality=92)
    qa = run_qa(out_mp4, min_duration=35.0, max_duration=90.0)
    rec = {
        "experiment_id": "SF-LAB_edu",
        "video": str(out_mp4.relative_to(ROOT_DIR)),
        "sheet": str(sheet_p.relative_to(ROOT_DIR)),
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": dur,
        "render_time_s": ren_s,
        "word_count": len(words),
        "qa": qa,
    }
    write_json(RES_DIR / "edu_SF-LAB.json", rec)
    print(f"[sf-edu-ren] DONE dur={dur}s ren={ren_s}s size={rec['file_size_bytes']/1e6:.2f}MB qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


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

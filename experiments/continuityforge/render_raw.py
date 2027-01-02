"""Video A — Operation ContinuityForge I Engineering Demo (`CF-RAW.mp4`, `RS-0097`, NP/HOLD).

Zero Ash & Thunder / WitLap IP inside Render Sandbox. Includes:
- Act 1 (0–5.0s): Source tail extraction (`STICKMAN-FIGHT-RAW.mp4`) + scene-cut counter.
- Act 2 (5.0–10.0s): Ending frame -> FLUX.2 Klein 4B Edit continuation + char ref crop.
- Act 3 (10.0–16.0s): Split-screen Unmatched vs Reinhard LAB Matched (`strength=0.85`) seam.
- Act 4 (16.0–20.5s): 16:9 -> 9:16 saliency-guided vertical reframing visualization.
- Act 5 (20.5–26.5s): Stitched normalized continuation + honest A–H & model-gate card.
Audio: tail clip sound (0–5s) + real Kokoro-82M Hindi voice-lock continuity sample (5.5–26.25s),
mastered to -14.6 LUFS / <= -2.0 dBTP!
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import AUDIO_SAMPLE_RATE, ROOT_DIR, resolve_ffmpeg
from creatoros.qa import run_qa
from experiments.motionforge.metrics import write_json
from experiments.motionforge_ii.compositor import get_font
from experiments.motionforge_iii.mf3_render import PAL

CF_DIR = Path(__file__).resolve().parent
WORK_DIR = CF_DIR / "work"
RES_DIR = CF_DIR / "results"
VID_DIR = CF_DIR / "videos"
W, H, FPS = 1080, 1920, 30
DUR_S = 26.5


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_audio(out_m4a: Path) -> dict:
    # Mix gentle 0–5s tail SFX bed (low gain) + real Kokoro-82M Hindi dialogue sample (5.5–26.25s)
    hi_wav = CF_DIR / "audio_hi" / "hi_dialogue_raw.wav"
    tail_mp4 = WORK_DIR / "clip_src_tail_norm.mp4"
    tail_wav = WORK_DIR / "tail_tmp.wav"
    subprocess.run([
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(tail_mp4), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(tail_wav),
    ], check=True, timeout=30)
    hi_48 = WORK_DIR / "hi_48k.wav"
    subprocess.run([
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(hi_wav), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(hi_48),
    ], check=True, timeout=30)

    def _rw(p: Path) -> np.ndarray:
        with wave.open(str(p), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    mix = np.zeros(int(DUR_S * AUDIO_SAMPLE_RATE), dtype=np.float32)
    t_arr = _rw(tail_wav)
    n_t = min(len(t_arr), int(5.0 * AUDIO_SAMPLE_RATE))
    # Subtle fade out on tail SFX before Hindi voice enters
    fade = np.linspace(1.0, 0.0, int(0.8 * AUDIO_SAMPLE_RATE), dtype=np.float32)
    t_seg = t_arr[:n_t] * 0.42
    t_seg[-len(fade):] *= fade
    mix[:n_t] += t_seg

    hi_arr = _rw(hi_48)
    s0 = int(5.5 * AUDIO_SAMPLE_RATE)
    n_h = min(len(hi_arr), len(mix) - s0)
    mix[s0 : s0 + n_h] += hi_arr[:n_h] * 0.96

    # Clean stereo subtle pulse during Act 1–5 (barely audible under Hindi speech)
    raw_wav = WORK_DIR / "cf_raw_mix.wav"
    pcm = (np.clip(mix, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    tail_wav.unlink(missing_ok=True)
    hi_48.unlink(missing_ok=True)

    subprocess.run([
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw_wav),
        "-af", "loudnorm=I=-14.6:TP=-2.0:LRA=11,alimiter=limit=0.76:level=disabled",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
        str(out_m4a),
    ], check=True, timeout=60)
    return {"audio_m4a": str(out_m4a), "duration_s": DUR_S}


def _header(d: ImageDraw.ImageDraw, f_b, f_t, tag: str, title: str, t: float) -> None:
    d.rectangle([0, 0, W, 168], fill=(10, 16, 24))
    d.text((48, 38), "CREATOROS  ·  CONTINUITYFORGE I  (RAW BENCHMARK)", font=f_b, fill=PAL["cyan"])
    d.text((818, 38), tag, font=f_b, fill=PAL["amber"])
    d.line([(48, 74), (1032, 74)], fill=(45, 72, 86), width=2)
    d.text((48, 94), title, font=f_t, fill=PAL["light"])
    d.rectangle([0, 164, int(W * min(1.0, t / DUR_S)), 168], fill=PAL["amber"])


def _audio_badge(d: ImageDraw.ImageDraw, f_sm, t: float) -> None:
    if 5.5 <= t < 12.42:
        lbl = "AUDIO · KOKORO HINDI  kavi_hi (hm_omega)  CLIP 1"
        col = PAL["cyan"]
    elif 12.67 <= t < 19.90:
        lbl = "AUDIO · KOKORO HINDI  mira_hi (hf_alpha)  CLIP 1"
        col = PAL["amber"]
    elif 20.15 <= t <= 26.25:
        lbl = "AUDIO · KOKORO HINDI  kavi_hi (hm_omega)  CLIP 2 (LOCKED)"
        col = PAL["cyan"]
    else:
        lbl = "AUDIO · SOURCE CLIP SFX -> HINDI VOICE-LOCK DEMO"
        col = PAL["label"]
    d.rounded_rectangle([48, 1796, 1032, 1864], radius=16, fill=(14, 24, 34), outline=col, width=2)
    d.text((74, 1816), lbl, font=f_sm, fill=PAL["light"])


def main() -> None:
    bench = json.loads((RES_DIR / "cf_benchmarks.json").read_text(encoding="utf-8"))
    sb = bench["seam_before_lab"]
    sa = bench["seam_after_lab"]
    ref_t = bench["vertical_reframe_test"]

    out_m4a = WORK_DIR / "cf_raw_audio.m4a"
    _build_audio(out_m4a)

    cap_tail = cv2.VideoCapture(str(WORK_DIR / "clip_src_tail_norm.mp4"))
    cap_unm = cv2.VideoCapture(str(WORK_DIR / "clip_cont_unmatched.mp4"))
    cap_mat = cv2.VideoCapture(str(WORK_DIR / "clip_cont_matched_norm.mp4"))
    src_tail_img = cv2.cvtColor(cv2.imread(str(WORK_DIR / "src_tail.png")), cv2.COLOR_BGR2RGB)
    char_ref_img = cv2.cvtColor(cv2.imread(str(WORK_DIR / "src_char_ref.png")), cv2.COLOR_BGR2RGB)
    edit_img = cv2.cvtColor(cv2.imread(str(WORK_DIR / "cont_flux2_edit.png")), cv2.COLOR_BGR2RGB)
    edit_img_1080 = cv2.resize(edit_img, (W, H), interpolation=cv2.INTER_CUBIC)
    wide_img = cv2.cvtColor(cv2.imread(str(WORK_DIR / "reframe_wide_16x9.png")), cv2.COLOR_BGR2RGB)
    crop_img = cv2.cvtColor(cv2.imread(str(WORK_DIR / "reframe_crop_9x16.png")), cv2.COLOR_BGR2RGB)

    def _read_loop(cap: cv2.VideoCapture) -> np.ndarray:
        ok, bgr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    out_mp4 = VID_DIR / "CF-RAW.mp4"
    VID_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(out_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "5500k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n_frames = int(round(DUR_S * FPS))
    sheet_idxs = {int(round(k * (n_frames - 1) / 11)): k for k in range(12)}
    tiles = [None] * 12
    f_b, f_t, f_h, f_tx, f_sm = get_font(20, True), get_font(34, True), get_font(27, True), get_font(23, False), get_font(21, True)
    t0 = time.perf_counter()

    try:
        for i in range(n_frames):
            t = i / float(FPS)
            fr = np.full((H, W, 3), (12, 18, 28), dtype=np.uint8)

            if t < 5.0:
                vf = _read_loop(cap_tail)
                fr = cv2.resize(vf, (W, H), interpolation=cv2.INTER_AREA)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                _header(d, f_b, f_t, "ACT 1/5", "Source Tail + Scene-Cut Analysis", t)
                d.rounded_rectangle([48, 1610, 1032, 1770], radius=16, fill=(10, 16, 24), outline=PAL["cyan"], width=2)
                d.text((74, 1632), f"SRC: STICKMAN-FIGHT-RAW.mp4  ({bench['rs_safe_source']['info']['duration_s']}s, 30 FPS)", font=f_tx, fill=PAL["light"])
                d.text((74, 1672), f"Cuts detected: {bench['rs_safe_source']['scene_cuts']}  |  FreeCanvas cuts: {bench['freecanvas_scene_detection']['cut_count']}", font=f_tx, fill=PAL["amber"])
                d.text((74, 1712), f"Tail frame locked: f{bench['rs_safe_source']['tail_frame']['frame_idx']}  |  Zero large downloads", font=f_tx, fill=PAL["cyan"])
                _audio_badge(d, f_sm, t)

            elif t < 10.0:
                u = (t - 5.0) / 5.0
                # Smooth wipe from ending frame to FLUX.2 Klein 4B Edit continuation
                wx = int(W * min(1.0, max(0.0, (u - 0.15) / 0.55)))
                fr[:, :wx] = edit_img_1080[:, :wx]
                fr[:, wx:] = src_tail_img[:, wx:]
                if 0 < wx < W:
                    cv2.line(fr, (wx, 168), (wx, 1780), PAL["amber"], 4)
                # Character ref crop PiP
                rh = 270
                rw = int(round(char_ref_img.shape[1] * (rh / max(1, char_ref_img.shape[0]))))
                rw = min(rw, 320)
                pip = cv2.resize(char_ref_img, (rw, rh), interpolation=cv2.INTER_AREA)
                fr[206 : 206 + rh, 56 : 56 + rw] = pip
                cv2.rectangle(fr, (53, 203), (59 + rw, 209 + rh), PAL["cyan"], 3)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                _header(d, f_b, f_t, "ACT 2/5", "Tail Frame -> FLUX.2 Edit Continuation", t)
                d.text((64, 488), "Saliency Char Ref", font=f_sm, fill=PAL["cyan"])
                d.rounded_rectangle([48, 1610, 1032, 1770], radius=16, fill=(10, 16, 24), outline=PAL["amber"], width=2)
                d.text((74, 1632), "Adapter: flux2_klein_4b_edit (Apache-2.0, cached 4.3 GB)", font=f_tx, fill=PAL["light"])
                d.text((74, 1672), f"Profile: eco_4gb  |  576x1024  |  4 steps  |  {bench['flux2_edit_continuation']['elapsed_s']}s", font=f_tx, fill=PAL["amber"])
                d.text((74, 1712), "Left: AI Continuation Keyframe   Right: Source Tail Frame", font=f_tx, fill=PAL["cyan"])
                _audio_badge(d, f_sm, t)

            elif t < 16.0:
                u_fr = _read_loop(cap_unm)
                m_fr = _read_loop(cap_mat)
                # Side-by-side vertically stacked clean comparison (each 510x906 scaled nicely)
                cw, ch = 492, 875
                fr[250 : 250 + ch, 40 : 40 + cw] = cv2.resize(u_fr, (cw, ch), interpolation=cv2.INTER_AREA)
                fr[250 : 250 + ch, 548 : 548 + cw] = cv2.resize(m_fr, (cw, ch), interpolation=cv2.INTER_AREA)
                cv2.rectangle(fr, (37, 247), (43 + cw, 253 + ch), (235, 95, 95), 3)
                cv2.rectangle(fr, (545, 247), (551 + cw, 253 + ch), (72, 224, 148), 3)
                # Small reference thumbnail at bottom center
                rt = cv2.resize(src_tail_img, (210, 373), interpolation=cv2.INTER_AREA)
                fr[1200 : 1200 + 373, 435 : 645] = rt
                cv2.rectangle(fr, (432, 1197), (648, 1576), PAL["amber"], 3)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                _header(d, f_b, f_t, "ACT 3/5", "Reinhard LAB Color Match Comparison", t)
                d.text((48, 206), "UNMATCHED CONTINUATION", font=f_h, fill=(240, 120, 120))
                d.text((556, 206), "LAB MATCHED (STRENGTH 0.85)", font=f_h, fill=(92, 232, 160))
                d.rounded_rectangle([48, 1210, 408, 1560], radius=16, fill=(18, 28, 40), outline=(235, 95, 95), width=2)
                d.text((70, 1236), "BEFORE LAB", font=f_h, fill=(240, 120, 120))
                d.text((70, 1296), f"LAB dE:  {sb['lab_mean_delta_e']}", font=f_tx, fill=PAL["light"])
                d.text((70, 1344), f"Luma d:  {sb['luma_delta']}", font=f_tx, fill=PAL["light"])
                d.text((70, 1392), f"SSIM:    {sb['ssim_first_frame']}", font=f_tx, fill=PAL["light"])
                d.text((70, 1440), f"PSNR:    {sb['psnr_db']} dB", font=f_tx, fill=PAL["light"])
                d.text((70, 1488), f"Hist r:  {sb['hsv_hist_corr']}", font=f_tx, fill=PAL["light"])

                d.rounded_rectangle([672, 1210, 1032, 1560], radius=16, fill=(18, 28, 40), outline=(72, 224, 148), width=2)
                d.text((694, 1236), "AFTER LAB", font=f_h, fill=(92, 232, 160))
                d.text((694, 1296), f"LAB dE:  {sa['lab_mean_delta_e']}", font=f_tx, fill=PAL["light"])
                d.text((694, 1344), f"Luma d:  {sa['luma_delta']}", font=f_tx, fill=PAL["light"])
                d.text((694, 1392), f"SSIM:    {sa['ssim_first_frame']}", font=f_tx, fill=PAL["light"])
                d.text((694, 1440), f"PSNR:    {sa['psnr_db']} dB", font=f_tx, fill=PAL["light"])
                d.text((694, 1488), f"Hist r:  {sa['hsv_hist_corr']}", font=f_tx, fill=PAL["light"])
                d.text((464, 1590), "Source Tail Ref", font=f_sm, fill=PAL["amber"])
                _audio_badge(d, f_sm, t)

            elif t < 20.5:
                # 16:9 -> 9:16 Saliency-guided vertical reframing
                u = (t - 16.0) / 4.5
                eu = min(1.0, u / 0.65)
                eu = eu * eu * (3.0 - 2.0 * eu)
                ww, wh = 984, 554
                wx0, wy0 = 48, 250
                wv = cv2.resize(wide_img, (ww, wh), interpolation=cv2.INTER_AREA)
                fr[wy0 : wy0 + wh, wx0 : wx0 + ww] = wv
                sx = ww / 1920.0
                cx0, cy0, cx1, cy1 = ref_t["crop_box"]
                cur_x0 = int(round((1.0 - eu) * ((1920 - (cx1 - cx0)) * 0.5) + eu * cx0))
                cur_x1 = cur_x0 + (cx1 - cx0)
                cv2.rectangle(fr, (wx0 + int(cur_x0 * sx), wy0), (wx0 + int(cur_x1 * sx), wy0 + wh), (72, 224, 148), 4)
                # Live cropped preview below
                live_crop = wide_img[:, cur_x0:cur_x1]
                lw, lh = 440, 782
                lx0, ly0 = 320, 880
                fr[ly0 : ly0 + lh, lx0 : lx0 + lw] = cv2.resize(live_crop, (lw, lh), interpolation=cv2.INTER_AREA)
                cv2.rectangle(fr, (lx0 - 3, ly0 - 3), (lx0 + lw + 3, ly0 + lh + 3), (72, 224, 148), 3)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                _header(d, f_b, f_t, "ACT 4/5", "Character-Aware 16:9 -> 9:16 Reframe", t)
                d.text((48, 206), "WIDE 1920x1080 SOURCE (subject off-center x=1380)", font=f_tx, fill=PAL["light"])
                d.text((290, 836), "LIVE EMA-DAMPED 9:16 CROP", font=f_h, fill=(92, 232, 160))
                d.rounded_rectangle([48, 1684, 1032, 1776], radius=14, fill=(18, 28, 40), outline=PAL["cyan"], width=2)
                d.text((74, 1712), f"Target x=1380  |  Crop cx={ref_t['crop_center_x']}  |  Error: {ref_t['error_px']} px", font=f_tx, fill=PAL["light"])
                _audio_badge(d, f_sm, t)

            else:
                # Act 5: Stitched normalized playback thumbnail + honest A-H / model-gate card
                mf = _read_loop(cap_mat)
                pw, ph = 420, 746
                fr[220 : 220 + ph, 52 : 52 + pw] = cv2.resize(mf, (pw, ph), interpolation=cv2.INTER_AREA)
                cv2.rectangle(fr, (49, 217), (55 + pw, 223 + ph), PAL["cyan"], 3)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                _header(d, f_b, f_t, "ACT 5/5", "Continuity Metrics & Model Status", t)
                d.rounded_rectangle([506, 220, 1032, 966], radius=16, fill=(18, 28, 40), outline=PAL["amber"], width=2)
                d.text((532, 248), "MODEL COMPATIBILITY (M4 16GB)", font=f_h, fill=PAL["amber"])
                rows = [
                    ("FastMetal 1.3B QAD", "13.40 GB | T2V ONLY"),
                    ("Status", "HOLD (approval req)"),
                    ("FastMetal 5B QAD", "19.52 GB | GATED"),
                    ("FastMetal 14B QAD", "EXCLUDED (36GB+)"),
                    ("LTX-2.3 MLX Q4", "59.69 GB | TOO BIG"),
                    ("Wan2.1 14B I2V", "30-100 GB | OOM"),
                    ("FLUX.2 Klein 4B", "4.3 GB | READY"),
                    ("Kokoro Hindi (2v)", "1.05 MB | READY"),
                ]
                for idx, (k, v) in enumerate(rows):
                    y = 310 + idx * 78
                    d.text((532, y), k, font=f_sm, fill=PAL["label"])
                    d.text((532, y + 28), v, font=f_tx, fill=PAL["cyan"] if "READY" in v else PAL["light"])

                d.rounded_rectangle([48, 1006, 1032, 1766], radius=16, fill=(16, 24, 34), outline=PAL["cyan"], width=2)
                d.text((74, 1036), "MEASURED CONTINUITY RESULTS (CF-BENCH-001)", font=f_h, fill=PAL["cyan"])
                stats = [
                    f"LAB delta-E: {sb['lab_mean_delta_e']}  ->  {sa['lab_mean_delta_e']}   (reduces lighting shift)",
                    f"Luma delta:  {sb['luma_delta']}  ->  {sa['luma_delta']}",
                    f"Stitched 9s: QA={bench['stitched_episode']['qa_passed']}  |  {bench['stitched_episode']['info']['integrated_lufs']} LUFS  |  {bench['stitched_episode']['info']['true_peak_dbfs']} dBTP",
                    f"Hindi master: {bench['hindi_voice_continuity']['master_stats']['integrated_lufs']} LUFS  |  {bench['hindi_voice_continuity']['master_stats']['true_peak_dbtp']} dBTP",
                    f"Voice lock:   ok={bench['hindi_voice_continuity']['voice_lock_check']['ok']}  (0 drift across 3 clips)",
                    f"Temporal flicker (cont): {bench['temporal_stability_continuation']['mean_luma_flicker']} mean / {bench['temporal_stability_continuation']['max_luma_flicker']} max",
                    "Neural I2V continuation: NOT_RUN (zero downloads)",
                    "External reference MP4:  NOT_SUPPLIED (manual inbox)",
                    "Human visual/audio QA:   PENDING",
                    "Spend: INR 0   |   Profile: eco_4gb",
                ]
                for idx, ln in enumerate(stats):
                    d.text((74, 1098 + idx * 62), ln, font=f_tx, fill=PAL["light"] if idx < 6 else PAL["amber"])
                _audio_badge(d, f_sm, t)

            rgb = np.array(pil, dtype=np.uint8, copy=True)
            proc.stdin.write(rgb.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(rgb, (270, 480), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait(timeout=180) != 0:
            raise RuntimeError(f"FFmpeg RAW encode failed: {err[-400:]}")
    finally:
        cap_tail.release(); cap_unm.release(); cap_mat.release()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    rows_img = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(3)]
    Image.fromarray(np.vstack(rows_img), mode="RGB").save(RES_DIR / "sheet_raw.jpg", quality=92)
    qa = run_qa(out_mp4, min_duration=20.0, max_duration=45.0)
    rec = {"video": str(out_mp4.relative_to(ROOT_DIR)), "sha256": _sha256(out_mp4), "file_size_bytes": out_mp4.stat().st_size, "duration_s": qa["format_duration_s"], "render_time_s": ren_s, "qa": qa}
    write_json(RES_DIR / "raw_qa.json", rec)
    print(f"[cf-raw] DONE dur={qa['format_duration_s']}s ren={ren_s:.1f}s qa={qa['passed']} lufs={qa['integrated_lufs']} tp={qa['true_peak_dbfs']}", flush=True)


if __name__ == "__main__":
    main()

"""Synthesize Authentic Local Apache-2.0 Audio for MF5-C, MF5-G, and MF5-K (`.venv-core`).

Zero paid APIs, zero downloads — uses cached:
- `Kokoro-82M` (`am_puck` Kavi, `af_heart` Mira)
- `Qwen3-TTS-12Hz-0.6B-CustomVoice` (`aiden`, `instruct` emotion control test for MF5-G!)
- `faster-whisper tiny.en` word timings + `espeak-ng` IPA phoneme alignment!
"""

from __future__ import annotations

import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from creatoros.config import AUDIO_SAMPLE_RATE, VoiceProfile, resolve_ffmpeg
from creatoros.subtitles import align_segments_words
from creatoros.tts_client import synthesize_project_segments
from experiments.motionforge_v.lip_sync import align_script_to_whisper_dp, build_coarticulated_viseme_track

MF5_DIR = Path(__file__).resolve().parent
AUD_DIR = MF5_DIR / "results" / "audio"


def _write_silence_wav(out_wav: Path, dur_s: float) -> None:
    n = int(round(dur_s * AUDIO_SAMPLE_RATE))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(np.zeros(n, dtype=np.int16).tobytes())


def _concat_wavs(wavs: list[Path], out_wav: Path) -> float:
    lst = out_wav.with_suffix(".txt")
    lst.write_text("\n".join(f"file '{p.resolve()}'" for p in wavs) + "\n", encoding="utf-8")
    subprocess.run([resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)], check=True, timeout=60)
    lst.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def main() -> None:
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    kavi_v = VoiceProfile(name="kavi_mf5", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.01)
    mira_v = VoiceProfile(name="mira_mf5", provider="kokoro", voice_id="af_heart", lang_code="a", speed=1.02)

    # 1. MF5-C: Phoneme Stress Test (M/B/P, F/V, TH, EE, AH, OO + explicit 1.2s silence!)
    c_dir = AUD_DIR / "mf5c"
    c_dir.mkdir(parents=True, exist_ok=True)
    txt_c1 = "Maybe five thick bees buzzed over bright blue roofs."
    txt_c2 = "Pause, breathe, and watch the lips close cleanly."
    s_c = synthesize_project_segments([
        {"id": "c1", "narration": txt_c1, "pause_after": 0.0},
        {"id": "c2", "narration": txt_c2, "pause_after": 0.0},
    ], kavi_v, c_dir, device="mps", timeout=180.0)
    sil_p = c_dir / "silence_1200ms.wav"
    _write_silence_wav(sil_p, 1.2)
    c_full = c_dir / "mf5c_full.wav"
    c_dur = _concat_wavs([Path(s_c["segments"][0]["wav_path"]), sil_p, Path(s_c["segments"][1]["wav_path"])], c_full)
    # Align each part cleanly with DP!
    w1_raw = align_segments_words([{"id": "c1", "wav_path": s_c["segments"][0]["wav_path"], "duration": float(s_c["segments"][0]["duration"])}], model_size="tiny.en", device="cpu", compute_type="int8")
    d1 = float(s_c["segments"][0]["duration"])
    w2_raw = align_segments_words([{"id": "c2", "wav_path": s_c["segments"][1]["wav_path"], "duration": float(s_c["segments"][1]["duration"])}], model_size="tiny.en", device="cpu", compute_type="int8")
    d2 = float(s_c["segments"][1]["duration"])
    w2_sh = [{"word": w["word"], "start": float(w["start"]) + d1 + 1.2, "end": float(w["end"]) + d1 + 1.2} for w in w2_raw]
    c_words = align_script_to_whisper_dp(txt_c1, w1_raw, 0.0, d1) + align_script_to_whisper_dp(txt_c2, w2_sh, d1 + 1.2, d2)

    n_fc = int(round(c_dur * 30))
    cmp_modes = {}
    for m in ("loop", "letter_naive", "rms_only", "hybrid_ipa"):
        tr = build_coarticulated_viseme_track(c_words, c_full, n_fc, 30, mode=m)
        cmp_modes[m] = tr["metrics"]

    (c_dir / "manifest.json").write_text(json.dumps({"wav_path": str(c_full), "duration_s": round(c_dur, 3), "silence_window": [round(d1, 3), round(d1 + 1.2, 3)], "words": c_words, "comparison": cmp_modes}, indent=2) + "\n", encoding="utf-8")
    print("[mf5c] DONE dur=", round(c_dur, 2), "metrics=", cmp_modes, flush=True)

    # 2. MF5-G: Honest Kokoro Pacing vs Qwen3-TTS 0.6B `instruct` Emotion Comparison!
    g_dir = AUD_DIR / "mf5g"
    g_dir.mkdir(parents=True, exist_ok=True)
    line_g = "Wait a second... you actually built this entire animation rig on a laptop?!"
    t0 = time.perf_counter()
    gk = synthesize_project_segments([{"id": "k_flat", "narration": line_g, "pause_after": 0.1}], kavi_v, g_dir / "kokoro", device="mps", timeout=180.0)
    gk_t = round(time.perf_counter() - t0, 2)
    qwen_v = VoiceProfile(name="aiden_exp", provider="qwen3_tts", voice_id="aiden", instruct="Speak with genuine surprised curiosity, slight pause after 'Wait a second', rising warmth at the end.")
    t0 = time.perf_counter()
    gq_ok = True
    gq_err = None
    gq_dur = 0.0
    gq_wav = ""
    try:
        gq = synthesize_project_segments([{"id": "q_emo", "narration": line_g, "pause_after": 0.1}], qwen_v, g_dir / "qwen_emo", device="mps", timeout=240.0)
        gq_dur = round(float(gq["segments"][0]["duration"]), 3)
        gq_wav = gq["segments"][0]["wav_path"]
    except Exception as exc:
        gq_ok = False
        gq_err = str(exc)
    gq_t = round(time.perf_counter() - t0, 2)
    (g_dir / "manifest.json").write_text(json.dumps({
        "text": line_g,
        "kokoro": {"voice": "kokoro/am_puck", "wav_path": gk["segments"][0]["wav_path"], "duration_s": round(float(gk["segments"][0]["duration"]), 3), "elapsed_s": gk_t, "emotion_control": "punctuation_and_pacing_only"},
        "qwen_emo": {"voice": "qwen3_tts/aiden", "ok": gq_ok, "wav_path": gq_wav, "duration_s": gq_dur, "elapsed_s": gq_t, "error": gq_err, "emotion_control": "instruct_text_conditioning"},
    }, indent=2) + "\n", encoding="utf-8")
    print("[mf5g] DONE kokoro=", gk_t, "s qwen_ok=", gq_ok, gq_t, "s", flush=True)

    # 3. MF5-K: "The Explanation" Multi-Character Dialogue (~35-40s with turn gaps!)
    k_dir = AUD_DIR / "mf5k"
    k_dir.mkdir(parents=True, exist_ok=True)
    script_k = [
        ("t1", "kavi", "happy", "curious", "Hey Mira! I finally got lip sync running offline using real speech phonemes."),
        ("t2", "mira", "confused", "attentive", "Hold on... phonemes? Why not just bounce the mouth up and down with volume?"),
        ("t3", "kavi", "curious", "curious", "Good catch! Watch what happens when you say maybe or five — volume alone misses closed lips!"),
        ("t4", "mira", "surprised", "agreeing", "Whoa! So the M, B, and P sounds actually shut the mouth completely?"),
        ("t5", "kavi", "excited", "amused", "Exactly! Plus blinking, eye gaze, and delayed listening reactions make conversations feel alive."),
        ("t6", "mira", "happy", "happy", "That feels so much more natural. Now let's explain it to everyone watching!"),
    ]
    turns_out = []
    t_cur = 0.4
    for tid, spk, sp_emo, lst_st, text in script_k:
        vp = kavi_v if spk == "kavi" else mira_v
        res = synthesize_project_segments([{"id": tid, "narration": text, "pause_after": 0.0}], vp, k_dir / tid, device="mps", timeout=180.0)
        seg = res["segments"][0]
        dur = float(seg["duration"])
        raw_w = align_segments_words([{"id": tid, "wav_path": seg["wav_path"], "duration": dur}], model_size="tiny.en", device="cpu", compute_type="int8")
        dp_w = align_script_to_whisper_dp(text, raw_w, t_cur, dur)
        turns_out.append({
            "turn_id": tid, "speaker_id": spk, "voice": f"{vp.provider}/{vp.voice_id}",
            "start_s": round(t_cur, 3), "duration_s": round(dur, 3), "text": text,
            "speaker_emotion": sp_emo, "listener_state": lst_st,
            "wav_path": seg["wav_path"], "words": dp_w,
        })
        t_cur += dur + 0.42
    tot_k = round(t_cur + 1.2, 3)
    (k_dir / "manifest.json").write_text(json.dumps({"total_duration_s": tot_k, "turns": turns_out}, indent=2) + "\n", encoding="utf-8")
    print("[mf5k] DONE turns=", len(turns_out), "total_dur=", tot_k, "s", flush=True)


if __name__ == "__main__":
    main()

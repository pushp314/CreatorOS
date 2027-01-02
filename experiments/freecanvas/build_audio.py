"""Audio-First Production for 'THE LAST BELL (Aakhiri Ghanti)' — 3 distinct local voices (Hinglish + English subs).

Voices (100% local, Apache-2.0, zero downloads):
  - RHEA:      kokoro / af_heart   (with verified Misaki IPA for crisp Hindi words!)
  - DEV:       qwen3_tts / ryan    (dramatic low anime `instruct` conditioning!)
  - BELL ECHO: kokoro / bm_george  (deep slow whisper + cathedral cave reverb + eerie double!)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

from creatoros.config import VoiceProfile, resolve_ffmpeg
from creatoros.tts_client import synthesize_project_segments
from creatoros.voiceforge.alignment import write_srt
from creatoros.voiceforge.audio_enhance import MasteringConfig, master_audio
from experiments.freecanvas.sound_design import apply_echo_reverb, generate_score_and_sfx

FC_DIR = Path(__file__).resolve().parent
AUD_DIR = FC_DIR / "audio"
RES_DIR = FC_DIR / "results"
SR = 48_000
FPS = 30

# Exact timeline anchors (seconds) — shots lock cleanly to these beats + real dialogue durations!
LINES = [
    {
        "id": "d1", "speaker": "rhea", "provider": "kokoro", "voice": "af_heart", "lang_code": "a", "speed": 0.94,
        "tts": "[Ruk](/ɹˈʊk/) [ja](/ʤˈɑ/)... [yeh](/jˈe/) [ghanti](/ɡˈʌnʈi/) [bees](/bˈis/) [saal](/sˈɑl/) [se](/sˈe/) [band](/bˈʌnd/) [thi](/tˈi/). [Phir](/fˈɪɹ/) [abhi](/ˈʌbi/) [kyun](/kjˈun/)?",
        "display_hinglish": "Ruk ja... yeh ghanti bees saal se band thi. Phir abhi kyun?",
        "sub_en": "Wait... this bell was silent for twenty years. So why now?",
        "shot": "rhea_close", "start_s": 10.6,
    },
    {
        "id": "d2", "speaker": "dev", "provider": "qwen3_tts", "voice": "ryan", "instruct": "Speak urgently in a low, calm, cinematic young male anime voice with quiet dread.",
        "tts": "Bhaag jaa, Ree-ah. The rain didn't stop... it's listening.",
        "display_hinglish": "Bhaag ja, Rhea. The rain didn't stop... it's listening.",
        "sub_en": "Run, Rhea. The rain didn't stop... it's listening.",
        "shot": "two_shot", "start_s": 21.8,
    },
    {
        "id": "d3", "speaker": "dev", "provider": "qwen3_tts", "voice": "ryan", "instruct": "Shout sharply as a sudden action warning to dodge an attack.",
        "tts": "Pee-chay! Watch out!",
        "display_hinglish": "Peeche! Watch out!",
        "sub_en": "Behind you! Watch out!",
        "shot": "clash", "start_s": 30.2,
    },
    {
        "id": "d4", "speaker": "echo", "provider": "kokoro", "voice": "bm_george", "lang_code": "b", "speed": 0.80,
        "tts": "[Rhea](/ɹˈiə/)... [mujhe](/mˈʊʤe/) [dhoondh](/dˈund/) [mat](/mˈʌt/). Look behind your shadow.",
        "display_hinglish": "Rhea... mujhe dhoondh mat. Look behind your shadow.",
        "sub_en": "Rhea... don't look for me. Look behind your shadow.",
        "shot": "lantern_twist", "start_s": 38.4,
    },
    {
        "id": "d5", "speaker": "rhea", "provider": "kokoro", "voice": "af_heart", "lang_code": "a", "speed": 0.90,
        "tts": "[Bhaiya](/bˈʌɪjɑ/)...? No... [woh](/wˈo/) [awaaz](/ɑwˈɑz/) [mere](/mˈeɹe/) [bhai](/bˈɑɪ/) [ki](/kˈi/) [hai](/hˈɛ/)!",
        "display_hinglish": "Bhaiya...? No—woh awaaz mere bhai ki hai!",
        "sub_en": "Brother...? No — that's my brother's voice!",
        "shot": "split_panel", "start_s": 46.8,
    },
    {
        "id": "d6", "speaker": "dev", "provider": "qwen3_tts", "voice": "ryan", "instruct": "Speak firmly and intensely, trying to keep someone focused in danger.",
        "tts": "Don't blink! Woh tay-raa naam jaan-taa hai!",
        "display_hinglish": "Don't blink! Woh tera naam jaanta hai!",
        "sub_en": "Don't blink! It knows your name!",
        "shot": "split_panel", "start_s": 51.9,
    },
    {
        "id": "d7", "speaker": "rhea", "provider": "kokoro", "voice": "af_heart", "lang_code": "a", "speed": 0.86,
        "tts": "Wait... [mera](/mˈeɹɑ/) shadow... [hila](/hˈɪlɑ/) [kyun](/kjˈun/)?",
        "display_hinglish": "Wait... mera shadow... hila kyun?",
        "sub_en": "Wait... why did my shadow... just move?",
        "shot": "cliff_eyes", "start_s": 60.8,
    },
    {
        "id": "d8", "speaker": "dev", "provider": "qwen3_tts", "voice": "ryan", "instruct": "Shout in sudden panic to warn someone right behind them.",
        "tts": "Ree-ah! Pee-chay!",
        "display_hinglish": "RHEA! PEECHE—!",
        "sub_en": "RHEA! BEHIND YOU—!",
        "shot": "cliff_cut", "start_s": 65.8,
    },
]


def _resample_to_sr(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return wav.astype(np.float32)
    n_out = max(1, int(round(len(wav) * dst_sr / float(src_sr))))
    return np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)


def _envelope_at_fps(wav: np.ndarray, sr: int, n_frames: int, fps: int) -> List[float]:
    spf = max(1, int(round(sr / float(fps))))
    vals = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        ch = wav[i * spf : (i + 1) * spf]
        if ch.size == 0:
            break
        vals[i] = float(np.sqrt(np.mean(ch * ch)))
    p95 = float(np.percentile(vals[vals > 1e-4], 92)) if np.any(vals > 1e-4) else 1.0
    return [round(float(min(1.0, v / max(p95, 1e-5))), 3) for v in vals]


def main() -> None:
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Kokoro Rhea (en-US af_heart)
    rhea_segs = [{"id": l["id"], "narration": l["tts"], "speed": l["speed"], "pause_after": 0.0} for l in LINES if l["speaker"] == "rhea"]
    r_man = synthesize_project_segments(rhea_segs, VoiceProfile("rhea", "kokoro", "af_heart", 0.94, lang_code="a"), AUD_DIR / "rhea", device="mps")

    # 2. Kokoro Bell Echo (en-GB bm_george)
    echo_segs = [{"id": l["id"], "narration": l["tts"], "speed": l["speed"], "pause_after": 0.0} for l in LINES if l["speaker"] == "echo"]
    e_man = synthesize_project_segments(echo_segs, VoiceProfile("echo", "kokoro", "bm_george", 0.80, lang_code="b"), AUD_DIR / "echo", device="mps")

    # 3. Qwen3-TTS Dev (ryan, ONE warm load with per-line dramatic `instruct`!)
    dev_segs = [{"id": l["id"], "speaker": "ryan", "language": "English", "narration": l["tts"], "instruct": l["instruct"], "pause_after": 0.0} for l in LINES if l["speaker"] == "dev"]
    d_man = synthesize_project_segments(dev_segs, VoiceProfile("dev", "qwen3_tts", "ryan", 1.0), AUD_DIR / "dev", device="mps", timeout=360.0)

    wav_map: Dict[str, Path] = {}
    for m in (r_man, e_man, d_man):
        for s in m["segments"]:
            wav_map[s["id"]] = Path(s["wav_path"])

    # Compute exact non-overlapping start times (guaranteeing minimum 0.35s breathing room if any line ran long!)
    total_dur = 72.0
    n_total = int(SR * total_dur)
    voice_bus = np.zeros((n_total, 2), dtype=np.float32)
    speaker_buses = {sp: np.zeros(n_total, dtype=np.float32) for sp in ("rhea", "dev", "echo")}
    cursor = 0.0
    timeline_lines = []
    srt_cues = []

    for l in LINES:
        wp = wav_map[l["id"]]
        data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
        mono = data.mean(axis=1) if data.ndim == 2 else data
        mono = _resample_to_sr(mono, sr, SR)
        if l["speaker"] == "echo":
            mono = apply_echo_reverb(mono, SR)
        # Normalize each line crisply to ~0.78 peak before mixing
        pk = float(np.max(np.abs(mono))) or 1.0
        mono = mono * (0.78 / pk)
        dur = len(mono) / float(SR)
        st = max(float(l["start_s"]), cursor)
        en = st + dur
        i0 = int(round(st * SR))
        i1 = min(n_total, i0 + len(mono))
        pan = -0.18 if l["speaker"] == "rhea" else (0.18 if l["speaker"] == "dev" else 0.0)
        gl, gr = float(np.cos((pan + 1.0) * np.pi / 4.0)), float(np.sin((pan + 1.0) * np.pi / 4.0))
        if i1 > i0:
            seg = mono[: i1 - i0]
            voice_bus[i0:i1, 0] += seg * gl
            voice_bus[i0:i1, 1] += seg * gr
            speaker_buses[l["speaker"]][i0:i1] += seg
        timeline_lines.append({
            "id": l["id"], "speaker": l["speaker"], "shot": l["shot"],
            "start_s": round(st, 3), "end_s": round(en, 3), "duration_s": round(dur, 3),
            "display_hinglish": l["display_hinglish"], "sub_en": l["sub_en"],
        })
        lbl = "RHEA" if l["speaker"] == "rhea" else ("DEV" if l["speaker"] == "dev" else "ECHO")
        srt_cues.append({"start_s": st, "end_s": en, "text": l["sub_en"], "speaker_label": lbl})
        cursor = en + 0.45

    # Ensure title card gets at least 4.5s after final shout!
    if cursor > total_dur - 4.0:
        total_dur = round(cursor + 4.8, 2)
    cues = {
        "bell_freeze_s": 1.85,
        "dev_land_s": 17.8,
        "slash_s": timeline_lines[2]["start_s"] + 0.75,
        "surge_s": timeline_lines[5]["end_s"] + 0.55,
        "cliff_silence_s": timeline_lines[6]["start_s"] - 1.2,
        "title_bell_s": timeline_lines[7]["end_s"] + 0.25,
    }
    raw_voice_wav = AUD_DIR / "freecanvas_voice_raw.wav"
    score_wav = AUD_DIR / "freecanvas_score_sfx.wav"
    master_m4a = AUD_DIR / "freecanvas_master.m4a"
    sf.write(str(raw_voice_wav), np.clip(voice_bus, -0.99, 0.99), SR, subtype="PCM_16")
    generate_score_and_sfx(score_wav, total_dur, cues, sr=SR)

    # Master dialogue + auto-ducked cinematic score/SFX (-14.5 LUFS, <= -1.2 dBTP)!
    m_info = master_audio(
        raw_voice_wav,
        master_m4a,
        bgm_wav=score_wav,
        config=MasteringConfig(target_lufs=-14.6, target_tp_db=-2.0, limiter_ceiling=0.76, bgm_gain=0.46, presence_gain_db=1.8),
    )

    n_frames = int(round(total_dur * FPS))
    envelopes = {sp: _envelope_at_fps(bus, SR, n_frames, FPS) for sp, bus in speaker_buses.items()}
    srt_p = write_srt(srt_cues, FC_DIR / "the_last_bell_en.srt", max_words=6)

    tl = {
        "title": "THE LAST BELL (Aakhiri Ghanti)",
        "duration_s": round(total_dur, 3),
        "fps": FPS,
        "cues": {k: round(float(v), 3) for k, v in cues.items()},
        "lines": timeline_lines,
        "envelopes": envelopes,
        "master_audio_path": str(master_m4a),
        "raw_voice_path": str(raw_voice_wav),
        "score_wav_path": str(score_wav),
        "srt_path": str(srt_p),
        "mastering": m_info,
    }
    (FC_DIR / "film_timeline.json").write_text(json.dumps(tl, indent=2) + "\n", encoding="utf-8")
    print(f"[fc-audio] DONE dur={total_dur:.2f}s lufs={m_info['master_stats']['integrated_lufs']} tp={m_info['master_stats']['true_peak_dbtp']}", flush=True)
    for ln in timeline_lines:
        print(f"  {ln['id']} ({ln['speaker']:4}): {ln['start_s']:5.2f} -> {ln['end_s']:5.2f}s  {ln['sub_en']}", flush=True)


if __name__ == "__main__":
    main()

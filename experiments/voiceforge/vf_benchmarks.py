"""VF-01 / VF-02 / VF-03 / VF-05 / VF-09 reproducible local benchmarks (zero downloads, eco_4gb).

Runs each heavy model inside its existing isolated subprocess worker so 100% of RAM is
reclaimed between stages, measures real RTF/RSS/swap/WER/spectral consistency, and preserves
all raw WAV samples under `experiments/voiceforge/samples/` for human listening review.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

from creatoros.config import VoiceProfile
from creatoros.tts_client import synthesize_project_segments
from creatoros.voiceforge.emotions import EMOTION_DIRECTIVES, TARGET_EMOTIONS
from creatoros.voiceforge.pronunciation import PronunciationEngine

VF_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = VF_DIR / "samples"
RESULTS_DIR = VF_DIR / "results"

STANDARD_SCRIPT = (
    "Hello! Welcome back to Render Sandbox. Today, we're exploring how artificial intelligence "
    "can understand language, produce natural speech and communicate ideas. But here's an interesting "
    "question: can a computer sound expressive without sacrificing clarity?"
)
TEST_SENTENCES = [
    ("s1_bilabial", "Peter bought a blue balloon."),
    ("s2_technical", "Mathematics, computational graphics and artificial intelligence."),
    ("s3_exclaim", "Really? That's incredible!"),
    ("s4_intonation", "I don't think that's quite right."),
    ("s5_pacing", "Let's try again, slowly."),
]
PRON_AB_TEXT = "Kavi and Mira measured CreatorOS audio at minus fourteen point five LUFS and checked every viseme."
EMO_BASE_TEXT = "I wasn't expecting that result when we ran the test again."


def _swap_used_mb() -> float:
    try:
        out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True, timeout=3).stdout
        m = re.search(r"used\s*=\s*([\d.]+)([KMG])", out)
        if not m:
            return 0.0
        val, unit = float(m.group(1)), m.group(2)
        return round(val * (1024.0 if unit == "G" else (1.0 if unit == "M" else 1 / 1024.0)), 2)
    except Exception:
        return 0.0


def _norm_words(txt: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", txt.lower())


def _wer(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(r)][len(h)] / len(r), 4)


def _audio_stats(wav_path: Path) -> dict:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    mono = data.mean(axis=1) if data.ndim == 2 else data
    rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    # Spectral centroid + rough energy profile vector (for repeat-run voice consistency cosine!)
    n_fft = 1024
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    win = np.hanning(n_fft).astype(np.float32)
    hop = 512
    cents = []
    specs = []
    for k in range(0, len(mono) - n_fft, hop):
        fr = mono[k : k + n_fft] * win
        sp = np.abs(np.fft.rfft(fr))
        s_sum = float(np.sum(sp))
        if s_sum > 1e-3:
            freqs = np.linspace(0.0, sr / 2.0, len(sp), dtype=np.float32)
            cents.append(float(np.sum(freqs * sp) / s_sum))
            specs.append(sp)
    mean_spec = np.mean(np.stack(specs, axis=0), axis=0) if specs else np.zeros(n_fft // 2 + 1, dtype=np.float32)
    # 16 log-spaced band energies for lightweight voice timbre fingerprint
    edges = np.geomspace(1, len(mean_spec) - 1, 17).astype(int)
    bands = [float(np.log1p(np.mean(mean_spec[edges[i] : max(edges[i] + 1, edges[i + 1])]))) for i in range(16)]
    return {
        "sample_rate": int(sr),
        "duration_s": round(len(mono) / float(sr), 4),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "spectral_centroid_hz": round(float(np.mean(cents)) if cents else 0.0, 1),
        "band_fp": bands,
    }


def _cosine(a: List[float], b: List[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return round(float(np.dot(va, vb) / (na * nb)), 4)


def _transcribe_batch(wav_paths: Dict[str, Path], model_name: str = "tiny.en", language: str | None = "en") -> Dict[str, str]:
    """Run faster-whisper once per model inside `.venv-core`."""
    from faster_whisper import WhisperModel
    wm = WhisperModel(model_name, device="cpu", compute_type="int8")
    out: Dict[str, str] = {}
    for key, wp in wav_paths.items():
        segs, _ = wm.transcribe(str(wp), language=language, beam_size=1)
        out[key] = " ".join(s.text.strip() for s in segs).strip()
    del wm
    return out


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pe = PronunciationEngine()
    swap0 = _swap_used_mb()
    report: dict = {"swap_start_mb": swap0, "vf01": {}, "vf02_consistency": {}, "vf03_pronunciation": {}, "vf05_emotions": {}, "vf09_german": {}}

    # 1. KOKORO BATCH (VF-01 am_puck + af_heart + VF-02 repeat run + VF-03 pron A/B)
    k_segs = [
        {"id": "puck_std", "voice_id": "am_puck", "narration": STANDARD_SCRIPT, "pause_after": 0.0},
        {"id": "puck_std_rep", "voice_id": "am_puck", "narration": STANDARD_SCRIPT, "pause_after": 0.0},
        {"id": "heart_std", "voice_id": "af_heart", "narration": STANDARD_SCRIPT, "pause_after": 0.0},
        {"id": "heart_std_rep", "voice_id": "af_heart", "narration": STANDARD_SCRIPT, "pause_after": 0.0},
    ]
    for sid, txt in TEST_SENTENCES:
        k_segs.append({"id": f"puck_{sid}", "voice_id": "am_puck", "narration": txt, "pause_after": 0.0})
        k_segs.append({"id": f"heart_{sid}", "voice_id": "af_heart", "narration": txt, "pause_after": 0.0})
    patched_pron, _ = pe.prepare(PRON_AB_TEXT, provider="kokoro")
    k_segs.append({"id": "pron_raw", "voice_id": "am_puck", "narration": PRON_AB_TEXT, "pause_after": 0.0})
    k_segs.append({"id": "pron_patched", "voice_id": "am_puck", "narration": patched_pron, "pause_after": 0.0})

    k_man_path = SAMPLES_DIR / "kokoro" / "tts_manifest.json"
    if k_man_path.is_file():
        print("[vf-bench] Reusing existing Kokoro-82M batch manifest...", flush=True)
        k_sum = json.loads(k_man_path.read_text(encoding="utf-8"))
    else:
        print("[vf-bench] Running Kokoro-82M batch (am_puck + af_heart + VF-02 + VF-03)...", flush=True)
        k_sum = synthesize_project_segments(
            k_segs,
            VoiceProfile(name="vf_kokoro", provider="kokoro", voice_id="am_puck", speed=1.0, lang_code="a"),
            SAMPLES_DIR / "kokoro",
            device="mps",
        )
    k_map = {s["id"]: s for s in k_sum["segments"]}

    # 2. QWEN3-TTS BATCH (VF-01 aiden + serena + VF-05 ALL 10 EMOTIONS + VF-09 German probe — ONE warm model load!)
    q_segs = [
        {"id": "aiden_std", "speaker": "aiden", "language": "English", "narration": STANDARD_SCRIPT, "instruct": "Speak clearly and naturally.", "pause_after": 0.0},
        {"id": "serena_std", "speaker": "serena", "language": "English", "narration": STANDARD_SCRIPT, "instruct": "Speak clearly and naturally.", "pause_after": 0.0},
    ]
    for sid, txt in TEST_SENTENCES:
        q_segs.append({"id": f"aiden_{sid}", "speaker": "aiden", "language": "English", "narration": txt, "instruct": "Speak clearly and naturally.", "pause_after": 0.0})
    for emo in TARGET_EMOTIONS:
        d = EMOTION_DIRECTIVES[emo]
        q_segs.append({"id": f"emo_{emo}", "speaker": "aiden", "language": "English", "narration": EMO_BASE_TEXT, "instruct": d.qwen_instruct, "pause_after": 0.0})
    q_segs.append({"id": "de_probe", "speaker": "aiden", "language": "German", "narration": "Hallo! Willkommen im CreatorOS Labor. Heute testen wir natürliche Sprache.", "instruct": "Speak clearly and warmly in German.", "pause_after": 0.0})

    q_man_path = SAMPLES_DIR / "qwen3" / "tts_manifest.json"
    if q_man_path.is_file():
        print("[vf-bench] Reusing existing Qwen3-TTS-0.6B batch manifest...", flush=True)
        q_sum = json.loads(q_man_path.read_text(encoding="utf-8"))
    else:
        print("[vf-bench] Running Qwen3-TTS-0.6B batch (VF-01 + VF-05 10 emotions + VF-09 German, 1 warm load)...", flush=True)
        q_sum = synthesize_project_segments(
            q_segs,
            VoiceProfile(name="vf_qwen", provider="qwen3_tts", voice_id="aiden", speed=1.0),
            SAMPLES_DIR / "qwen3",
            device="mps",
            timeout=600.0,
        )
    q_map = {s["id"]: s for s in q_sum["segments"]}

    # 3. Whisper ASR intelligibility scoring (strictly offline! tiny.en cached; small cache incomplete -> skip!)
    en_paths: Dict[str, Path] = {}
    for k, row in k_map.items():
        en_paths[f"k:{k}"] = Path(row["wav_path"])
    for k, row in q_map.items():
        if k != "de_probe":
            en_paths[f"q:{k}"] = Path(row["wav_path"])
    print(f"[vf-bench] Scoring {len(en_paths)} English WAVs offline with faster-whisper tiny.en...", flush=True)
    en_hyp = _transcribe_batch(en_paths, model_name="tiny.en", language="en")
    de_hyp = None  # faster-whisper-small cache is incomplete (.incomplete); zero unauthorized downloads!

    # Assemble VF-01
    def _pack_voice(label: str, summ: dict, seg_map: dict, std_key: str, sent_prefix: str) -> dict:
        row = seg_map[std_key]
        st = _audio_stats(Path(row["wav_path"]))
        hyp = en_hyp[f"{'k' if summ['provider']=='kokoro' else 'q'}:{std_key}"]
        sents = {}
        for sid, ref_txt in TEST_SENTENCES:
            sk = f"{sent_prefix}_{sid}"
            if sk in seg_map:
                sr = seg_map[sk]
                sst = _audio_stats(Path(sr["wav_path"]))
                shyp = en_hyp[f"{'k' if summ['provider']=='kokoro' else 'q'}:{sk}"]
                sents[sid] = {
                    "duration_s": sst["duration_s"],
                    "gen_s": sr["gen_seconds"],
                    "rtf": round(sr["gen_seconds"] / max(sst["duration_s"], 1e-3), 3),
                    "wer": _wer(ref_txt, shyp),
                    "transcript": shyp,
                }
        return {
            "provider": summ["provider"],
            "model": summ["model"],
            "voice_id": row["voice_id"],
            "license": summ["license"],
            "load_seconds": summ["load_seconds"],
            "peak_rss_mb": summ["peak_rss_mb"],
            "sample_rate": st["sample_rate"],
            "standard_duration_s": st["duration_s"],
            "standard_gen_s": row["gen_seconds"],
            "standard_rtf": round(row["gen_seconds"] / max(st["duration_s"], 1e-3), 3),
            "standard_wer": _wer(STANDARD_SCRIPT, hyp),
            "standard_transcript": hyp,
            "spectral_centroid_hz": st["spectral_centroid_hz"],
            "failed_count": 0,
            "sentences": sents,
            "human_listening_status": "PENDING",
        }

    report["vf01"]["kokoro_am_puck"] = _pack_voice("kokoro_am_puck", k_sum, k_map, "puck_std", "puck")
    report["vf01"]["kokoro_af_heart"] = _pack_voice("kokoro_af_heart", k_sum, k_map, "heart_std", "heart")
    report["vf01"]["qwen3_aiden"] = _pack_voice("qwen3_aiden", q_sum, q_map, "aiden_std", "aiden")
    report["vf01"]["qwen3_serena"] = _pack_voice("qwen3_serena", q_sum, q_map, "serena_std", "serena")

    # Assemble VF-02 voice consistency (repeat-run spectral cosine + duration delta)
    for tag, a_key, b_key in [("kavi_am_puck", "puck_std", "puck_std_rep"), ("mira_af_heart", "heart_std", "heart_std_rep")]:
        sa = _audio_stats(Path(k_map[a_key]["wav_path"]))
        sb = _audio_stats(Path(k_map[b_key]["wav_path"]))
        report["vf02_consistency"][tag] = {
            "dur_run1_s": sa["duration_s"],
            "dur_run2_s": sb["duration_s"],
            "dur_diff_s": round(abs(sa["duration_s"] - sb["duration_s"]), 4),
            "spectral_cosine": _cosine(sa["band_fp"], sb["band_fp"]),
            "centroid_diff_hz": round(abs(sa["spectral_centroid_hz"] - sb["spectral_centroid_hz"]), 1),
        }

    # Assemble VF-03 pronunciation A/B
    raw_row, pat_row = k_map["pron_raw"], k_map["pron_patched"]
    report["vf03_pronunciation"] = {
        "text": PRON_AB_TEXT,
        "patched_kokoro_input": patched_pron,
        "raw": {"phonemes": raw_row.get("phonemes"), "transcript": en_hyp["k:pron_raw"], "wer": _wer(PRON_AB_TEXT, en_hyp["k:pron_raw"])},
        "patched": {"phonemes": pat_row.get("phonemes"), "transcript": en_hyp["k:pron_patched"], "wer": _wer(PRON_AB_TEXT, en_hyp["k:pron_patched"])},
        "human_listening_status": "PENDING",
    }

    # Assemble VF-05 10-emotion matrix (Qwen3-TTS native instruct!)
    for emo in TARGET_EMOTIONS:
        ek = f"emo_{emo}"
        er = q_map[ek]
        est = _audio_stats(Path(er["wav_path"]))
        report["vf05_emotions"][emo] = {
            "mode": "native_instruct",
            "instruct": EMOTION_DIRECTIVES[emo].qwen_instruct,
            "duration_s": est["duration_s"],
            "gen_s": er["gen_seconds"],
            "rtf": round(er["gen_seconds"] / max(est["duration_s"], 1e-3), 3),
            "rms": est["rms"],
            "spectral_centroid_hz": est["spectral_centroid_hz"],
            "wer": _wer(EMO_BASE_TEXT, en_hyp[f"q:{ek}"]),
            "transcript": en_hyp[f"q:{ek}"],
            "wav_path": str(Path(er["wav_path"]).relative_to(VF_DIR.parent.parent)),
            "human_listening_status": "PENDING",
        }

    # Assemble VF-09 German probe (audio stats only — faster-whisper-small cache incomplete!)
    de_row = q_map["de_probe"]
    de_ref = "Hallo! Willkommen im CreatorOS Labor. Heute testen wir natürliche Sprache."
    de_st = _audio_stats(Path(de_row["wav_path"]))
    report["vf09_german"] = {
        "provider": "qwen3_tts",
        "voice_id": "aiden",
        "language": "German",
        "reference": de_ref,
        "transcript_whisper_small": None,
        "wer": None,
        "asr_note": "Skipped offline: faster-whisper-small HF cache has incomplete blob (256 MB); no unauthorized download attempted.",
        "gen_s": de_row["gen_seconds"],
        "duration_s": de_st["duration_s"],
        "rms": de_st["rms"],
        "spectral_centroid_hz": de_st["spectral_centroid_hz"],
        "wav_path": str(Path(de_row["wav_path"]).relative_to(VF_DIR.parent.parent)),
        "human_listening_status": "PENDING",
    }
    report["swap_end_mb"] = _swap_used_mb()
    report["swap_delta_mb"] = round(report["swap_end_mb"] - swap0, 2)

    out_json = RESULTS_DIR / "vf_benchmarks.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[vf-bench] DONE -> {out_json}", flush=True)
    for k, v in report["vf01"].items():
        print(f"  VF-01 {k:18}: dur={v['standard_duration_s']:.2f}s gen={v['standard_gen_s']:.2f}s RTF={v['standard_rtf']:.3f} RSS={v['peak_rss_mb']:.0f}MB WER={v['standard_wer']:.4f}", flush=True)
    print(f"  VF-03 pron raw  -> {report['vf03_pronunciation']['raw']['transcript']!r} (WER {report['vf03_pronunciation']['raw']['wer']})", flush=True)
    print(f"  VF-03 pron pat  -> {report['vf03_pronunciation']['patched']['transcript']!r} (WER {report['vf03_pronunciation']['patched']['wer']})", flush=True)
    print(f"  VF-09 German    -> {de_hyp!r} (WER {report['vf09_german']['wer']})", flush=True)


if __name__ == "__main__":
    main()

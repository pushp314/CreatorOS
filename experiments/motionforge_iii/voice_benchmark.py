"""EXP-30: Benchmark Local Apache-2.0 Voices for Kavi (Kokoro-82M vs Qwen3-TTS-0.6B).

Tests strictly local cached models sequentially in isolated subprocesses (`tts_client`),
measures load+gen speed, RTF, duration, peak amplitude, and `faster-whisper tiny.en`
word-error-rate (WER) intelligibility on the exact same technical English Kavi test script!
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from creatoros.config import ROOT_DIR, VoiceProfile
from creatoros.tts_client import synthesize_project_segments
from experiments.motionforge_iii.voice_and_face import normalize_for_tts

OUT_DIR = Path(__file__).resolve().parent / "results" / "voice_benchmark"
TEST_LINE_RAW = (
    "Hey, I am Kavi. In this Render Sandbox test, we replaced static sliding poses "
    "with inverse kinematics, cutting foot sliding by over 80 percent in pixels per frame."
)


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _wer(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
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


def main() -> None:
    from faster_whisper import WhisperModel

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spoken = normalize_for_tts(TEST_LINE_RAW)
    candidates = [
        ("kokoro_am_puck", VoiceProfile("kavi_puck", "kokoro", "am_puck", speed=1.0, lang_code="a")),
        ("kokoro_am_michael", VoiceProfile("kavi_michael", "kokoro", "am_michael", speed=1.0, lang_code="a")),
        ("qwen3_aiden", VoiceProfile(
            "kavi_aiden", "qwen3_tts", "aiden", speed=1.0,
            instruct="Clear, friendly, curious young male engineer explaining an animation experiment in simple natural English.",
        )),
    ]

    results = {}
    asr = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    for key, prof in candidates:
        seg_dir = OUT_DIR / key
        print(f"[voice] Benchmarking {key} ({prof.provider}/{prof.voice_id})...", flush=True)
        t0 = time.perf_counter()
        try:
            manifest = synthesize_project_segments(
                [{"id": "kavi_test", "narration": spoken, "pause_after": 0.15}],
                prof,
                seg_dir,
                device="mps",
                timeout=240.0,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            seg = manifest["segments"][0]
            wav_p = Path(seg["wav_path"])
            dur = float(seg["duration"])
            trans, _ = asr.transcribe(str(wav_p), beam_size=3, language="en")
            hyp = " ".join(s.text.strip() for s in trans).strip()
            results[key] = {
                "provider": prof.provider,
                "voice_id": prof.voice_id,
                "license": "Apache-2.0",
                "wav_path": str(wav_p.relative_to(ROOT_DIR)),
                "duration_s": dur,
                "wall_time_s": elapsed,
                "rtf_wall": round(elapsed / max(0.01, dur), 3),
                "peak_amp": seg["peak_amp"],
                "transcript": hyp,
                "wer_vs_spoken": _wer(spoken, hyp),
            }
            print(f"[voice] DONE {key}: dur={dur:.2f}s wall={elapsed:.2f}s rtf={results[key]['rtf_wall']} wer={results[key]['wer_vs_spoken']}", flush=True)
        except Exception as exc:
            results[key] = {"provider": prof.provider, "voice_id": prof.voice_id, "error": str(exc)}
            print(f"[voice] FAIL {key}: {exc}", flush=True)

    out_json = OUT_DIR / "voice_benchmark.json"
    out_json.write_text(json.dumps({
        "raw_script": TEST_LINE_RAW,
        "spoken_script": spoken,
        "results": results,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[voice] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()

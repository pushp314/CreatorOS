"""Synthesize Distinct Kavi (`am_puck`) & Mira (`af_heart`) Dialogue WAVs for MF4-I.

Runs inside `.venv-core` (uses local cached Kokoro-82M Apache-2.0, zero downloads).
"""

from __future__ import annotations

import json
from pathlib import Path

from creatoros.config import VoiceProfile
from creatoros.subtitles import align_segments_words
from creatoros.tts_client import synthesize_project_segments

MF4_DIR = Path(__file__).resolve().parent
DLG_DIR = MF4_DIR / "results" / "mf4i_dialogue"


def main() -> None:
    DLG_DIR.mkdir(parents=True, exist_ok=True)
    mira_voice = VoiceProfile(name="mira_mf4", provider="kokoro", voice_id="af_heart", lang_code="a", speed=1.03)
    kavi_voice = VoiceProfile(name="kavi_mf4", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.02)

    mira_res = synthesize_project_segments(
        [{"id": "mira_1", "narration": "Kavi! Storm's rolling in — do you have the parcel?", "pause_after": 0.15}],
        mira_voice,
        DLG_DIR / "mira",
        device="mps",
        timeout=180.0,
    )
    kavi_res = synthesize_project_segments(
        [{"id": "kavi_1", "narration": "Got it! Passing it over now — watch the doorway!", "pause_after": 0.15}],
        kavi_voice,
        DLG_DIR / "kavi",
        device="mps",
        timeout=180.0,
    )
    m_seg = mira_res["segments"][0]
    k_seg = kavi_res["segments"][0]
    # Align Kavi's line for MF4-I viseme lip-sync!
    k_words = align_segments_words([{"id": "kavi_1", "wav_path": k_seg["wav_path"], "duration": float(k_seg["duration"])}], model_size="tiny.en", device="cpu", compute_type="int8")

    manifest = {
        "mira": {"voice": "kokoro/af_heart", "wav_path": m_seg["wav_path"], "duration_s": round(float(m_seg["duration"]), 3), "text": "Kavi! Storm's rolling in — do you have the parcel?"},
        "kavi": {"voice": "kokoro/am_puck", "wav_path": k_seg["wav_path"], "duration_s": round(float(k_seg["duration"]), 3), "text": "Got it! Passing it over now — watch the doorway!", "words": k_words},
    }
    out_p = DLG_DIR / "dialogue_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[dialogue] Wrote {out_p} | mira={manifest['mira']['duration_s']}s kavi={manifest['kavi']['duration_s']}s", flush=True)


if __name__ == "__main__":
    main()

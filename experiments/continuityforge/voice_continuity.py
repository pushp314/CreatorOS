"""Voice Continuity & Native Hindi TTS Readiness Helper (`voice_continuity.py`).

Uses existing CreatorOS VoiceForge / Kokoro-82M (`Apache-2.0`) with locked character voice
identities across independently generated clips. Zero cloning of real people.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class CharacterVoiceLock:
    character_id: str
    provider: str
    voice_id: str
    lang_code: str
    speed: float
    license: str
    notes: str


# Locked original character voice registry (distinct voices, Apache-2.0!)
VOICE_LOCKS: Dict[str, CharacterVoiceLock] = {
    "kavi_en": CharacterVoiceLock("kavi_en", "kokoro", "am_puck", "a", 1.05, "Apache-2.0", "Default Render Sandbox English presenter (cached)."),
    "mira_en": CharacterVoiceLock("mira_en", "kokoro", "af_heart", "a", 1.00, "Apache-2.0", "Courier partner English voice (cached)."),
    "kavi_hi": CharacterVoiceLock("kavi_hi", "kokoro", "hm_omega", "h", 0.96, "Apache-2.0", "Native Hindi male voice (~511 KB voice file on HF hexgrad/Kokoro-82M)."),
    "mira_hi": CharacterVoiceLock("mira_hi", "kokoro", "hf_alpha", "h", 0.96, "Apache-2.0", "Native Hindi female voice (~511 KB voice file on HF hexgrad/Kokoro-82M)."),
}


def check_kokoro_voice_cache() -> Dict[str, Dict]:
    snap = Path.home() / ".cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/f3ff3571791e39611d31c381e3a41a3af07b4987/voices"
    out: Dict[str, Dict] = {}
    for cid, vl in VOICE_LOCKS.items():
        pt = snap / f"{vl.voice_id}.pt"
        out[cid] = {
            "provider": vl.provider,
            "voice_id": vl.voice_id,
            "lang_code": vl.lang_code,
            "cached": pt.is_file(),
            "size_bytes": pt.stat().st_size if pt.is_file() else 0,
            "license": vl.license,
            "notes": vl.notes,
        }
    return out


def verify_voice_continuity(clip_assignments: List[Dict[str, str]]) -> Dict:
    """Confirm every character keeps one immutable voice ID across independent clips."""
    seen: Dict[str, str] = {}
    drift: List[Dict] = []
    for row in clip_assignments:
        cid = row["character_id"]
        vid = row["voice_id"]
        if cid in seen and seen[cid] != vid:
            drift.append({"character_id": cid, "expected": seen[cid], "got": vid, "clip": row.get("clip")})
        else:
            seen[cid] = vid
    return {"ok": len(drift) == 0, "unique_characters": len(seen), "drift_events": drift}

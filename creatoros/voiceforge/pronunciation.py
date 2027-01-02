"""VF-03: Reusable Pronunciation Engine with model-specific phonetic adapters.

Phase 0 verified directly in `.venv-kokoro` (`kokoro 0.9.4`, 114-char Misaki vocab):
  - Default `"Kavi"`  -> `kˈævi` ("CAVY")  -> override `[Kavi](/kˈɑvi/)`
  - Default `"Mira"`  -> `mˈIəɹə` ("Myra") -> override `[Mira](/mˈiɹə/)`
  - Default `"LUFS"`  -> spelled letters    -> override `[LUFS](/lˈʌfs/)`
  - Default `"viseme"`-> `vˈIsim`           -> override `[viseme](/vˈIzim/)`

For `qwen3_tts` (no inline Misaki markdown support), applies clean natural respelling!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Kokoro Misaki phoneme dictionary (every symbol verified against kokoro-v1_0 config vocab!)
DEFAULT_KOKORO_PHONEMES: Dict[str, str] = {
    "Kavi": "kˈɑvi",
    "Mira": "mˈiɹə",
    "LUFS": "lˈʌfs",
    "viseme": "vˈIzim",
    "visemes": "vˈIzimz",
    "CreatorOS": "kɹiˈATɚ ˌOˌɛs",
    "MotionForge": "mˈOʃənfˌɔɹʤ",
    "VoiceForge": "vˌYsfˈɔɹʤ",
    "RenderForge": "ɹˈɛndɚfˌɔɹʤ",
    "SceneForge": "sˈinfˌɔɹʤ",
    "StoryForge": "stˈɔɹifˌɔɹʤ",
    "SoundForge": "sˈWndfˌɔɹʤ",
    "DirectorForge": "dɚˈɛktɚfˌɔɹʤ",
    "LearnForge": "lˈɜɹnfˌɔɹʤ",
    "dBTP": "dˈɛsəbəlz tɹˈu pˈik",
    "espeak-ng": "ˈispik ˌɛnʤˈi",
    "eSpeak NG": "ˈispik ˌɛnʤˈi",
    "XPBD": "ˌɛks pˈi bˈi dˈi",
}

# Plain respelling dictionary for models without inline phoneme markdown (Qwen3-TTS, etc.)
DEFAULT_PLAIN_RESPELLINGS: Dict[str, str] = {
    "Kavi": "Kaa-vee",
    "Mira": "Mee-rah",
    "LUFS": "luffs",
    "dBTP": "decibels true peak",
    "px/f": "pixels per frame",
    "IK": "I K",
    "FK": "F K",
    "LBS": "linear blend skinning",
    "XPBD": "X P B D",
    "CCD": "C C D",
    "IPA": "I P A",
    "G2P": "G two P",
    "TTS": "T T S",
    "FPS": "frames per second",
    "RSS": "megabytes of memory",
    "ASR": "speech recognition",
    "FLUX.2": "Flux two",
    "Qwen3-TTS": "Qwen three T T S",
    "espeak-ng": "e-speak N G",
    "eSpeak NG": "e-speak N G",
}

_MONTHS = {
    "01": "January", "02": "February", "03": "March", "04": "April",
    "05": "May", "06": "June", "07": "July", "08": "August",
    "09": "September", "10": "October", "11": "November", "12": "December",
}
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        q, r = divmod(n, 10)
        return _TENS[q] + ("" if r == 0 else f" {_ONES[r]}")
    if n < 1000:
        q, r = divmod(n, 100)
        return f"{_ONES[q]} hundred" + ("" if r == 0 else f" {_int_to_words(r)}")
    return str(n)


def normalize_text(text: str) -> str:
    """Normalize common units, ISO dates, and clean whitespace (preserves punctuation & cadence)."""
    out = text.strip()
    # ISO dates YYYY-MM-DD -> Month Day, Year
    def _date_sub(m: re.Match[str]) -> str:
        y, mo, d = m.group(1), m.group(2), m.group(3)
        return f"{_MONTHS.get(mo, mo)} {_int_to_words(int(d))}, {y}"
    out = re.sub(r"\b(20\d{2})-(0[1-9]|1[0-2])-([0-3]\d)\b", _date_sub, out)
    # Abbreviations
    out = re.sub(r"\bvs\.(?=\s|$)", "versus", out, flags=re.IGNORECASE)
    out = re.sub(r"\be\.g\.", "for example", out, flags=re.IGNORECASE)
    out = re.sub(r"\bi\.e\.", "that is", out, flags=re.IGNORECASE)
    # Units
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms/f\b", r"\1 milliseconds per frame", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*px/f\b", r"\1 pixels per frame", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*dBTP\b", r"\1 decibels true peak", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*MB\b", r"\1 megabytes", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*Hz\b", r"\1 hertz", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms\b", r"\1 milliseconds", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*s\b(?=\s|[.,!?;:]|$)", r"\1 seconds", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


@dataclass
class PronunciationEngine:
    """Applies text normalization + model-specific phoneme/respelling overrides."""

    kokoro_phonemes: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KOKORO_PHONEMES))
    plain_respellings: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PLAIN_RESPELLINGS))

    def prepare(
        self,
        text: str,
        *,
        provider: str,
        extra_overrides: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, str]:
        """Return `(tts_input_text, clean_display_text)` — captions ALWAYS stay clean!"""
        display = text.strip()
        norm = normalize_text(display)
        if provider == "kokoro":
            # Expand pure acronyms/respellings without inline phonemes first (skip terms that have Misaki IPA!)
            phon = dict(self.kokoro_phonemes)
            if extra_overrides:
                phon.update(extra_overrides)
            out = norm
            for term, repl in sorted(self.plain_respellings.items(), key=lambda kv: -len(kv[0])):
                if term in phon:
                    continue
                out = re.sub(rf"(?<![\w/]){re.escape(term)}(?![\w/])", repl, out)
            # Apply Misaki inline markdown `[term](/phonemes/)` once per word boundary
            for term, ipa in sorted(phon.items(), key=lambda kv: -len(kv[0])):
                out = re.sub(
                    rf"(?<![\[/\w]){re.escape(term)}(?![\]/\w])",
                    f"[{term}](/{ipa}/)",
                    out,
                )
            return out, display
        # Non-Misaki provider (Qwen3-TTS, etc.): plain readable respelling only
        resp = dict(self.plain_respellings)
        if extra_overrides:
            resp.update(extra_overrides)
        out = norm
        for term, repl in sorted(resp.items(), key=lambda kv: -len(kv[0])):
            out = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", repl, out)
        return out, display


PRONUNCIATION_TEST_FIXTURES: List[dict] = [
    {"id": "brand_terms", "input": "CreatorOS connects MotionForge and VoiceForge.", "must_contain_kokoro": ["[CreatorOS](/", "[MotionForge](/", "[VoiceForge](/"]},
    {"id": "character_names", "input": "Kavi asked Mira about the audio.", "must_contain_kokoro": ["[Kavi](/kˈɑvi/)", "[Mira](/mˈiɹə/)"]},
    {"id": "tech_terms", "input": "MLX runs Python, inverse kinematics, and procedural animation.", "must_contain_kokoro": ["MLX", "Python", "inverse kinematics"]},
    {"id": "units_dates", "input": "On 2027-01-02 we hit 0.965 ms/f and -14.5 LUFS at -2.3 dBTP.", "must_contain_plain": ["January two, 2027", "milliseconds per frame", "luffs", "decibels true peak"]},
    {"id": "acronyms", "input": "IK, FK, LBS, XPBD, and espeak-ng power VF-08.", "must_contain_plain": ["I K", "F K", "linear blend skinning", "X P B D", "e-speak N G"]},
]

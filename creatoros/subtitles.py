"""Subtitle alignment & animated ASS generator (adapted from MoneyPrinterTurbo subtitle.py, MIT)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from loguru import logger


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def align_segments_words(
    segments_info: list[dict],
    model_size: str = "tiny.en",
    device: str = "cpu",
    compute_type: str = "int8",
) -> list[dict]:
    """Align each segment WAV separately and offset by cumulative timeline start.

    Prevents Whisper from skipping early audio due to initial_prompt hallucinations
    and eliminates timestamp drift across a full video.
    """
    from faster_whisper import WhisperModel

    logger.info(f"Loading faster-whisper '{model_size}' ({device}/{compute_type}) for per-segment alignment...")
    model = WhisperModel(model_size_or_path=model_size, device=device, compute_type=compute_type)
    all_words: list[dict] = []
    offset_s = 0.0
    for seg in segments_info:
        wav_path = seg["wav_path"]
        seg_dur = float(seg["duration"])
        transcribed, _ = model.transcribe(
            str(wav_path),
            beam_size=5,
            word_timestamps=True,
            vad_filter=False,
            language="en",
            condition_on_previous_text=False,
        )
        seg_words = 0
        for tseg in transcribed:
            if not tseg.words:
                continue
            for w in tseg.words:
                token = w.word.strip()
                if not token:
                    continue
                # Fix common Whisper tiny.en time-string tokenization quirks (e.g. "3 -14" -> "3:14")
                if token.startswith("-") and token[1:].isdigit() and all_words and all_words[-1]["word"].isdigit():
                    all_words[-1]["word"] = f"{all_words[-1]['word']}:{token[1:]}"
                    all_words[-1]["end"] = round(offset_s + min(seg_dur, max(float(w.start) + 0.05, float(w.end))), 3)
                    continue
                start = offset_s + max(0.0, float(w.start))
                end = offset_s + min(seg_dur, max(float(w.start) + 0.05, float(w.end)))
                all_words.append({"word": token, "start": round(start, 3), "end": round(end, 3)})
                seg_words += 1
        logger.info(f"  Aligned {seg['id']} (+{offset_s:.2f}s): {seg_words} words")
        offset_s += seg_dur
    logger.info(f"Total aligned words: {len(all_words)}")
    return all_words


def _group_into_phrases(words: list[dict], max_words: int = 4, max_chars: int = 24) -> list[list[dict]]:
    """Group words into tight, readable vertical-video caption chunks with no overlaps."""
    phrases: list[list[dict]] = []
    current: list[dict] = []
    current_len = 0
    for w in words:
        token = w["word"]
        add_len = len(token) + (1 if current else 0)
        pause_gap = (w["start"] - current[-1]["end"]) if current else 0.0
        ends_punct = current and current[-1]["word"].endswith((".", "?", "!", "—", ";", ":"))
        if current and (
            len(current) >= max_words
            or (current_len + add_len > max_chars and len(current) >= 2)
            or pause_gap > 0.45
            or ends_punct
        ):
            phrases.append(current)
            current = []
            current_len = 0
        current.append(w)
        current_len += len(token) + (1 if len(current) > 1 else 0)
    if current:
        phrases.append(current)
    return phrases


def write_srt_and_ass(
    words: list[dict],
    srt_path: Path,
    ass_path: Path,
    alignment_json: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    font_name: str = "Georgia",
    font_size: int = 64,
    keywords: set[str] | None = None,
    style: str = "classic",
) -> None:
    """Write standard SRT plus high-contrast ASS subtitles (classic or pill box)."""
    kw = {k.lower().strip(".,!?;:\"'") for k in (keywords or set())}
    phrases = _group_into_phrases(words, max_words=4, max_chars=26)

    # 1. Build clean SRT (no overlaps)
    srt_lines: list[str] = []
    for idx, phrase in enumerate(phrases, start=1):
        start = phrase[0]["start"]
        end = phrase[-1]["end"]
        if idx < len(phrases):
            next_start = phrases[idx][0]["start"]
            end = min(end, next_start - 0.02) if next_start > start + 0.1 else end
        text = " ".join(w["word"] for w in phrase)
        wrapped = "\n".join(textwrap.wrap(text, width=22))
        srt_lines.append(f"{idx}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{wrapped}\n")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # 2. Build ASS with active-word highlight (ASS colors are &HAABBGGRR&)
    if style == "pill":
        # Dark translucent pill box + bold clean sans-serif (like The_Last_Human_Online.mp4!)
        style_line = (
            f"Style: Default,{font_name},{font_size},"
            f"&H00FFFFFF,&H0064D5FF,&H50080E14,&H50080E14,1,0,0,0,100,100,0.5,0,3,18,0,2,80,80,360,1"
        )
    else:
        style_line = (
            f"Style: Default,{font_name},{font_size},"
            f"&H00F2EFE9,&H003838D9,&H0008080A,&H96000000,1,0,0,0,100,100,1,0,1,4.5,2.5,2,90,90,340,1"
        )
    header = f"""[Script Info]
Title: CreatorOS Subtitles
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for p_idx, phrase in enumerate(phrases):
        phrase_end = phrase[-1]["end"]
        if p_idx + 1 < len(phrases):
            next_start = phrases[p_idx + 1][0]["start"]
            if next_start > phrase[0]["start"] + 0.1:
                phrase_end = min(phrase_end + 0.12, next_start - 0.02)

        for w_idx, active_word in enumerate(phrase):
            ev_start = active_word["start"]
            if w_idx + 1 < len(phrase):
                ev_end = max(ev_start + 0.05, phrase[w_idx + 1]["start"])
            else:
                ev_end = max(ev_start + 0.08, phrase_end)
            if ev_end <= ev_start:
                continue

            parts = []
            for j, w in enumerate(phrase):
                raw = _ass_escape(w["word"])
                clean = w["word"].lower().strip(".,!?;:\"'—")
                if j == w_idx:
                    # Active word: eerie crimson-amber glow + subtle scale pop
                    color = "&H003344FF&" if clean in kw else "&H0064D5FF&"
                    parts.append(f"{{\\c{color}\\fscx108\\fscy108}}{raw}{{\\r}}")
                elif clean in kw:
                    parts.append(f"{{\\c&H006B6BFF&}}{raw}{{\\r}}")
                else:
                    parts.append(raw)
            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_fmt_ass_time(ev_start)},{_fmt_ass_time(ev_end)},Default,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    alignment_json.write_text(
        json.dumps({"words": words, "phrase_count": len(phrases), "event_count": len(events)}, indent=2) + "\n",
        encoding="utf-8",
    )

"""Reusable Kokoro-82M Experiment Narrator for Render Sandbox (`sandbox_narrator.py`).

Generates a crisp, plain-English voiceover explaining:
  1. What we experimented (objective)
  2. With what (model, technique, or hardware)
  3. What we got (real measured result & honest limitations)

Uses the existing isolated `.venv-kokoro` worker via `creatoros.tts_client` (Apache-2.0, local,
zero paid APIs) and masters audio to EBU R128 (-14 LUFS / -1.8 dBTP AAC 48 kHz stereo).
Also provides `classify_rs_destination()` so too-short or unpublishable clips are routed
automatically to `Non_Publishable/` instead of the main `RS` feed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from creatoros.config import AUDIO_SAMPLE_RATE, VOICE_PROFILES, resolve_ffmpeg, resolve_ffprobe
from creatoros.tts_client import synthesize_project_segments

MIN_RS_DURATION_S = 10.0


def classify_rs_destination(
    duration_s: float,
    *,
    is_duplicate_variant: bool = False,
    qa_passed: bool = True,
    license_cleared: bool = True,
) -> tuple[str, list[str]]:
    """Route an experiment to `'RS'` (publishable) or `'Non_Publishable'` with explicit reasons."""
    reasons: list[str] = []
    if duration_s < MIN_RS_DURATION_S:
        reasons.append(f"too_short:{duration_s:.1f}s<{MIN_RS_DURATION_S:.0f}s")
    if is_duplicate_variant:
        reasons.append("redundant_variant")
    if not qa_passed:
        reasons.append("qa_failed")
    if not license_cleared:
        reasons.append("license_not_cleared")
    return ("RS" if not reasons else "Non_Publishable"), reasons


def build_experiment_narration_script(
    *,
    experiment_id: str,
    experiment_name: str,
    what_we_tested: str,
    with_what: str,
    what_we_got: str,
    limitations: str = "",
) -> str:
    """Build a concise, natural spoken summary covering test, tools, result, and limits."""
    parts = [
        f"Render Sandbox experiment {experiment_id}: {experiment_name.strip()}.",
        f"What we tested: {what_we_tested.strip().rstrip('.')}.",
        f"Using {with_what.strip().rstrip('.')}.",
        f"What we got: {what_we_got.strip().rstrip('.')}.",
    ]
    if limitations.strip():
        parts.append(f"Main limitation: {limitations.strip().rstrip('.')}.")
    return " ".join(parts)


def _probe_stream_info(mp4_path: Path) -> tuple[float, bool]:
    proc = subprocess.run(
        [resolve_ffprobe(), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(mp4_path)],
        capture_output=True, text=True, check=True, timeout=20,
    )
    info = json.loads(proc.stdout)
    dur = float(info["format"]["duration"])
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return dur, has_audio


def narrate_experiment_video(
    input_mp4: Path | str,
    output_mp4: Path | str,
    *,
    experiment_id: str,
    experiment_name: str,
    what_we_tested: str,
    with_what: str,
    what_we_got: str,
    limitations: str = "",
    voice_profile_name: str = "technical_presenter",
    bg_audio_gain: float = 0.22,
    device: str = "mps",
) -> dict:
    """Synthesize Kokoro-82M narration and mux cleanly into `output_mp4` (`-c:v copy`)."""
    src = Path(input_mp4).expanduser().resolve()
    dst = Path(output_mp4).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")

    profile = VOICE_PROFILES[voice_profile_name]
    script_text = build_experiment_narration_script(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        what_we_tested=what_we_tested,
        with_what=with_what,
        what_we_got=what_we_got,
        limitations=limitations,
    )
    vid_dur, has_audio = _probe_stream_info(src)
    ffmpeg = resolve_ffmpeg()

    with tempfile.TemporaryDirectory(prefix="rs_narr_") as td:
        tmp = Path(td)
        tts_out = synthesize_project_segments(
            [{"id": "narration", "text": script_text}],
            profile,
            tmp / "tts",
            device=device,
        )
        narr_wav = Path(tts_out["segments"][0]["path"])
        narr_dur = float(tts_out["segments"][0]["duration"])

        # Pad or keep narration clean; never clip the video stream
        mixed_wav = tmp / "mixed.wav"
        if has_audio:
            filter_complex = (
                f"[0:a]volume={bg_audio_gain:.2f},aresample={AUDIO_SAMPLE_RATE}[bg];"
                f"[1:a]aresample={AUDIO_SAMPLE_RATE},apad[vo];"
                f"[bg][vo]amix=inputs=2:duration=first:dropout_transition=0[out]"
            )
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src), "-i", str(narr_wav),
                "-filter_complex", filter_complex, "-map", "[out]",
                "-t", f"{vid_dur:.3f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", str(mixed_wav),
            ], check=True, timeout=60)
        else:
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(narr_wav),
                "-af", f"aresample={AUDIO_SAMPLE_RATE},apad",
                "-t", f"{vid_dur:.3f}", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", str(mixed_wav),
            ], check=True, timeout=60)

        # Two-pass EBU R128 loudness mastering (-14 LUFS / -1.8 dBTP)
        p1 = subprocess.run([
            ffmpeg, "-hide_banner", "-y", "-i", str(mixed_wav),
            "-af", "loudnorm=I=-14:TP=-1.8:LRA=11:print_format=json", "-f", "null", "-",
        ], capture_output=True, text=True, check=True, timeout=60)
        m = re.search(r"\{[\s\S]*?\}", p1.stderr)
        if not m:
            raise RuntimeError(f"loudnorm pass 1 failed: {p1.stderr[-400:]}")
        st = json.loads(m.group(0))
        af = (
            f"loudnorm=I=-14:TP=-1.8:LRA=11:"
            f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
            f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
            f"offset={st['target_offset']}:linear=true,alimiter=limit=0.76:level=disabled"
        )
        master_m4a = tmp / "master.m4a"
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(mixed_wav),
            "-af", af, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "aac", "-b:a", "192k",
            str(master_m4a),
        ], check=True, timeout=60)

        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src), "-i", str(master_m4a),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-movflags", "+faststart", str(dst),
        ], check=True, timeout=60)

    destination, reasons = classify_rs_destination(vid_dur)
    return {
        "output_mp4": str(dst),
        "experiment_id": experiment_id,
        "voice_profile": voice_profile_name,
        "script": script_text,
        "narration_duration_s": round(narr_dur, 3),
        "video_duration_s": round(vid_dur, 3),
        "narration_fits_video": narr_dur <= vid_dur + 0.2,
        "recommended_folder": destination,
        "routing_reasons": reasons,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Add Kokoro-82M experiment voiceover to a Render Sandbox MP4.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--id", required=True, dest="experiment_id")
    p.add_argument("--name", required=True)
    p.add_argument("--tested", required=True)
    p.add_argument("--with", required=True, dest="with_what")
    p.add_argument("--got", required=True)
    p.add_argument("--limits", default="")
    p.add_argument("--voice", default="technical_presenter")
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    res = narrate_experiment_video(
        args.input, args.output,
        experiment_id=args.experiment_id,
        experiment_name=args.name,
        what_we_tested=args.tested,
        with_what=args.with_what,
        what_we_got=args.got,
        limitations=args.limits,
        voice_profile_name=args.voice,
        device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""TTS provider router with error classification & subprocess memory isolation.

Reuses the provider contract principles from MoneyPrinterTurbo's self_hosted.py (MIT).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from loguru import logger

from creatoros.config import VENV_KOKORO_PYTHON, VENV_QWEN_PYTHON, VoiceProfile


class TTSError(RuntimeError):
    def __init__(self, message: str, category: str = "generation_error"):
        super().__init__(message)
        self.category = category


def synthesize_project_segments(
    segments: list[dict],
    profile: VoiceProfile,
    out_dir: Path,
    *,
    device: str = "mps",
    timeout: float = 300.0,
) -> dict:
    """Invoke an isolated TTS worker process so 100% of model RAM is reclaimed on exit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "tts_request.json"
    manifest_path.write_text(
        json.dumps(
            {
                "voice_id": profile.voice_id,
                "lang_code": profile.lang_code,
                "speed": profile.speed,
                "instruct": profile.instruct,
                "segments": segments,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if profile.provider == "kokoro":
        worker_python = VENV_KOKORO_PYTHON
        worker_script = Path(__file__).resolve().parent / "tts_worker_kokoro.py"
        if not worker_python.is_file():
            raise TTSError("Kokoro venv missing at .venv-kokoro", category="unavailable")
        cmd = [
            str(worker_python),
            str(worker_script),
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out_dir),
            "--device",
            device,
        ]
    elif profile.provider == "qwen3_tts":
        worker_python = VENV_QWEN_PYTHON
        worker_script = Path(__file__).resolve().parent / "tts_worker_qwen.py"
        if not worker_python.is_file():
            raise TTSError("Qwen3-TTS venv missing at .venv-qwen-tts", category="unavailable")
        cmd = [
            str(worker_python),
            str(worker_script),
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out_dir),
            "--device",
            device,
        ]
    else:
        raise TTSError(
            f"Unsupported local provider: {profile.provider}",
            category="model_unavailable",
        )

    logger.info(
        f"TTS start: provider={profile.provider} voice={profile.voice_id} "
        f"device={device} segments={len(segments)}"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TTSError(f"TTS worker timed out after {timeout}s", category="timeout") from exc

    if proc.returncode != 0:
        # Never retry silently if the model failed — report exact stderr.
        raise TTSError(
            f"TTS worker exited {proc.returncode}: {proc.stderr[-1500:]}",
            category="generation_error",
        )

    summary_path = out_dir / "tts_manifest.json"
    if not summary_path.is_file():
        raise TTSError("TTS worker did not write tts_manifest.json", category="generation_error")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.success(
        f"TTS done in {summary['elapsed_seconds']:.2f}s "
        f"(total audio {sum(s['duration'] for s in summary['segments']):.2f}s)"
    )
    return summary

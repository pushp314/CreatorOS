"""Generate structured CreatorOS project.json scripts using local Ollama (₹0, offline).

Usage:
    .venv-core/bin/python -m creatoros.script_gen \
        --topic "The Elevator That Stops on Floor 13" \
        --project-name elevator-13-001 \
        --style horror \
        --model qwen2.5-coder:7b
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import requests
from loguru import logger

from creatoros.config import PROJECTS_DIR

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

VISUAL_KINDS = ("clock_314", "hallway_mirror", "lagging_reflection", "breathing_glass", "eyes_open_twist", "final_dark")
MOTIONS = ("zoom_in_slow", "pan_down", "zoom_in_tense", "zoom_out_slow", "drift_up")

SYSTEM_PROMPT = """You write short, punchy, suspenseful 45-second vertical YouTube Shorts scripts.
Return ONLY valid JSON (no markdown fences, no commentary) matching this exact schema:
{
  "title": "short catchy title under 60 chars",
  "keywords": ["6 to 10 dramatic single words from the script for subtitle highlighting"],
  "scenes": [
    {
      "id": "scene_001",
      "visual_kind": "one of: clock_314, hallway_mirror, lagging_reflection, breathing_glass, eyes_open_twist, final_dark",
      "motion": "one of: zoom_in_slow, pan_down, zoom_in_tense, zoom_out_slow, drift_up",
      "pause_after": 0.45,
      "narration": "1 to 2 spoken sentences, natural pacing, no stage directions"
    }
  ]
}
Write EXACTLY 6 scenes totaling 105-125 spoken words (~42-48 seconds). Scene 5 must be the twist; scene 6 is the chilling closing warning."""


def _extract_json(raw: str) -> dict:
    # Strip <think>...</think> blocks if using reasoning models like deepseek-r1
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Ollama did not return valid JSON: {cleaned[:300]}")
    return json.loads(cleaned[start : end + 1])


def generate_project_json(
    topic: str,
    project_name: str,
    *,
    model: str = "qwen2.5-coder:7b",
    style: str = "horror",
    voice_profile: str = "storyteller",
    ollama_url: str = OLLAMA_URL,
    timeout: float = 180.0,
) -> Path:
    prompt = f"{SYSTEM_PROMPT}\n\nGenre/style: {style}\nTopic: {topic}\nReturn the JSON now."
    logger.info(f"Generating 6-scene script via Ollama '{model}' for topic: {topic!r}...")
    resp = requests.post(
        ollama_url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.75, "num_predict": 1200},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    parsed = _extract_json(payload.get("response", ""))

    scenes = []
    for idx, sc in enumerate(parsed.get("scenes", [])[:6], start=1):
        narration = str(sc.get("narration", "")).strip()
        if not narration:
            continue
        vk = sc.get("visual_kind", VISUAL_KINDS[min(idx - 1, len(VISUAL_KINDS) - 1)])
        if vk not in VISUAL_KINDS:
            vk = VISUAL_KINDS[min(idx - 1, len(VISUAL_KINDS) - 1)]
        mo = sc.get("motion", MOTIONS[min(idx - 1, len(MOTIONS) - 1)])
        if mo not in MOTIONS:
            mo = MOTIONS[min(idx - 1, len(MOTIONS) - 1)]
        scenes.append(
            {
                "id": f"scene_{idx:03d}",
                "visual_kind": vk,
                "motion": mo,
                "pause_after": float(sc.get("pause_after", 0.45)),
                "narration": narration,
            }
        )
    if len(scenes) < 4:
        raise ValueError(f"Expected 6 scenes from Ollama, got {len(scenes)}")

    project = {
        "project_name": project_name,
        "title": str(parsed.get("title", topic))[:80],
        "language": "en",
        "target_duration": 45,
        "min_duration": 35,
        "max_duration": 55,
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "voice_profile": voice_profile,
        "visual_style": f"cinematic_{style}",
        "subtitle_font": "Georgia",
        "subtitle_font_size": 62,
        "bgm_volume": 0.34,
        "whisper_model": "tiny.en",
        "twist_scene_id": f"scene_{min(5, len(scenes)):03d}",
        "keywords": [str(k).strip().lower() for k in parsed.get("keywords", []) if str(k).strip()],
        "scenes": scenes,
    }
    out_path = PROJECTS_DIR / project_name / "project.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
    logger.success(f"Saved generated project manifest: {out_path} ({len(scenes)} scenes)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--style", default="horror")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--voice-profile", default="storyteller")
    args = parser.parse_args()
    out = generate_project_json(
        args.topic,
        args.project_name,
        model=args.model,
        style=args.style,
        voice_profile=args.voice_profile,
    )
    print(str(out))


if __name__ == "__main__":
    main()

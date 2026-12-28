"""Universal Prompt -> Storyboard Director (local Ollama with auto-unload + JSON paste mode).

Supports both CreatorOS engines from a single plain-English topic/prompt:
- story_cut: rapid 2-4s cuts combining local MLX dark-anime art + animated smartphone UI + FX/SFX
- cartoon_fable: 30 FPS expressive stick-figure ('Mina') over 2-3 photorealistic MLX backgrounds + kiosk
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests
from loguru import logger

from creatoros.asset_cleanup import list_library_assets
from creatoros.config import PROJECTS_DIR, ROOT_DIR

OLLAMA_URL = "http://127.0.0.1:11434"

STORY_CUT_SCHEMA = """Return ONLY valid JSON (no markdown fences, no commentary) matching:
{
  "title": "catchy short title under 55 chars",
  "keywords": ["6 to 10 dramatic single words from narration"],
  "scenes": [
    {
      "id": "shot_01",
      "kind": "ui_scene",
      "ui_kind": "counter_drop",
      "header": "GLOBAL GRID",
      "sub_label": "DEVICES ONLINE",
      "start_count": 8142900000,
      "end_count": 1,
      "sfx": "ping",
      "sfx_offset": 1.6,
      "pause_after": 0.25,
      "narration": "short punchy spoken line"
    },
    {
      "id": "shot_02",
      "kind": "mlx_image",
      "prompt": "vivid dark anime illustration prompt, vertical framing, no text, no watermarks",
      "seed": 4101,
      "motion": "zoom_in_fast",
      "rain": true,
      "shake": false,
      "flicker": false,
      "pause_after": 0.22,
      "narration": "short punchy spoken line"
    }
  ]
}
Allowed ui_kind values and fields:
- counter_drop: header, sub_label, start_count, end_count
- incoming_call: caller, subtitle
- live_chat: sender, banner, incoming, reply
- alert_zero: header, sub_label, status
Allowed motion: zoom_in_fast, zoom_out_slow, pan_down, snap_zoom
Allowed sfx: ping, ring, sting, braam, disconnect, door_creak, footsteps, riser, thunder, glitch, heartbeat (or omit sfx)
Allowed ambience (top-level): rain_night, hallway_hum, radio_static, storm_thunder
Optional on ONE dramatic mlx_image scene: "title_behind": "2-3 WORD UPPERCASE HOOK"
Write 8-9 tight scenes totaling 55-72 spoken words (~28-35 seconds). Mix 3-4 ui_scene cuts and 4-5 mlx_image cuts (or 3 hero mlx_image cuts when fast mode is requested). End the last line mid-thought with "—" so it loops seamlessly into shot_01!"""

CARTOON_FABLE_SCHEMA = """Return ONLY valid JSON (no markdown fences, no commentary) matching:
{
  "title": "catchy fable title under 55 chars",
  "keywords": ["6 to 9 single dramatic words from narration"],
  "backgrounds": {
    "alley": {"prompt": "photorealistic night wet neon urban alley, open space on left and right, vertical 9:16, no people, no text", "seed": 6201},
    "reward": {"prompt": "photorealistic luxury night penthouse pool or sports car street, open floor foreground, vertical 9:16, no people, no text", "seed": 6202}
  },
  "scenes": [
    {
      "id": "shot_01",
      "bg": "alley",
      "tint": "neutral",
      "has_kiosk": true,
      "kiosk_mode": "idle",
      "kiosk_header": "1 WISH = $5,000",
      "accent": [34, 211, 238],
      "pose": "holding_mug",
      "mood": "tired_curious",
      "stage": 0,
      "rain": true,
      "cash_pile": 0,
      "falling_cash": false,
      "sleep_orbs": false,
      "shadow_eyes": false,
      "red_strobe": false,
      "pause_after": 0.30,
      "narration": "short punchy first-person line"
    }
  ]
}
Allowed tint: neutral, dark_moody, crimson, blackout_red
Allowed kiosk_mode: idle, complete, overdraw, warning, declined_skull, countdown
Allowed pose: holding_mug, squint_shock, tap_button, hug_cash, cool_flex, arms_up_party, mash_button, hands_tremble, reach_desperate, clutch_head
Allowed mood: tired_curious, curious, smug_bold, sparkle_joy, sunglasses_smug, rich_manic, jittery_bags, bloodshot_panic, terror_hallucination, countdown_horror
Allowed stage: 0 (fresh), 1 (rich/smug), 2 (eye bags/jitter), 3 (pale bloodshot panic)
Write EXACTLY 10 snappy scenes totaling 50-65 spoken words (~25-30 seconds). Progress stage 0 -> 1 -> 2 -> 3 with a dramatic twist and countdown finale!"""


def list_ollama_models(ollama_url: str = OLLAMA_URL) -> list[str]:
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=2.5)
        if r.status_code != 200:
            return []
        return [m["name"] for m in r.json().get("models", []) if m.get("name")]
    except Exception:
        return []


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32]
    return s or "creatoros-short"


def _extract_json(raw: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM did not return valid JSON: {cleaned[:280]}")
    return json.loads(cleaned[start : end + 1])


def normalize_project(
    parsed: dict,
    *,
    engine: str,
    project_name: str,
    voice_profile: str,
    fast_mode: bool = False,
    reuse_library: bool = True,
) -> dict:
    """Validate & auto-repair LLM/pasted JSON into a guaranteed-runnable CreatorOS project.json."""
    title = str(parsed.get("title", project_name))[:80]
    keywords = [str(k).strip().lower() for k in parsed.get("keywords", []) if str(k).strip()][:12]
    raw_scenes = parsed.get("scenes", [])
    if not raw_scenes:
        raise ValueError("Storyboard JSON contains no scenes.")

    if engine == "story_cut":
        scenes = []
        valid_ui = {"counter_drop", "incoming_call", "live_chat", "alert_zero"}
        valid_mot = {"zoom_in_fast", "zoom_out_slow", "pan_down", "snap_zoom"}
        valid_sfx = {"ping", "ring", "sting", "braam", "disconnect", "door_creak", "footsteps", "riser", "thunder", "glitch", "heartbeat"}
        valid_amb = {"rain_night", "hallway_hum", "radio_static", "storm_thunder"}
        for idx, sc in enumerate(raw_scenes[:10], start=1):
            narr = str(sc.get("narration", "")).strip()
            if not narr:
                continue
            kind = sc.get("kind", "mlx_image")
            sid = f"shot_{idx:02d}"
            if kind == "ui_scene" and sc.get("ui_kind") in valid_ui:
                ui_k = sc["ui_kind"]
                entry = {
                    "id": sid,
                    "kind": "ui_scene",
                    "ui_kind": ui_k,
                    "pause_after": float(sc.get("pause_after", 0.24)),
                    "narration": narr,
                }
                if ui_k == "counter_drop":
                    entry.update({
                        "header": str(sc.get("header", "GLOBAL GRID")),
                        "sub_label": str(sc.get("sub_label", "DEVICES ONLINE")),
                        "start_count": int(sc.get("start_count", 8142900000)),
                        "end_count": int(sc.get("end_count", 1)),
                    })
                elif ui_k == "incoming_call":
                    entry.update({
                        "caller": str(sc.get("caller", "Mom")),
                        "subtitle": str(sc.get("subtitle", "Calling")),
                    })
                elif ui_k == "live_chat":
                    entry.update({
                        "sender": str(sc.get("sender", "Unknown")),
                        "banner": str(sc.get("banner", "1 device joined")),
                        "incoming": str(sc.get("incoming", "Don't turn around.")),
                        "reply": str(sc.get("reply", "Who is this?")),
                        "dots_at": 0.70,
                    })
                elif ui_k == "alert_zero":
                    entry.update({
                        "header": str(sc.get("header", "GLOBAL GRID")),
                        "sub_label": str(sc.get("sub_label", "DEVICES ONLINE")),
                        "status": str(sc.get("status", "Connection lost")),
                    })
                if sc.get("sfx") in valid_sfx:
                    entry["sfx"] = sc["sfx"]
                    entry["sfx_offset"] = float(sc.get("sfx_offset", 0.15))
                scenes.append(entry)
            else:
                mot = sc.get("motion", "zoom_in_fast")
                if mot not in valid_mot:
                    mot = "zoom_in_fast"
                entry = {
                    "id": sid,
                    "kind": "mlx_image",
                    "prompt": str(sc.get("prompt", f"dark moody cinematic scene illustrating: {narr}")).strip(),
                    "seed": int(sc.get("seed", 4100 + idx)),
                    "gen_width": 512 if fast_mode else 576,
                    "gen_height": 896 if fast_mode else 1024,
                    "motion": mot,
                    "rain": bool(sc.get("rain", True)),
                    "shake": bool(sc.get("shake", False)),
                    "flicker": bool(sc.get("flicker", False)),
                    "pause_after": float(sc.get("pause_after", 0.22)),
                    "narration": narr,
                }
                if sc.get("title_behind"):
                    entry["title_behind"] = str(sc["title_behind"]).strip().upper()[:24]
                if sc.get("sfx") in valid_sfx:
                    entry["sfx"] = sc["sfx"]
                    entry["sfx_offset"] = float(sc.get("sfx_offset", 0.10))
                scenes.append(entry)

        amb = str(parsed.get("ambience", "")).strip().lower()
        if amb not in valid_amb:
            blob = (title + " " + " ".join(keywords) + " " + " ".join(s.get("narration", "") for s in scenes)).lower()
            if any(w in blob for w in ("subway", "train", "hallway", "corridor", "elevator", "basement", "hospital")):
                amb = "hallway_hum"
            elif any(w in blob for w in ("storm", "thunder", "lightning")):
                amb = "storm_thunder"
            elif any(w in blob for w in ("radio", "static", "broadcast", "frequency", "tv")):
                amb = "radio_static"
            else:
                amb = "rain_night"
        # Auto-repair degenerate counter_drop (e.g. 0 -> 0) and ensure at least one dramatic title_behind hook
        has_title_behind = any(bool(s.get("title_behind")) for s in scenes)
        for s in scenes:
            if s.get("ui_kind") == "counter_drop" and int(s.get("start_count", 0)) == int(s.get("end_count", 0)):
                s["start_count"] = 120
                s["end_count"] = 0
            if not has_title_behind and s.get("kind") == "mlx_image":
                tm = re.search(r"\b(\d{1,2}:\d{2})\b", " ".join(sc.get("narration", "") for sc in scenes))
                s["title_behind"] = tm.group(1) if tm else (title.upper().split()[0][:10] if title else "MIDNIGHT")
                has_title_behind = True
        return {
            "project_name": project_name,
            "engine": "story_cut",
            "title": title,
            "character_bible": "assets/characters/dark_anime_protag.json",
            "voice_profile": voice_profile or "storyteller",
            "ambience": amb,
            "sfx_engine": "auto",
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "min_duration": 20,
            "max_duration": 52,
            "bgm_volume": 0.44,
            "subtitle_style": "pill",
            "subtitle_font": "Helvetica Neue",
            "subtitle_font_size": 52,
            "whisper_model": "tiny.en",
            "thumb_time_s": 5.5,
            "keywords": keywords,
            "scenes": scenes,
        }

    # cartoon_fable
    bgs_in = parsed.get("backgrounds") or {}
    backgrounds: dict[str, dict] = {}
    for idx, (bg_id, spec) in enumerate(list(bgs_in.items())[:3], start=1):
        clean_id = _slugify(bg_id) or f"bg{idx}"
        backgrounds[clean_id] = {
            "seed": int(spec.get("seed", 6200 + idx)),
            "gen_width": 512,
            "gen_height": 896,
            "steps": 4,
            "quantize": 4,
            "prompt": str(spec.get("prompt", "photorealistic wet night city street, vertical framing, no people, no text")),
        }
    if not backgrounds:
        backgrounds["alley"] = {
            "seed": 6201,
            "gen_width": 512,
            "gen_height": 896,
            "steps": 4,
            "quantize": 4,
            "prompt": "photorealistic cinematic night wet neon urban alley, open space left and right, vertical 9:16, no people, no text",
        }
    # Optional: link reusable cached background if user ticked reuse_library
    if reuse_library:
        lib = [a for a in list_library_assets() if a.get("kind") == "background"]
        for bg_id, spec in backgrounds.items():
            for a in lib:
                if bg_id in a["name"].lower() or (bg_id == "reward" and "penthouse" in a["name"].lower()):
                    spec["reuse_path"] = str(ROOT_DIR / a["rel_path"])
                    break

    bg_keys = list(backgrounds.keys())
    valid_poses = {"holding_mug", "squint_shock", "tap_button", "hug_cash", "cool_flex", "arms_up_party", "mash_button", "hands_tremble", "reach_desperate", "clutch_head"}
    valid_moods = {"tired_curious", "curious", "smug_bold", "sparkle_joy", "sunglasses_smug", "rich_manic", "jittery_bags", "bloodshot_panic", "terror_hallucination", "countdown_horror"}
    valid_modes = {"idle", "complete", "overdraw", "warning", "declined_skull", "countdown"}
    valid_tints = {"neutral", "dark_moody", "crimson", "blackout_red"}
    scenes = []
    for idx, sc in enumerate(raw_scenes[:10], start=1):
        narr = str(sc.get("narration", "")).strip()
        if not narr:
            continue
        bg = sc.get("bg", bg_keys[0])
        if bg not in backgrounds:
            bg = bg_keys[0]
        pose = sc.get("pose", "holding_mug")
        mood = sc.get("mood", "tired_curious")
        kmode = sc.get("kiosk_mode", "idle")
        tint = sc.get("tint", "neutral")
        stage = max(0, min(3, int(sc.get("stage", 0))))
        has_kiosk = bool(sc.get("has_kiosk", bg == bg_keys[0]))
        entry = {
            "id": f"shot_{idx:02d}",
            "bg": bg,
            "tint": tint if tint in valid_tints else "neutral",
            "has_kiosk": has_kiosk,
            "kiosk_mode": kmode if kmode in valid_modes else "idle",
            "kiosk_header": str(sc.get("kiosk_header", "DEAL = $2,000"))[:20],
            "accent": sc.get("accent", [34, 211, 238] if stage == 0 else ([52, 211, 153] if stage == 1 else ([245, 158, 11] if stage == 2 else [239, 68, 68]))),
            "char_x": 310 if has_kiosk else 510,
            "char_y": 1565 if has_kiosk else 1525,
            "char_scale": 0.96 if has_kiosk else 1.02,
            "kiosk_x": 830,
            "kiosk_y": 1120,
            "kiosk_scale": 0.96,
            "pose": pose if pose in valid_poses else "holding_mug",
            "mood": mood if mood in valid_moods else "tired_curious",
            "stage": stage,
            "rain": bool(sc.get("rain", has_kiosk)),
            "cash_eject": bool(sc.get("cash_eject", kmode == "complete")),
            "cash_pile": int(sc.get("cash_pile", 0 if stage == 0 else (4 if stage == 1 else 8))),
            "falling_cash": bool(sc.get("falling_cash", not has_kiosk)),
            "sleep_orbs": bool(sc.get("sleep_orbs", kmode == "complete")),
            "shadow_eyes": bool(sc.get("shadow_eyes", stage >= 3 and kmode in ("declined_skull", "countdown"))),
            "red_strobe": bool(sc.get("red_strobe", stage >= 3 and kmode in ("declined_skull", "countdown"))),
            "shake_amp": 0.0 if stage <= 1 else (3.0 if stage == 2 else 7.0),
            "zoom_from": 1.0,
            "zoom_to": 1.06,
            "pause_after": float(sc.get("pause_after", 0.35 if idx < len(raw_scenes) else 0.95)),
            "narration": narr,
        }
        if kmode == "complete":
            entry["sfx"] = [{"kind": "cha_ching", "offset": 0.22}]
        elif kmode == "declined_skull":
            entry["sfx"] = [{"kind": "error_buzzer", "offset": 0.06}]
        elif kmode == "countdown":
            entry["sfx"] = [{"kind": "countdown_beeps", "offset": 0.05}]
        elif kmode == "warning":
            entry["sfx"] = [{"kind": "sting", "offset": 0.05}]
        elif not has_kiosk:
            entry["sfx"] = [{"kind": "whoosh_bass", "offset": 0.06}]
        scenes.append(entry)

    return {
        "project_name": project_name,
        "engine": "cartoon_fable",
        "title": title,
        "voice_profile": voice_profile or "fable_female",
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "min_duration": 20,
        "max_duration": 52,
        "bgm_volume": 0.45,
        "thumb_time_s": 10.5,
        "keywords": keywords,
        "backgrounds": backgrounds,
        "scenes": scenes,
    }


def generate_storyboard_ollama(
    topic: str,
    *,
    engine: str = "story_cut",
    model: str = "qwen2.5-coder:7b",
    voice_profile: str = "",
    project_name: str = "",
    fast_mode: bool = True,
    reuse_library: bool = True,
    ollama_url: str = OLLAMA_URL,
    timeout: float = 180.0,
) -> dict:
    """Ask local Ollama to create a storyboard JSON, then IMMEDIATELY unload Ollama from RAM (keep_alive: 0)."""
    schema = STORY_CUT_SCHEMA if engine == "story_cut" else CARTOON_FABLE_SCHEMA
    prompt = f"{schema}\n\nUser idea: {topic.strip()}\nReturn ONLY the JSON now."
    logger.info(f"Director calling Ollama '{model}' (engine={engine}) for: {topic!r}")
    resp = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,  # Free 5 GB unified RAM immediately after generation!
            "options": {"temperature": 0.72, "num_predict": 1400},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    parsed = _extract_json(resp.json().get("response", ""))
    slug = project_name.strip() or f"{_slugify(topic)}-{engine[:2]}"
    proj = normalize_project(
        parsed,
        engine=engine,
        project_name=slug,
        voice_profile=voice_profile,
        fast_mode=fast_mode,
        reuse_library=reuse_library,
    )
    out_path = PROJECTS_DIR / slug / "project.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    return proj


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate a CreatorOS project.json storyboard via local Ollama.")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--engine", default="story_cut", choices=["story_cut", "cartoon_fable"])
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--voice-profile", default="")
    parser.add_argument("--project-name", default="")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    proj = generate_storyboard_ollama(
        args.topic,
        engine=args.engine,
        model=args.model,
        voice_profile=args.voice_profile,
        project_name=args.project_name,
        fast_mode=args.fast,
    )
    print(f"Saved: {PROJECTS_DIR / proj['project_name'] / 'project.json'} ({len(proj['scenes'])} shots)")


if __name__ == "__main__":
    main()

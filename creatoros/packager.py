"""Shorts Packaging & Metadata Exporter + Automated Seamless-Loop Verifier.

Generates upload-ready packaging for any rendered CreatorOS Short:
- 3 punchy title options (curiosity gap / stakes / ultra-short)
- Platform-ready descriptions for YouTube Shorts, Instagram Reels, and TikTok
- Deduplicated targeted hashtags
- 3 cover-text hook options + rendered `cover_hook.jpg` (1080x1920)
- Automated Seamless-Loop Verifier (audio boundary RMS jump + visual boundary similarity + narrative bridge)

Saves `packaging.json`, `packaging.md`, and `cover_hook.jpg` inside `output/<project_name>/`.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import requests
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

from creatoros.config import OUTPUT_DIR, resolve_ffmpeg, resolve_ffprobe

OLLAMA_URL = "http://127.0.0.1:11434"


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _extract_pcm_window(mp4: Path, start_s: float, dur_s: float) -> np.ndarray:
    ffmpeg = resolve_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{max(0.05, dur_s):.3f}",
        "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(160, dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32)


def _extract_frame_rgb(mp4: Path, at_s: float) -> np.ndarray | None:
    ffmpeg = resolve_ffmpeg()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{max(0.0, at_s):.3f}", "-i", str(mp4),
            "-frames:v", "1", "-vf", "scale=180:320", str(tmp),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
        if res.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            return None
        return np.asarray(Image.open(tmp).convert("RGB"), dtype=np.float32)
    finally:
        tmp.unlink(missing_ok=True)


def verify_seamless_loop(mp4_path: Path, script_text: str) -> dict:
    """Analyze how cleanly the Short's ending loops back into its opening hook."""
    ffprobe = resolve_ffprobe()
    dur_res = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4_path)],
        capture_output=True, text=True, check=False, timeout=10,
    )
    try:
        dur_s = float(dur_res.stdout.strip())
    except Exception:
        dur_s = 30.0

    # 1. Audio boundary jump (last 200ms vs first 200ms RMS dB delta)
    head = _extract_pcm_window(mp4_path, 0.0, 0.22)
    tail = _extract_pcm_window(mp4_path, max(0.0, dur_s - 0.25), 0.22)
    rms_head = float(np.sqrt(np.mean(head ** 2) + 1e-10))
    rms_tail = float(np.sqrt(np.mean(tail ** 2) + 1e-10))
    db_head = 20.0 * np.log10(max(rms_head, 1e-5))
    db_tail = 20.0 * np.log10(max(rms_tail, 1e-5))
    audio_gap_db = abs(db_head - db_tail)

    # 2. Visual boundary similarity (mean luminance + normalized RGB histogram cosine)
    f_start = _extract_frame_rgb(mp4_path, 0.05)
    f_end = _extract_frame_rgb(mp4_path, max(0.05, dur_s - 0.12))
    if f_start is not None and f_end is not None:
        h1 = np.concatenate([np.histogram(f_start[:, :, c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(np.float32)
        h2 = np.concatenate([np.histogram(f_end[:, :, c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(np.float32)
        cos_sim = float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-8))
        luma_diff = float(abs(f_start.mean() - f_end.mean()))
    else:
        cos_sim, luma_diff = 0.0, 128.0

    # 3. Narrative bridge check (trailing ellipsis/em-dash/incomplete clause)
    clean_lines = [ln.strip() for ln in script_text.splitlines() if ln.strip()]
    opening = clean_lines[0] if clean_lines else ""
    ending = clean_lines[-1] if clean_lines else ""
    bridge_tokens = ("—", "--", "...", "when", "because", "and that's why", "until", "so never", "before", "that's when")
    end_low = ending.lower()
    has_bridge_punct = ending.endswith(("—", "--", "..."))
    has_bridge_word = any(end_low.endswith(w) or f" {w} " in f" {end_low} " for w in bridge_tokens)

    # Weighted 0-100 score
    audio_pts = max(0.0, 35.0 - max(0.0, audio_gap_db - 4.0) * 1.4)
    visual_pts = max(0.0, min(30.0, cos_sim * 32.0 - max(0.0, luma_diff - 18.0) * 0.25))
    narrative_pts = 35.0 if has_bridge_punct else (24.0 if has_bridge_word else 10.0)
    score = int(round(max(0.0, min(100.0, audio_pts + visual_pts + narrative_pts))))

    verdict = "SEAMLESS" if score >= 76 else ("GOOD" if score >= 55 else "NEEDS POLISH")
    tips = []
    if not has_bridge_punct:
        tips.append("End the final line mid-thought (with '—') leading straight back into your opening hook.")
    if audio_gap_db > 10.0:
        tips.append(f"Audio jumps {audio_gap_db:.1f} dB across the loop cut; shorten fade-out or keep ambience steady.")
    if cos_sim < 0.65:
        tips.append(f"Opening & ending palettes differ (similarity {cos_sim:.2f}); reuse a dark UI or same color tone.")
    if not tips:
        tips.append("Loop boundary is tight across script bridge, audio level, and visual palette.")

    return {
        "score": score,
        "verdict": verdict,
        "duration_s": round(dur_s, 2),
        "audio_gap_db": round(audio_gap_db, 1),
        "head_db": round(db_head, 1),
        "tail_db": round(db_tail, 1),
        "visual_similarity": round(cos_sim, 3),
        "luma_diff": round(luma_diff, 1),
        "narrative_bridge": has_bridge_punct or has_bridge_word,
        "opening_line": opening[:120],
        "ending_line": ending[:120],
        "tips": tips,
    }


def render_cover_hook(thumb_path: Path, out_jpg: Path, hook_text: str, accent_hex: str = "#38bdf8") -> Path:
    """Create a 1080x1920 high-contrast Shorts cover image with bold hook typography."""
    w, h = 1080, 1920
    img = Image.open(thumb_path).convert("RGB")
    sr = img.width / img.height
    tr = w / h
    if sr > tr:
        nh, nw = h, int(round(h * sr))
    else:
        nw, nh = w, int(round(w / sr))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    img = img.crop(((nw - w) // 2, (nh - h) // 2, (nw - w) // 2 + w, (nh - h) // 2 + h))

    # Subtle dark top/bottom scrim so hook text pops cleanly on YouTube/Reels grids
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(h):
        if y < h * 0.42:
            a = int(175 * (1.0 - y / (h * 0.42)) ** 1.3)
            sd.line([(0, y), (w, y)], fill=(6, 8, 14, a))
        elif y > h * 0.72:
            a = int(185 * ((y - h * 0.72) / (h * 0.28)) ** 1.2)
            sd.line([(0, y), (w, y)], fill=(6, 8, 14, a))
    canvas = Image.alpha_composite(img.convert("RGBA"), scrim)

    clean = hook_text.strip().upper()
    words = clean.split()
    lines = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [clean]
    font_sz = min(132, max(82, int(900 / max(5, max(len(l) for l in lines)) * 1.45)))
    font = _load_font(font_sz)
    d = ImageDraw.Draw(canvas)

    s = accent_hex.strip().lstrip("#")
    accent = (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)) if len(s) == 6 else (56, 189, 248)

    y = 132
    for i, ln in enumerate(lines):
        if not ln:
            continue
        bb = d.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        x = (w - tw) // 2
        fill = accent if i == len(lines) - 1 else (250, 250, 252)
        d.text((x + 4, y + 8), ln, font=font, fill=(0, 0, 0, 220))
        d.text((x, y), ln, font=font, fill=(*fill, 255), stroke_width=6, stroke_fill=(8, 10, 16, 255))
        y += int(font_sz * 1.12)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_jpg, format="JPEG", quality=92)
    return out_jpg


def _deterministic_copy(title: str, script: str, keywords: list[str], lic_mode: str, lic_label: str) -> dict:
    clean_title = (title or "Untitled Short").strip()
    kws = [re.sub(r"[^a-z0-9]", "", k.lower()) for k in keywords if len(k.strip()) > 2]
    base_tags = ["shorts", "scarystories", "storytime", "animation", "plotwist", "animehorror", "reels", "fyp"]
    hashtags = []
    for t in kws[:5] + base_tags:
        if t and f"#{t}" not in hashtags:
            hashtags.append(f"#{t}")
    hashtags = hashtags[:10]

    first_line = next((ln.strip() for ln in script.splitlines() if ln.strip()), clean_title)
    # Extract punchy dramatic hook words (avoid stopping on filler like "HE GOT A")
    stop = {"a", "an", "the", "he", "she", "it", "i", "we", "you", "my", "his", "her", "to", "of", "in", "on", "at", "got", "was", "were", "is", "are", "and", "or", "but", "for", "that", "this", "with", "when"}
    all_w = re.sub(r"[^A-Za-z0-9\s:]", "", clean_title).upper().split()
    content_w = [w for w in all_w if w.lower() not in stop]
    time_match = re.search(r"\b(\d{1,2}:\d{2}\s*(?:AM|PM)?)\b", script.upper())
    cover_1 = " ".join(content_w[:3]) if content_w else "WATCH TILL END"
    cover_2 = f"{time_match.group(1).strip()} CALL" if (time_match and "call" in clean_title.lower()) else (f"AT {time_match.group(1).strip()}" if time_match else "DON'T LOOK BACK")
    cover_3 = "WATCH TILL END"
    if cover_2 == cover_1:
        cover_2 = "WAIT FOR TWIST"

    lic_note = (
        "Non-commercial showcase (model license restricts monetization)."
        if lic_mode == "non_commercial"
        else f"License: {lic_label}."
    )
    tag_line = " ".join(hashtags[:8])
    return {
        "titles": [
            clean_title[:55],
            f"{clean_title[:40]} (Plot Twist)",
            f"Wait For The End: {clean_title[:36]}",
        ],
        "cover_hooks": [cover_1, cover_2, cover_3],
        "youtube_description": f"{first_line}\n\nWatch closely until the final second—did you catch the loop?\n\n{lic_note}\n{tag_line}",
        "reels_caption": f"{first_line} 👀\nSave this if you caught the ending.\n\n{tag_line}",
        "tiktok_caption": f"{first_line} Wait for the twist… { ' '.join(hashtags[:5]) }",
        "hashtags": hashtags,
        "source": "deterministic",
    }


def _try_ollama_copy(title: str, script: str, keywords: list[str], model: str = "qwen2.5-coder:7b") -> dict | None:
    prompt = f"""Write viral packaging JSON for a vertical 30s animated Short.
Title: {title}
Script: {script[:600]}
Keywords: {', '.join(keywords[:8])}

Return ONLY valid JSON (no markdown fences):
{{
  "titles": ["3 punchy curiosity-gap titles under 52 chars"],
  "cover_hooks": ["3 ultra-short 2-4 word UPPERCASE thumbnail hooks"],
  "youtube_description": "2 short lines + call to rewatch loop",
  "reels_caption": "1 punchy hook line + 1 CTA",
  "tiktok_caption": "1 short line ending in tension",
  "hashtags": ["8 to 10 lowercase #hashtags"]
}}"""
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "keep_alive": 0, "options": {"temperature": 0.6}},
            timeout=28,
        )
        if r.status_code != 200:
            return None
        raw = r.json().get("response", "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s == -1 or e <= s:
            return None
        d = json.loads(raw[s : e + 1])
        if not d.get("titles") or not d.get("cover_hooks"):
            return None
        d["source"] = f"ollama:{model}"
        return d
    except Exception as exc:
        logger.debug(f"Ollama packaging skipped: {exc}")
        return None


def generate_packaging(project_name: str, *, use_llm: bool = True, hook_override: str = "") -> dict:
    """Build & save packaging.json, packaging.md, and cover_hook.jpg for a rendered Short."""
    out_dir = OUTPUT_DIR / project_name
    mp4 = out_dir / "final.mp4"
    if not mp4.is_file():
        raise FileNotFoundError(f"Rendered video not found: {mp4}")

    meta_p = out_dir / "render_metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    proj_p = out_dir / "project.json"
    proj = json.loads(proj_p.read_text(encoding="utf-8")) if proj_p.is_file() else {}
    script_p = out_dir / "script.txt"
    script = script_p.read_text(encoding="utf-8") if script_p.is_file() else ""

    title = meta.get("title") or proj.get("title") or project_name
    keywords = proj.get("keywords") or []
    lic_mode = meta.get("license_mode", "commercial")
    lic_label = meta.get("license_label", "COMMERCIAL SAFE")

    copy = _try_ollama_copy(title, script, keywords) if use_llm else None
    if not copy:
        copy = _deterministic_copy(title, script, keywords, lic_mode, lic_label)

    # Ensure tags stay normalized
    tags = []
    for t in copy.get("hashtags", []):
        tt = str(t).strip().lower()
        if tt and not tt.startswith("#"):
            tt = "#" + re.sub(r"[^a-z0-9]", "", tt)
        if tt and tt not in tags:
            tags.append(tt)
    copy["hashtags"] = tags[:10]

    loop = verify_seamless_loop(mp4, script)
    hook_text = hook_override.strip() or (copy["cover_hooks"][0] if copy.get("cover_hooks") else title)

    cover_path = out_dir / "cover_hook.jpg"
    thumb = out_dir / "thumbnail.jpg"
    # Prefer a clean raw generated climax still (no burned-in subtitles or title_behind clash!)
    cover_src = thumb
    vis_dir = out_dir / "visuals"
    if vis_dir.is_dir():
        title_ids = {s.get("id") for s in proj.get("scenes", []) if s.get("title_behind")}
        raw_pngs = sorted(p for p in vis_dir.glob("*.png") if p.stem not in title_ids and not p.stem.startswith("tmp"))
        if raw_pngs:
            # Prefer a later climax shot (e.g. shot_05) over an establishing shot
            cover_src = raw_pngs[min(len(raw_pngs) - 1, max(0, len(raw_pngs) // 2))]
    if cover_src.is_file():
        render_cover_hook(cover_src, cover_path, hook_text)

    pack = {
        "project_name": project_name,
        "title": title,
        "license_mode": lic_mode,
        "license_label": lic_label,
        "active_cover_hook": hook_text,
        "cover_url": f"/videos/{project_name}/cover_hook.jpg" if cover_path.is_file() else "",
        **copy,
        "loop_check": loop,
    }
    (out_dir / "packaging.json").write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# Packaging — {title}",
        "",
        f"- **License:** {lic_label}",
        f"- **Loop Score:** **{loop['score']}/100 ({loop['verdict']})** · Audio gap `{loop['audio_gap_db']} dB` · Visual similarity `{loop['visual_similarity']}`",
        "",
        "## Title Options",
        *[f"- {t}" for t in pack["titles"]],
        "",
        "## Cover Hook Options",
        *[f"- `{h}`" for h in pack["cover_hooks"]],
        "",
        "## YouTube Shorts Description",
        pack["youtube_description"],
        "",
        "## Instagram Reels Caption",
        pack["reels_caption"],
        "",
        "## TikTok Caption",
        pack["tiktok_caption"],
        "",
        "## Hashtags",
        " ".join(pack["hashtags"]),
        "",
        "## Seamless Loop Tips",
        *[f"- {tip}" for tip in loop["tips"]],
        "",
    ]
    (out_dir / "packaging.md").write_text("\n".join(md), encoding="utf-8")
    return pack

"""Ash & Thunder (`ash-and-thunder-001`) — Original Shonen Action Anime Trailer + Google Flow Pack.

Builds TWO outputs from one clean set of 6 consistent Veer & Kaal keyframes (zero wasted compute!):
  1. `output/ash-and-thunder-flow/` — Ready-to-drag First/Last Frame PNGs + `GOOGLE_FLOW_PROMPTS.md`
     for Pushp to generate 3 x 10s frontier-quality clips in Google Flow (Veo).
  2. `output/ash-and-thunder-001/final.mp4` — Our own finished 30s local 1080x1920 30 FPS anime
     trailer (2.5D depth parallax, drifting sunset embers, tightened speed lines, 2-frame impact
     flashes, camera shake, epic taiko/brass/sword/thunder score, deep narrator VO, -14 LUFS, 11/11 QA).

Usage:
  .venv-core/bin/python -m creatoros.ash_and_thunder --stage images
  .venv-core/bin/python -m creatoros.ash_and_thunder --stage assemble
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from creatoros.anime_fx import _impact_flash, _make_speedlines_rgba
from creatoros.config import (
    AUDIO_SAMPLE_RATE,
    BT709_VIDEO_FILTER,
    OUTPUT_DIR,
    ROOT_DIR,
    VoiceProfile,
    resolve_ffmpeg,
    resolve_ffprobe,
)
from creatoros.mlx_image_gen import generate_still_mlx
from creatoros.qa import run_qa
from creatoros.renderer import probe_duration
from creatoros.resource_guard import (
    build_eco_env,
    ffmpeg_thread_args,
    get_eco_status_payload,
    load_active_eco_profile,
    wrap_command,
)
from creatoros.subtitles import align_segments_words, write_srt_and_ass
from creatoros.tts_client import synthesize_project_segments

PROJECT = "ash-and-thunder-001"
PROJ_DIR = OUTPUT_DIR / PROJECT
VIS_DIR = PROJ_DIR / "visuals"
AUDIO_DIR = PROJ_DIR / "audio"
CLIPS_DIR = PROJ_DIR / "clips"
FLOW_DIR = OUTPUT_DIR / "ash-and-thunder-flow"
MFLUX_PY = ROOT_DIR / ".venv-mflux" / "bin" / "python"
FONT_BOLD = ROOT_DIR / "research" / "witlap" / "src" / "fonts" / "700Bold.ttf"

WIDTH, HEIGHT, FPS = 1080, 1920, 30
GEN_W, GEN_H = 576, 1024

STYLE = (
    "High-budget Japanese shonen anime action film frame, ufotable meets Studio MAPPA cel-shaded 2D animation, "
    "razor-sharp black ink linework, dramatic sunset crimson-and-gold canyon backlighting, ruined sandstone temple "
    "pillars, glowing floating ash embers, dynamic cinematic camera angle, rich rim lighting, vertical 9:16 framing, "
    "no text, no letters, no watermark, no speech bubbles, no UI, no borders"
)

VEER = (
    "21-year-old Indian male anime warrior named Veer with spiky messy black hair, fierce golden-amber eyes, "
    "dark indigo sleeveless martial tunic, flowing deep crimson waist sash, glowing amber cloth wrist wraps, "
    "wielding a sleek dark obsidian blade veined with golden lightning"
)

KAAL = (
    "colossal horned obsidian shadow demon named Kaal with towering muscular silhouette, glowing molten orange cracks "
    "across dark armored chest, curved bronze horns, blazing amber eyes, and a long whip-like spiked tail"
)

KEYFRAMES: list[dict] = [
    {
        "id": "k1_standoff",
        "seed": 9101,
        "prompt": (
            f"{STYLE}. Epic full-body wide standoff shot looking past the back silhouette of {VEER} planted firmly in "
            f"the dusty sandstone canyon foreground, crimson sash whipping right in the wind, glowing golden blade resting "
            f"across his shoulder. Towering high ahead against the blazing golden-crimson sunset sun, {KAAL} hovers "
            "and prepares to drop down between colossal ruined temple pillars, dramatic scale, rising dust clouds."
        ),
    },
    {
        "id": "k2_veer_sprint",
        "seed": 9202,
        "ref_id": "k1_standoff",
        "prompt": (
            f"{STYLE}. Dynamic wide low-angle full-body action shot of the same warrior {VEER} from the reference image "
            "sprinting explosively left-to-right across the cracked sunlit canyon floor. BOTH arms clearly visible and "
            "proportionate: his right hand grips the dark obsidian golden-lightning blade trailing sharply behind him, "
            "his left hand reaches forward for balance with glowing amber wrist wrap, deep crimson waist sash whipping "
            "straight back, dust plume bursting off his back sandal, fierce focused expression looking forward."
        ),
    },
    {
        "id": "k3_kaal_slam",
        "seed": 9103,
        "ref_id": "k1_standoff",
        "prompt": (
            f"{STYLE}. Dramatic mid-air dynamic action frame inside the sunlit ruined sandstone temple canyon: "
            f"towering {KAAL} plunges downward from the sunset sky swinging a massive molten-cracked fist straight "
            f"at {VEER}, who leaps off a crumbling pillar raising his golden-lightning obsidian blade to parry. "
            "Sparks and golden shockwave rings explode at the edge of impact, fierce motion energy, billowing crimson sash."
        ),
    },
    {
        "id": "k4_air_clash",
        "seed": 9104,
        "ref_id": "k3_kaal_slam",
        "prompt": (
            f"{STYLE}. High-impact sakuga climax close-medium shot in mid-air: same warrior {VEER} clashing blades/guard "
            f"directly against the molten fist of {KAAL}, brilliant white-gold lightning arcs shattering outward across "
            "their faces, intense determined grit on Veer's golden eyes, glowing embers and fractured rock shards spinning "
            "all around them against blazing crimson-orange sunset clouds."
        ),
    },
    {
        "id": "k5_apex_slash",
        "seed": 9505,
        "ref_id": "k4_air_clash",
        "prompt": (
            f"{STYLE}. Dramatic high-angle aerial anime finisher frame high above the ruined sandstone temple pillars: "
            f"the same warrior {VEER} from the reference image dives diagonally downward through the glowing crimson-gold "
            "sunset sky in a full-body mid-air strike, BOTH hands gripping his obsidian blade overhead as he swings it "
            "down in a massive blazing white-gold lightning arc slashing across the sky behind him. Crimson sash fanning "
            "dramatically upward in the wind, completely different camera angle and full-body aerial pose, radiant dust "
            "and thunderbolts splitting the sunset clouds."
        ),
    },
    {
        "id": "k6_aftermath",
        "seed": 9106,
        "ref_id": "k1_standoff",
        "prompt": (
            f"{STYLE}. Quiet dramatic finale shot in the golden-crimson dusk canyon: same warrior {VEER} lands in a "
            "low crouched superhero stance in the foreground, sword angled down still trailing thin golden lightning wisps "
            "and dust plumes drifting around his feet. Behind him in the sunlit haze, the towering silhouette of "
            f"{KAAL} slowly cracks with bright golden light rays before fading into floating ash embers."
        ),
    },
]

TRAILER_SCENES: list[dict] = [
    {"id": "t1", "img": "k1_standoff", "motion": "zoom_in_fast", "dur": 5.0, "impact": [], "speed": [[3.6, 4.9]], "stamp": None,
     "narration": "When the sun bled gold over the canyon, the demon waited for fear."},
    {"id": "t2", "img": "k2_veer_sprint", "motion": "snap_zoom", "dur": 4.4, "impact": [0.35], "speed": [[0.2, 4.2]], "stamp": (0.38, 1.05, "DASH!"),
     "narration": "He never counted on a storm that runs barefoot."},
    {"id": "t3", "img": "k3_kaal_slam", "motion": "pan_down", "dur": 4.8, "impact": [2.95], "speed": [[1.4, 4.6]], "stamp": None,
     "narration": "One titan fell from the sky."},
    {"id": "t4", "img": "k4_air_clash", "motion": "snap_zoom", "dur": 5.0, "impact": [0.18, 2.30], "speed": [[0.0, 3.2]], "stamp": (0.18, 0.85, "CLASH!"),
     "narration": "And thunder answered steel."},
    {"id": "t5", "img": "k5_apex_slash", "motion": "zoom_out_slow", "dur": 5.2, "impact": [1.80], "speed": [[0.6, 4.9]], "stamp": (1.80, 2.55, "STRIKE!"),
     "narration": "Break the dusk. Cut the shadow in two."},
    {"id": "t6", "img": "k6_aftermath", "motion": "zoom_out_slow", "dur": 5.4, "impact": [], "speed": [], "stamp": None,
     "narration": "Ash and Thunder. Episode One."},
]

KEYWORDS = {"gold", "demon", "fear", "storm", "barefoot", "titan", "thunder", "steel", "dusk", "shadow", "ash", "thunder."}


def _cool_check(label: str, base_s: float = 14.0) -> None:
    gc.collect()
    st = get_eco_status_payload()
    therm = st.get("thermal_status", "cool")
    press = int(st.get("memory_pressure_level", 1) or 1)
    logger.info(f"[guard] {label} | thermal={therm} | mem_pressure={press}")
    sleep_s = 55.0 if (therm == "hot" or press >= 3) else (32.0 if (therm == "warm" or press == 2) else base_s)
    if sleep_s > 0:
        time.sleep(sleep_s)


def _font(size: int) -> ImageFont.FreeTypeFont:
    if FONT_BOLD.is_file():
        return ImageFont.truetype(str(FONT_BOLD), size=size)
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size=size)


def stage_images_and_flow_pack() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    (FLOW_DIR / "clips").mkdir(exist_ok=True)

    for idx, kf in enumerate(KEYFRAMES):
        out_p = VIS_DIR / f"{kf['id']}.png"
        if idx > 0 and not out_p.is_file():
            _cool_check(f"before {kf['id']}", base_s=14.0)
        refs = [str(VIS_DIR / f"{kf['ref_id']}.png")] if kf.get("ref_id") else None
        generate_still_mlx(
            kf["prompt"], out_p,
            seed=kf["seed"], width=GEN_W, height=GEN_H,
            steps=4, quantize=4, model="flux2-klein-4b", edit_refs=refs, vae_tile_size=256, timeout=900.0,
        )
        shutil.copy2(out_p, FLOW_DIR / out_p.name)
        logger.info(f"[images] {idx + 1}/{len(KEYFRAMES)} ready & copied to Flow pack: {out_p.name}")

    # 3x2 labeled contact sheet
    tw, th = 360, 640
    sheet = Image.new("RGB", (3 * tw, 2 * th), (14, 12, 16))
    d = ImageDraw.Draw(sheet)
    f = _font(26)
    for i, kf in enumerate(KEYFRAMES):
        im = Image.open(VIS_DIR / f"{kf['id']}.png").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, 3)
        sheet.paste(im, (c * tw, r * th))
        d.rectangle((c * tw, r * th, c * tw + tw, r * th + 38), fill=(14, 12, 16))
        d.text((c * tw + 12, r * th + 6), kf["id"], font=f, fill=(255, 198, 92))
    sheet.save(PROJ_DIR / "raw_6_sheet.jpg", quality=92)
    shutil.copy2(PROJ_DIR / "raw_6_sheet.jpg", FLOW_DIR / "raw_6_sheet.jpg")

    guide = f"""# ASH & THUNDER — Google Flow (Veo) 3×10s Anime Fight Pack

All 6 consistent keyframes live right here in `{FLOW_DIR}` (same Veer & Kaal design locked via `flux2-edit`).

## Exact Steps in Google Flow
1. Open **Google Flow** → **New Project** → set Aspect Ratio to **`9:16` Portrait** (matches Instagram Reels & YouTube Shorts; choose `16:9` only if making a wide YouTube trailer).
2. Choose **Frames to Video** mode (start frame + optional end frame).
3. Use **Veo 3 / Fast / Quality** (up to **10 seconds per clip**). Generate **3 clips** below, save them into:
   - `{FLOW_DIR}/clips/clip1.mp4`
   - `{FLOW_DIR}/clips/clip2.mp4`
   - `{FLOW_DIR}/clips/clip3.mp4`
4. Run one command back in CreatorOS to stitch them with our epic taiko/thunder score, VO, tightened speed lines, impact flashes, captions & `11/11 QA`:
   ```bash
   .venv-core/bin/python -m creatoros.stitch_flow_clips --project ash-and-thunder-flow
   ```

---

## Clip 1 (0–10s) — Standoff & Lightning Sprint
- **Start Frame:** `k1_standoff.png`
- **End Frame:** `k2_veer_sprint.png`
- **Copy-Paste Prompt:**
```
High-budget Japanese shonen 2D anime action animation, ufotable and Studio MAPPA cel-shaded style with razor-sharp black ink linework. Hold the tense sunset temple canyon standoff for two seconds as golden ash embers and the warrior's deep crimson waist sash whip hard in the wind. Suddenly the warrior Veer in the dark indigo tunic slams his sandal into the sandstone, bursting forward into a blistering low sprint across the canyon dust toward the towering horned obsidian demon Kaal. His obsidian blade ignites with bright golden lightning arcs, kicking up a dramatic swirling shockwave of dust and pebbles. Dynamic low-angle tracking camera rushing backward, fluid anime running physics, crisp cel-shaded lighting, no text, no watermark, no 3D CGI plastic.
```
- **Audio cue (if Flow audio is ON):** *Low desert wind, distant taiko drum heartbeat, sharp metallic blade unsheath, explosive dash whoosh and crackling lightning.*

---

## Clip 2 (10–20s) — Falling Titan & Mid-Air Parry Clash
- **Start Frame:** `k3_kaal_slam.png`
- **End Frame:** `k4_air_clash.png`
- **Copy-Paste Prompt:**
```
Explosive Japanese shonen 2D anime fight choreography, ufotable cel-shaded animation with razor-sharp black ink lines. The towering horned obsidian demon Kaal drops heavily from the crimson sunset sky swinging a massive molten-cracked fist downward. The agile warrior Veer leaps effortlessly off a crumbling sandstone pillar, twisting mid-air to intercept and parry the giant fist with his golden-lightning obsidian blade. At contact, a huge shockwave ring of white-gold lightning sparks, shattered rock shards, and billowing dust erupts outward around both fighters while camera pushes sharply into an intense mid-air close clash showing Veer's fierce golden eyes reflecting lightning. Snappy anime sakuga timing, crisp motion arcs, no text, no subtitles, no distortion.
```
- **Audio cue (if Flow audio is ON):** *Heavy roaring dive, rock pillar shattering, massive metallic clang + sub-bass shockwave boom, electric lightning crackle.*

---

## Clip 3 (20–30s) — Apex Lightning Finisher & Dusk Landing
- **Start Frame:** `k5_apex_slash.png`
- **End Frame:** `k6_aftermath.png`
- **Copy-Paste Prompt:**
```
Breathtaking Japanese shonen 2D anime climax finisher, crisp cel-shaded hand-drawn aesthetic. Brief slow-motion hang at the apex of Veer's spinning aerial flip right in front of the blazing golden sunset sun, deep crimson sash flaring wide like a banner. He whips his obsidian blade downward in a blazing sweeping crescent slash of white-gold lightning that slices through the crimson ash clouds and splits the air. Fast whip-pan follows him dropping cleanly to the canyon floor into a low crouched superhero landing spraying golden dust plumes, sword angled down still trailing wisps of golden sparks while behind him in the sunlit haze the towering horned demon slowly fractures with golden light rays into floating embers. Cinematic settle, sharp anime linework, no text, no watermark.
```
- **Audio cue (if Flow audio is ON):** *Dramatic silence before slash, piercing thunderblade swoosh, booming impact drop, wind settling into glowing ember crackle.*

---

## Pro Tips for Zero-Warping Results
- **Always use Start + End Frames** (keeps Veer's hair, indigo tunic, crimson sash, and Kaal's horns rock-solid!).
- If a clip warps limbs mid-second, regenerate **just that 1 clip** — keep the best 2!
- Turn **ON** native audio if you want Veo's built-in fight Foley, OR turn it off and let `stitch_flow_clips.py` layer our synced custom taiko + blade + lightning score!
"""
    (FLOW_DIR / "GOOGLE_FLOW_PROMPTS.md").write_text(guide, encoding="utf-8")
    logger.success(f"[flow] Ready! Guide written to {FLOW_DIR / 'GOOGLE_FLOW_PROMPTS.md'}")


def _synth_trailer_score(out_wav: Path, timeline: list[dict], total_s: float, sr: int = AUDIO_SAMPLE_RATE) -> Path:
    """Epic shonen anime trailer score: canyon wind, taiko war drums, brass swell, blade ring, lightning booms."""
    n = int(round((total_s + 0.4) * sr))
    rng = np.random.default_rng(108)
    t = np.arange(n, dtype=np.float32) / sr
    # Warm crimson dusk canyon wind
    wn = rng.standard_normal(n).astype(np.float32)
    wind = np.convolve(wn, np.ones(14, dtype=np.float32) / 14.0, mode="same") * 0.08
    stereo = np.stack([wind, np.roll(wind, 220) * 0.92], axis=1)

    # Heroic dark brass/cello power drone (D - A - F - E - D!)
    notes = [73.42, 73.42, 87.31, 65.41, 73.42, 55.00]
    for sc, hz in zip(timeline, notes):
        i0 = int(sc["start"] * sr)
        i1 = min(n, int((sc["end"] + 0.4) * sr))
        blen = i1 - i0
        if blen <= 0:
            continue
        bt = np.arange(blen, dtype=np.float32) / sr
        env = np.minimum(1.0, bt / 0.35) * np.minimum(1.0, (blen / sr - bt) / 0.45 + 0.15)
        brass = (0.28 * np.sin(2 * np.pi * hz * bt) + 0.18 * np.sin(2 * np.pi * hz * 1.5 * bt) + 0.12 * np.sin(2 * np.pi * hz * 2.0 * bt))
        brass = np.tanh(brass * 1.4) * env * 0.18
        stereo[i0:i1, 0] += brass
        stereo[i0:i1, 1] += brass * 0.96

    # Taiko war drums (accelerates across t1 -> t5!)
    def add_taiko(at_s: float, gain: float = 0.65, pitch: float = 95.0) -> None:
        i0 = int(at_s * sr)
        blen = min(n - i0, int(0.65 * sr))
        if i0 < 0 or blen <= 16:
            return
        bt = np.arange(blen, dtype=np.float32) / sr
        f_sw = pitch * np.exp(-bt * 8.0) + 42.0
        ph = 2.0 * np.pi * np.cumsum(f_sw) / sr
        hit = (np.sin(ph) * np.exp(-bt * 6.0) + 0.32 * rng.standard_normal(blen).astype(np.float32) * np.exp(-bt * 35.0)) * gain
        stereo[i0 : i0 + blen] += np.tanh(hit * 1.3)[:, None]

    # Sharp metallic blade ring & lightning crackle on impacts!
    def add_clash(at_s: float, gain: float = 0.72) -> None:
        i0 = int(at_s * sr)
        blen = min(n - i0, int(0.95 * sr))
        if i0 < 0 or blen <= 16:
            return
        bt = np.arange(blen, dtype=np.float32) / sr
        ring = sum(np.sin(2 * np.pi * f * bt) for f in (1180.0, 1790.0, 2640.0, 3920.0)) * 0.08 * np.exp(-bt * 4.5)
        crack = rng.standard_normal(blen).astype(np.float32) * 0.45 * np.exp(-bt * 28.0)
        boom = np.sin(2 * np.pi * np.cumsum(150.0 * np.exp(-bt * 7.5) + 34.0) / sr) * 0.65 * np.exp(-bt * 4.5)
        mix = np.tanh((ring + crack + boom) * 1.4) * gain
        stereo[i0 : i0 + blen, 0] += mix
        stereo[i0 : i0 + blen, 1] += mix * 0.94

    for sc in timeline:
        dt = 0.95 if sc["id"] == "t1" else (0.50 if sc["id"] in ("t2", "t3", "t4", "t5") else 1.40)
        tk = sc["start"] + 0.15
        while tk < sc["end"] - 0.1:
            add_taiko(tk, gain=0.44 if sc["id"] != "t6" else 0.52, pitch=108.0 if sc["id"] in ("t2", "t4", "t5") else 88.0)
            tk += dt
        for hit_rel in sc.get("impact", []):
            add_clash(sc["start"] + hit_rel, gain=0.78)

    # Metallic opening blade unsheath at 0.25s
    i0 = int(0.25 * sr)
    blen = min(n - i0, int(0.75 * sr))
    bt = np.arange(blen, dtype=np.float32) / sr
    shing = np.sin(2 * np.pi * np.cumsum(np.linspace(1400.0, 4200.0, blen)) / sr) * np.exp(-bt * 4.8) * 0.14
    stereo[i0 : i0 + blen] += shing[:, None]

    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = stereo / peak * 0.80
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo.astype(np.float32), sr, subtype="PCM_16")
    return out_wav


def _finish_trailer_scene(para_mp4: Path, out_mp4: Path, sc: dict, dur_s: float, eco) -> Path:
    """Layer drifting golden embers, sparse sharp speed lines, 2-frame impact flashes, shake & letterbox."""
    ffmpeg = resolve_ffmpeg()
    n_frames = max(1, int(round(dur_s * FPS)))
    vf = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},format=rgb24"
    dec = subprocess.run(
        wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(para_mp4), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], eco),
        env=build_eco_env(eco), capture_output=True, check=False, timeout=180,
    )
    stride = WIDTH * HEIGHT * 3
    avail = len(dec.stdout) // stride
    frames = np.frombuffer(dec.stdout[: avail * stride], dtype=np.uint8).reshape(avail, HEIGHT, WIDTH, 3)

    speed_bank = [_make_speedlines_rgba(WIDTH, HEIGHT, seed=500 + i * 29, count=52) for i in range(4)]
    rng = np.random.default_rng(abs(hash(sc["id"])) % 9999)
    n_emb = 42
    ex = rng.uniform(0, WIDTH, n_emb)
    ey = rng.uniform(0, HEIGHT, n_emb)
    espd = rng.uniform(90, 220, n_emb)
    erad = rng.uniform(2, 6, n_emb)
    ealpha = rng.uniform(110, 235, n_emb)

    enc_cmd = wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-vf", f"{BT709_VIDEO_FILTER},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ], eco)
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=build_eco_env(eco))
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t = i / FPS
            # Animate-on-twos (12 FPS snapped cadence on action beats t2..t5!)
            src_i = int(int(t * 12) * (FPS / 12)) if sc["id"] in ("t2", "t3", "t4", "t5") else i
            rgb = frames[min(src_i, avail - 1)].copy()

            # Subtle sunset amber halation bloom
            small = Image.fromarray(rgb).resize((WIDTH // 4, HEIGHT // 4), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.float32)
            lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            mask = np.clip((lum - 165.0) / 90.0, 0.0, 1.0)[..., None]
            glow = np.asarray(Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)
            rgb = np.clip(rgb.astype(np.float32) + glow * 0.22, 0, 255).astype(np.uint8)

            # Sparse tapered radial speed lines during dash/clash windows
            sl_env = 0.0
            for a, b in sc.get("speed", []):
                if a <= t <= b:
                    edge = min(0.18, (b - a) * 0.25)
                    sl_env = min(1.0, (t - a) / edge, (b - t) / edge)
            if sl_env > 0.04:
                sl = speed_bank[(i // 3) % len(speed_bank)]
                al = (sl[..., 3:4].astype(np.float32) / 255.0) * (0.62 * sl_env)
                rgb = np.clip(rgb.astype(np.float32) * (1.0 - al) + sl[..., :3].astype(np.float32) * al, 0, 255).astype(np.uint8)

            # Drifting glowing orange-gold embers
            canvas = Image.fromarray(rgb, mode="RGB").convert("RGBA")
            ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            for k in range(n_emb):
                px = (ex[k] + t * 85.0 + math.sin(t * 2.1 + k) * 28.0) % WIDTH
                py = (ey[k] - t * espd[k]) % HEIGHT
                r = erad[k]
                a = int(ealpha[k] * (0.6 + 0.4 * math.sin(t * 5.0 + k)))
                od.ellipse((px - r, py - r, px + r, py + r), fill=(255, 198, 86, a))

            # Optional crisp anime SFX stamp
            stamp = sc.get("stamp")
            if stamp and stamp[0] <= t <= stamp[1]:
                txt = stamp[2]
                st_im = Image.new("RGBA", (540, 190), (0, 0, 0, 0))
                sd = ImageDraw.Draw(st_im)
                f = _font(112)
                sd.text((28, 28), txt, font=f, fill=(14, 10, 16, 235))
                sd.text((20, 20), txt, font=f, fill=(255, 224, 110, 255), stroke_width=6, stroke_fill=(14, 10, 16, 255))
                st_im = st_im.rotate(-9, resample=Image.Resampling.BICUBIC, expand=True)
                ov.alpha_composite(st_im, dest=(WIDTH // 2 - st_im.width // 2, int(HEIGHT * 0.66) - st_im.height // 2))

            canvas.alpha_composite(ov)
            out_rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8).copy()

            # 2-frame high-contrast anime impact flash + shake
            sx = sy = 0
            for hit_t in sc.get("impact", []):
                dt = t - hit_t
                if 0.0 <= dt < (2.0 / FPS):
                    out_rgb = _impact_flash(out_rgb, invert=(dt < (1.0 / FPS))).copy()
                if -0.02 <= dt < 0.28:
                    amp = int(32 * math.exp(-max(0.0, dt) * 11.5))
                    sx += int(math.sin(i * 3.1) * amp)
                    sy += int(math.cos(i * 4.3) * amp)
            if sx or sy:
                out_rgb = np.roll(np.roll(out_rgb, sy, axis=0), sx, axis=1)

            # Cinematic letterbox bars
            bar_h = 92
            out_rgb[:bar_h, :, :] = 8
            out_rgb[-bar_h:, :, :] = 8
            if sc["id"] == "t6" and t > dur_s - 0.65:
                f_out = max(0.0, (dur_s - t) / 0.65)
                out_rgb = (out_rgb.astype(np.float32) * f_out).astype(np.uint8)
            proc.stdin.write(out_rgb.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"Finish failed for {sc['id']}: {err[-600:]}")
    return out_mp4


def stage_assemble() -> dict:
    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    ffprobe = resolve_ffprobe()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    prof = VoiceProfile(name="ash_george", provider="kokoro", voice_id="bm_george", speed=0.96, lang_code="b")
    segs = [{"id": s["id"], "narration": s["narration"], "speed": 0.96, "pause_after": 0.35} for s in TRAILER_SCENES]
    synthesize_project_segments(segs, prof, AUDIO_DIR, device="mps")

    cursor = 0.0
    timeline: list[dict] = []
    padded_wavs: list[Path] = []
    for sc in TRAILER_SCENES:
        sid = sc["id"]
        wav_in = AUDIO_DIR / f"{sid}.wav"
        raw_d = probe_duration(wav_in, ffprobe)
        target_d = max(float(sc["dur"]), raw_d + 0.35)
        frames = max(1, math.ceil(target_d * FPS))
        exact_d = frames / FPS
        wav_48 = AUDIO_DIR / f"{sid}_48.wav"
        subprocess.run(wrap_command([
            ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", str(wav_in), "-af", "apad", "-t", f"{exact_d:.6f}",
            "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_48),
        ], eco), env=build_eco_env(eco), check=True, timeout=60)
        padded_wavs.append(wav_48)
        timeline.append({**sc, "start": cursor, "duration": exact_d, "end": cursor + exact_d})
        cursor += exact_d
    total_dur = cursor

    a_list = AUDIO_DIR / "a.txt"
    a_list.write_text("".join(f"file '{p.resolve()}'\n" for p in padded_wavs), encoding="utf-8")
    voice_full = AUDIO_DIR / "voice_full.wav"
    subprocess.run(wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(voice_full)], eco), env=build_eco_env(eco), check=True, timeout=60)

    score_wav = _synth_trailer_score(AUDIO_DIR / "score_full.wav", timeline, total_dur)

    aligned = [{"id": s["id"], "wav_path": str(AUDIO_DIR / f"{s['id']}_48.wav"), "start": s["start"], "duration": s["duration"]} for s in timeline]
    words = align_segments_words(aligned, model_size="tiny.en", device="cpu", compute_type="int8")
    srt_p = PROJ_DIR / "subtitles.srt"
    ass_p = PROJ_DIR / "subtitles.ass"
    write_srt_and_ass(words, srt_p, ass_p, PROJ_DIR / "alignment.json", width=WIDTH, height=HEIGHT, font_name="DM Sans", font_size=52, keywords=KEYWORDS, style="pill")
    ass_txt = (
        ass_p.read_text(encoding="utf-8")
        .replace(",360,1", ",235,1")
        .replace("&H0064D5FF", "&H005AC6FF")
        .replace("&H50080E14,&H50080E14,1,0,0,0,100,100,0.5,0,3,18,0", "&H00121016,&H00121016,1,0,0,0,100,100,0.4,0,3,14,0")
    )
    ass_p.write_text(ass_txt, encoding="utf-8")

    fin_clips: list[Path] = []
    for idx, sc in enumerate(timeline):
        sid = sc["id"]
        para_mp4 = CLIPS_DIR / f"{sid}_para.mp4"
        fin_mp4 = CLIPS_DIR / f"{sid}_fx.mp4"
        if not para_mp4.is_file():
            if idx > 0:
                _cool_check(f"before parallax {sid}", base_s=5.0)
            p_cmd = wrap_command([
                str(MFLUX_PY), "-m", "creatoros.depth_parallax",
                "--image", str(VIS_DIR / f"{sc['img']}.png"),
                "--out", str(para_mp4),
                "--mode", "clip",
                "--duration", f"{sc['duration']:.4f}",
                "--width", str(WIDTH), "--height", str(HEIGHT), "--fps", str(FPS),
                "--motion", sc["motion"],
            ], eco)
            res = subprocess.run(p_cmd, env=build_eco_env(eco), cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=300, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Parallax failed {sid}: {res.stderr[-600:]}")
        _finish_trailer_scene(para_mp4, fin_mp4, sc, sc["duration"], eco)
        fin_clips.append(fin_mp4)

    v_list = CLIPS_DIR / "v.txt"
    v_list.write_text("".join(f"file '{p.resolve()}'\n" for p in fin_clips), encoding="utf-8")
    raw_concat = PROJ_DIR / "video_concat.mp4"
    subprocess.run(wrap_command([ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(raw_concat)], eco), env=build_eco_env(eco), check=True, timeout=120)

    final_mp4 = PROJ_DIR / "final.mp4"
    tmp_mp4 = PROJ_DIR / "final.tmp.mp4"
    ass_esc = str(ass_p.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fdir_esc = str((ROOT_DIR / "research" / "witlap" / "src" / "fonts").resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    fc = (
        f"[1:a]volume=0.68,aresample={AUDIO_SAMPLE_RATE}[bgm];"
        f"[0:a]asplit=2[vox_sc][vox_mix];"
        f"[bgm][vox_sc]sidechaincompress=threshold=0.025:ratio=2.8:attack=35:release=320:makeup=1.0[bgm_d];"
        f"[vox_mix][bgm_d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout];"
        f"[2:v]ass='{ass_esc}':fontsdir='{fdir_esc}',{BT709_VIDEO_FILTER},format=yuv420p[vout]"
    )
    subprocess.run(wrap_command([
        ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(voice_full), "-i", str(score_wav), "-i", str(raw_concat),
        "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
        "-shortest", "-movflags", "+faststart", str(tmp_mp4),
    ], eco), env=build_eco_env(eco), check=True, timeout=240)
    os.replace(tmp_mp4, final_mp4)
    raw_concat.unlink(missing_ok=True)

    qa = run_qa(final_mp4, expected_width=WIDTH, expected_height=HEIGHT, expected_fps=FPS, min_duration=24.0, max_duration=45.0)
    # Visual QA contact sheet
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(final_mp4), "-vf", f"fps={6.0/max(1.0,qa['format_duration_s']):.4f},scale=360:-1,tile=3x2", "-frames:v", "1", str(PROJ_DIR / "final_sheet.jpg")], check=False, timeout=60)
    # Cover image
    im = Image.open(VIS_DIR / "k5_apex_slash.png").convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(420):
        od.line([(0, y), (WIDTH, y)], fill=(14, 10, 16, int(175 * (1 - y / 420.0) ** 1.3)))
    f_big = _font(96)
    for txt, y, col in (("ASH &", 130, (255, 246, 232, 255)), ("THUNDER", 232, (255, 198, 86, 255))):
        bb = od.textbbox((0, 0), txt, font=f_big)
        od.text(((WIDTH - (bb[2] - bb[0])) // 2, y), txt, font=f_big, fill=col, stroke_width=5, stroke_fill=(14, 10, 16, 235))
    base = im.convert("RGBA")
    base.alpha_composite(ov)
    base.convert("RGB").save(PROJ_DIR / "cover_hook.jpg", quality=94)

    summary = {"project": PROJECT, "final_mp4": str(final_mp4), "flow_pack": str(FLOW_DIR), "qa": qa}
    (PROJ_DIR / "render_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.success(f"[ash_and_thunder] FINAL READY: {final_mp4} ({qa['format_duration_s']}s, {qa['file_size_mb']} MB, LUFS={qa['integrated_lufs']}, QA={qa['passed']})")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["images", "assemble", "all"], required=True)
    args = p.parse_args()
    if args.stage in ("images", "all"):
        stage_images_and_flow_pack()
    if args.stage in ("assemble", "all"):
        res = stage_assemble()
        print(json.dumps(res["qa"], indent=2))


if __name__ == "__main__":
    main()

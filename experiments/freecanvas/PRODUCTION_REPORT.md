# Project FreeCanvas — Production Report

**Title:** *THE LAST BELL (Aakhiri Ghanti)* — Episode 01  
**Branch:** `exp/freecanvas` (branched from `exp/sceneforge`)  
**Format:** Vertical 9:16 animated short film (`1080×1920`, `30 FPS`, `72.00s`, H.264/AAC, `yuv420p`, BT.709)  
**Budget:** ₹0 · **Hardware:** Apple M4 MacBook Air (16 GB unified memory) · **Profile:** `eco_4gb` (`taskpolicy -b nice -n 20`)

---

## 1. Creative Vision & Story Architecture

To create a genuinely compelling original animated short rather than a slideshow or tech demo, Project FreeCanvas designed **Luminous Ukiyo-Noir** — a stylized geometric cel-shaded graphic-anime aesthetic built around high-contrast silhouettes, jade/amber/crimson rim lighting, atmospheric mist, radial speed lines, and bold ink outlines.

- **Setting:** An abandoned Himalayan clocktower courtyard at **03:03 AM**.
- **Hook (0–4.5s):** A bronze spirit bell rings by itself after 20 years of silence (`1.85s` 2-frame impact flash) and freezes the pouring rain mid-air.
- **Original Cast (100% original IP; excluded from WitLap/Pip & Ash & Thunder):**
  - **Rhea:** Flared indigo haori, flowing 10-node crimson scarf, glowing jade-cyan spirit lantern (`#47F5D4`). Chasing her missing brother's voice.
  - **Dev:** Obsidian trench cloak, sculpted porcelain kintsugi fox/oni half-mask with crimson inner ears and gold crack, ribbed tactical wagasa umbrella-blade with amber energy rim.
  - **Bell Echo:** Supernatural shadow-ink tendrils with crimson eye slits and rotating astral sigils speaking in Rhea's brother's voice.
- **10-Shot Structure:**
  1. `0.00–4.50s` — Hook: swinging bronze bell at `03:03 AM`, sonic ring & rain freeze.
  2. `4.50–10.20s` — Tracking courtyard pan: Rhea sprints in with scarf & lantern.
  3. `10.20–16.80s` — Rhea close-up portrait speaking Hinglish (`d1`).
  4. `16.80–21.30s` — Dev parabolic gravity leap & amber landing shockwave (`dev_land_s = 17.80s`).
  5. `21.30–29.50s` — Two-shot face-off (`d2`).
  6. `29.50–37.80s` — Action clash: ink tendrils erupt, Dev slashes mid-air with crescent smear & 2-frame B&W manga impact frame (`d3`, `slash_s = 31.96s`).
  7. `37.80–46.20s` — Bell Echo twist: crimson eyes, astral sigil & ghostly echo pulse (`d4`).
  8. `46.20–56.29s` — Diagonal manga split-screen confrontation (`d5`, `d6`).
  9. `56.29–59.60s` — The Surge: clocktower shatters, frozen raindrops blast sideways as jade/crimson arrows (`surge_s = 56.29s`).
  10. `59.60–68.29s` — Cliffhanger silence, heartbeat, rising shadow with slitting crimson eyes & grin (`d7`, `d8`), smash-cutting into `68.29–72.00s` centered `AAKHIRI GHANTI / THE LAST BELL` title card.

---

## 2. Animation Engine (`anime_art.py`, `render_film.py`)

Pure Python/NumPy/OpenCV/Pillow procedural rendering piped straight to Apple `h264_videotoolbox` (`-allow_sw 0`, `6500 kbps` film / `4200 kbps` EDU):

- **Analytical 2-bone IK solver** for articulated legs/arms on walking, running, crouching, guarding, raising, and mid-air slashing poses.
- **Secondary physics:** 10-node sinusoidal wave scarf, swinging lantern, parabolic gravity leap + ground shockwave ring, decaying bell pendulum physics.
- **Environmental states:** 460-drop pooled rain switching seamlessly between `pour` → `freeze` (suspended glowing droplets) → `arrows` (high-speed horizontal crimson/jade darts).
- **Manga/anime grammar:** 2-frame white & B&W impact flashes, diagonal split-screen masking, radial speed lines, rotating geometric sigils, camera shake decay, cold breath puffs when speaking, blinking, and audio-envelope-synced talking mouths.
- **Iteration polish (v1 → v2):** Visual inspection of v1 revealed blocky silhouettes, stiff close-ups, a `BrokenPipeError` at frame 2,160 (`73.29s` timeline vs `72.00s` audio), and a shard overlapping the thumbnail title. All were resolved before final v2 export: tailored flared haori, curved ribbed wagasa umbrella-blade, 11-point smooth jawline with cel cheek shading & twin specular iris glints, sculpted kintsugi fox-mask with crimson inner ears, `ffprobe`-matched exact `72.00s` duration, centered `anchor="mm"` title card, and clean dark top gradient on `thumbnail.jpg`.

---

## 3. Voices, Sound Design & Mastering (`build_audio.py`, `sound_design.py`)

- **3 Distinct Local Open-Weight Voices (Apache-2.0, zero cloud APIs):**
  - **Rhea** (`hexgrad/Kokoro-82M`, `af_heart`, 3 lines, `22.69s` synth, `683.09 MB` peak RSS)
  - **Bell Echo** (`hexgrad/Kokoro-82M`, `bm_george` + FFT multi-tap bell/cave reverb + dark ghost double, 1 line, `19.31s` synth, `1247.42 MB` peak RSS)
  - **Dev** (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `ryan`, 4 lines with per-line dramatic `instruct` in one warm MPS load, `69.21s` synth, `845.06 MB` peak RSS)
- **Original 48 kHz Stereo Score & SFX (100% NumPy DSP):**
  - Inharmonic FM bronze bell gong (`1 : 2.0 : 2.76 : 4.07 : 5.4`), sub-bass drops, double heartbeat, slash whoosh + metallic ring, shatter chimes, D-minor pentatonic koto motif, 136 BPM taiko pulse, and rain bed hard-cut precisely at the time-stop bell.
- **Mastering:** VoiceForge `sidechaincompress` ducking + `alimiter=0.76` achieving **`-14.6 LUFS`**, **`-2.3 dBTP`** (film) and **`-14.6 LUFS`**, **`-2.4 dBTP`** (EDU).

---

## 4. Separate Educational Breakdown (`FreeCanvas_EDU.mp4`)

Narrated independently by **Kavi** (`Kokoro-82M`, `am_puck`, `1.14×` pace) with VoiceForge Misaki IPA overrides, `faster-whisper tiny.en` + DP script-forced pill captions (`131` words), warm `BGRA2RGBA` Kavi talking head badge with viseme display, and live playback of *The Last Bell* inside the viewport (`59.667s`, `30.87 MiB`, `114.72s` render).

---

## 5. Honest Limitations & What Comes Next

- **Subjective visual style:** Luminous Ukiyo-Noir is a deliberate *stylized geometric cel-shaded procedural* aesthetic — not traditional frame-by-frame hand-drawn sakuga anime.
- **Hinglish TTS limitation:** Local open-weight models cached offline (`Kokoro-82M` and `Qwen3-TTS-0.6B-CustomVoice`) do not ship native Hindi weights. Hinglish phrases were rendered via English phonetic approximations with clear English subtitles. Adding a dedicated local Hindi/Indic open-weight TTS model is the highest-impact audio upgrade for Episode 02.
- **Human QA status:** Automated technical QA (`11/11`) and contact-sheet/thumbnail visual inspection passed for both videos; **subjective human full-motion playback and listening QA remain PENDING founder review**.
- **Future upgrades:** Multi-angle head turnarounds, hand-painted matte background layers, spring-damped hair strands, and native Hindi voice synthesis.

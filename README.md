# CreatorOS Local Studio

<p align="center">
  <strong>₹0 / $0, local-first AI Shorts &amp; Reels production studio built for Apple Silicon (M1–M4).</strong><br/>
  Turn a single prompt into a finished, QA-passed vertical Short (<code>1080×1920</code>, <code>30 FPS</code>, <code>-14 LUFS</code>, word-synced captions, SFX) — <strong>zero subscriptions, zero paid APIs, zero cloud lock-in.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Apple%20Silicon-M1%20|%20M2%20|%20M3%20|%20M4-black?logo=apple" alt="Apple Silicon M1-M4" />
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&amp;logoColor=white" alt="Python 3.11" />
  <a href="https://github.com/pushp314/CreatorOS/stargazers"><img src="https://img.shields.io/github/stars/pushp314/CreatorOS?style=social" alt="GitHub Stars" /></a>
  <a href="https://github.com/pushp314/CreatorOS/actions/workflows/ci.yml"><img src="https://github.com/pushp314/CreatorOS/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

Copyright © 2026 **Pushp** · Released under the [MIT License](LICENSE)

---

## Demo & Showcase

> **Media tip (before sharing publicly):** Drag-and-drop a 15–20s highlight MP4 (e.g., from `The_Last_Human_Online.mp4`, `Max_ATM_Sync.mp4`, or `Someone_Is_Typing_Ep02.mp4`) and 2–3 screenshots of `http://127.0.0.1:7860` directly into GitHub's README editor so they render inline without bloating the Git repo.

| Local Studio UI (`127.0.0.1:7860`) | Rendered Output (`1080×1920`, `30 FPS`) |
|---|---|
| *Add Studio dashboard / storyboard screenshot here* | *Add short demo GIF or GitHub-hosted MP4 here* |

---

## Why CreatorOS?

Most AI video tools either lock you into monthly subscriptions, send every asset to the cloud, or expect a 24 GB+ desktop GPU. **CreatorOS** is engineered from the ground up to run comfortably on a **16 GB fanless MacBook Air (M1–M4)**:

- **Strict single-heavy-job orchestration** with Ollama auto-unload and thermal/RAM cooldown guards.
- **Commercial-safe by default** — every project and render is tagged **`COMMERCIAL SAFE`** (Apache 2.0 / MIT) or **`NON-COMMERCIAL ONLY`**.
- **Isolated venvs per engine** so `mlx`, `torch`, `transformers`, and TTS dependencies never clash.
- **Built-in 11-point QA** checking resolution, frame rate, duration, audio loudness (`-14 LUFS`), and captions before you post.

---

## Features

- **Standalone Local Web Studio (`http://127.0.0.1:7860`)** — prompt box, editable storyboard cards, one-click shot re-roll, `9:16` video gallery, reference image upload (`img2img`), safe open-license (`CC0`/`CC-BY`) image search, asset library, and safe leftover cleanup.
- **Multiple Production Levels (all preserved):**
  - **Level 0 — Classic Atmospheric Stills** (`creatoros/pipeline.py` + `visuals.py`)
  - **Level 1 — 2D Audio-Driven Talking Character** (`creatoros/character_anim.py`)
  - **Level 2 — Optional Cloud Kaggle Lip-Sync** (`creatoros/kaggle_runner.py`, `notebooks/kaggle_level2_portrait_musetalk.ipynb`)
  - **Level 3 — Story-Cut Engine** (`creatoros/story_cut.py`): rapid 2–4s cuts mixing local MLX anime art + 30 FPS vector smartphone UI (`ui_scenes.py`) + rain/shake/flicker FX + synthesized SFX
  - **Level 4 — Cartoon-Fable Engine** (`creatoros/cartoon_engine.py`): 30 FPS expressive vector stick-figure (`Mina`) + neon vending kiosk (`kiosk_hud.py`) + falling cash + shadow eyes over photorealistic MLX night backgrounds
  - **Bonus — 2.5D Depth Parallax** (`creatoros/depth_parallax.py`): `Depth-Anything-V2-Small` (`~1.0s` on M4 MPS) for smooth 3D camera shift and depth-split rain
- **Dual License Protection:** Automatically tags projects and rendered videos **`COMMERCIAL SAFE`** (Apache 2.0 / MIT) or **`NON-COMMERCIAL ONLY`** (CircleStone NC) so you never accidentally monetize a non-commercial clip.
- **Built for 16 GB Fanless Macs:** Strict single-heavy-job queue, Ollama auto-unload (`keep_alive: 0`), 3-stage chunked MLX batching (pre-encodes prompts → evicts T5/CLIP → `256px` tiled VAE decode), and live macOS thermal/RAM/swap cooldown guard (`pmset -g therm`, `vm_stat`, `sysctl`).
- **Safe CC-Licensed Reference Fetching:** Uses official **Openverse** and **Wikimedia Commons** APIs (no API keys, no copyrighted scraping, saves `.meta.json` attribution sidecars).

---

## Verified M4 Benchmarks (`576×1024`, `q4`, Apple Silicon MacBook Air M4 16 GB)

| Model | Wall Time | Peak MLX RAM | Download Size | License | Monetizable? |
|---|---|---|---|---|---|
| **`FLUX.2 [klein] 4B q4`** *(default)* | **`41s`** (4 steps) | **`3.18 GB`** | `4.62 GB` | Apache 2.0 | **Yes — Commercial Safe** |
| **`Anima-Turbo q4`** *(anime lab)* | **`40s`** (8 steps) | **`3.90 GB`** | `3.11 GB` | CircleStone NC + NVIDIA Open | **No — Non-Commercial only** |
| **`FLUX.1 Schnell q4`** *(legacy)* | `170s` (4 steps) | `8.22 GB` | `8.9 GB` | Apache 2.0 | **Yes — Commercial Safe** |
| **`Kokoro-82M`** *(voice TTS)* | `8–11s` for ~30s audio | `< 1 GB` | ~`330 MB` | Apache 2.0 | **Yes — Commercial Safe** |
| **`Faster-Whisper tiny.en`** *(captions)* | `2–3s` per Short | `< 0.5 GB` | `74 MB` | MIT | **Yes — Commercial Safe** |
| **`Depth-Anything-V2-Small`** *(2.5D)* | `1.03s` warm MPS | `< 1 GB` | `99 MB` | Apache 2.0 | **Yes — Commercial Safe** |

---

## Hardware Requirements

- **Recommended:** MacBook Air/Pro with Apple Silicon (**M1, M2, M3, or M4**), **16 GB unified memory**, **~25 GB free SSD** (for venvs + default models).
- **OS:** macOS 14+ (Linux/Intel can run Studio + CPU Kokoro/Whisper, though MLX image generation requires Apple Silicon).

---

## Quick Start — One-Command Interactive Setup

Clone the repository and run **`./setup.sh`**. It asks **explicit `[y/N]` permission** before installing system tools, creating virtual environments, or downloading each AI model:

```bash
git clone https://github.com/pushp314/CreatorOS.git
cd CreatorOS
chmod +x setup.sh "Start CreatorOS.command"
./setup.sh
```

After setup finishes, launch **CreatorOS Local Studio** (double-click in Finder or run in Terminal):

```bash
./Start CreatorOS.command
```

Or run the server directly:

```bash
.venv-core/bin/python -m creatoros.studio_app
```

Then open **`http://127.0.0.1:7860`**.

---

## Manual Setup From Scratch (Exact Commands)

### 1. Install system tools (Homebrew on macOS)
```bash
brew install ffmpeg-full espeak-ng sox uv
```

### 2. Create isolated Python 3.11 virtual environments
Each engine runs in its own venv to prevent dependency conflicts (`transformers` / `torch` / `mlx` pins differ across models):

```bash
# Core Studio, FastAPI, Whisper, Orchestrator
uv venv .venv-core --python 3.11
uv pip install --python .venv-core/bin/python -r requirements-core.lock

# Kokoro-82M voice synthesis (Apache 2.0)
uv venv .venv-kokoro --python 3.11
uv pip install --python .venv-kokoro/bin/python -r requirements-kokoro.lock

# MLX image generation + 2.5D depth parallax (Apple Silicon)
uv venv .venv-mflux --python 3.11
uv pip install --python .venv-mflux/bin/python -r requirements-mflux.lock

# Optional: Qwen3-TTS 0.6B alternative voice
uv venv .venv-qwen-tts --python 3.11
uv pip install --python .venv-qwen-tts/bin/python -r requirements-qwen-tts.lock
```

### 3. Download AI models (pick what you need)
Set `HF_HUB_DISABLE_XET=1` to avoid stalled Hugging Face `xet` downloads:

```bash
# Recommended commercial-safe default (4.62 GB, Apache 2.0)
HF_HUB_DISABLE_XET=1 .venv-mflux/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/flux2-klein-4b-mflux-q4', max_workers=4)"

# Optional non-commercial anime specialist (3.11 GB, CircleStone NC)
HF_HUB_DISABLE_XET=1 .venv-mflux/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/anima-turbo-mflux-q4', max_workers=4)"

# Optional legacy backup (8.9 GB, Apache 2.0)
HF_HUB_DISABLE_XET=1 .venv-mflux/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/flux-1-schnell-mflux-q4', max_workers=4)"

# Optional 2.5D depth parallax model (99 MB, Apache 2.0)
HF_HUB_DISABLE_XET=1 .venv-mflux/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/Depth-Anything-V2-Small-hf', max_workers=4)"
```

### 4. Optional: Local Ollama script director
```bash
brew install ollama
ollama pull qwen2.5-coder:7b
```
*(Without Ollama, you can still paste storyboard JSON generated by ChatGPT or Claude web directly inside Studio.)*

---

## Check System, Levels & AI Models Anytime

Run the built-in health & license checker:

```bash
.venv-core/bin/python -m creatoros.check_models
```

It reports macOS thermals, RAM/swap, disk free, CLI tools, isolated venvs, cached model sizes, commercial vs. non-commercial license status, Ollama status, and readiness for every CreatorOS Level.

---

## Running Each Level via CLI

```bash
# Level 0 — Classic Horror/Story Stills
.venv-core/bin/python -m creatoros.pipeline --project projects/midnight-mirror-001/project.json --device mps

# Level 1 — 2D Audio-Driven Talking Character
.venv-core/bin/python -m creatoros.pipeline --project projects/midnight-mirror-001/project.json --device mps --animate

# Level 3 — Story-Cut Engine (MLX anime stills + 30 FPS animated smartphone UI + FX/SFX)
.venv-core/bin/python -m creatoros.story_cut --project projects/last-signal-001/project.json --device mps

# Level 4 — Cartoon-Fable Engine (30 FPS vector Mina + neon kiosk + MLX night backgrounds)
.venv-core/bin/python -m creatoros.cartoon_engine --project projects/sleep-kiosk-001/project.json --device mps

# Bonus — Side-by-side 2.5D Depth Parallax comparison demo
.venv-mflux/bin/python -m creatoros.depth_parallax --image path/to/image.png --out output/parallax_demo.mp4

# Auto-generate a storyboard JSON via local Ollama (unloads model from RAM immediately)
.venv-core/bin/python -m creatoros.director --topic "The Elevator That Stops on Floor 13" --engine story_cut --project-name elevator-13-001
```

---

## Project Structure

```text
CreatorOS/
├── creatoros/
│   ├── studio_app.py           # FastAPI Local Studio v2.0 backend + job queue + thermal guard
│   ├── studio_telemetry.py     # Telemetry sparklines, storage breakdown, model catalog & LoRA datasets
│   ├── static/
│   │   ├── index.html          # Offline modern sidebar Studio shell (7 views)
│   │   ├── styles.css          # Dark-glass design system (zero external CDN deps)
│   │   └── app.js              # Interactive dashboard, editor, QA modal & Edit Lab client
│   ├── director.py             # Prompt -> Storyboard JSON (Ollama + paste mode)
│   ├── check_models.py         # System, Levels & AI model license checker
│   ├── system_monitor.py       # macOS CPU, RAM, swap, disk & thermal monitor
│   ├── asset_cleanup.py        # Reusable asset promotion & safe leftover cleanup
│   ├── web_assets.py           # Openverse & Wikimedia CC0/CC-BY image search
│   ├── mlx_image_gen.py        # Multi-model MLX wrapper (img2img, LoRA, SHA-256 cache)
│   ├── mlx_batch_worker.py     # 3-stage chunked low-RAM MLX batch worker
│   ├── depth_parallax.py       # 2.5D depth parallax & depth-split rain generator
│   ├── story_cut.py            # Level 3: Story-Cut rapid-cut Shorts engine
│   ├── ui_scenes.py            # 30 FPS vector smartphone UI scenes
│   ├── fx_overlays.py          # Motion, rain, shake, flicker & synthesized SFX
│   ├── cartoon_engine.py       # Level 4: Cartoon-Fable engine
│   ├── cartoon_character.py    # 2D expressive stick-figure character ('Mina')
│   ├── kiosk_hud.py            # Animated neon vending kiosk HUD
│   ├── pipeline.py             # Level 0 & 1 orchestrator
│   ├── visuals.py              # Procedural dark-horror scene renderer
│   ├── character_anim.py       # 2D audio-driven talking narrator
│   ├── tts_client.py           # Isolated TTS subprocess client
│   ├── tts_worker_kokoro.py    # Kokoro-82M worker (.venv-kokoro)
│   ├── subtitles.py            # Faster-Whisper per-segment alignment + ASS captions
│   ├── audio_fx.py             # Synthesized drones/heartbeat/stings
│   ├── renderer.py             # Frame-exact FFmpeg assembly + loudnorm (-14 LUFS)
│   ├── qa.py                   # 11-point automated video/audio QA validator
│   ├── kaggle_runner.py        # Optional Level 2 cloud Kaggle runner
│   ├── gpu_router.py           # GPU provider router
│   ├── level2_ingest.py        # Optional Level 2 cloud clip ingest
│   ├── config.py               # Central paths, voices & MLX license registry
│   └── THIRD_PARTY_NOTICES.md  # Upstream MIT/Apache/NC attributions
├── assets/
│   ├── characters/             # Locked style & character bibles
│   ├── library/                # Reusable generated backgrounds (gitignored)
│   └── references/             # Uploaded & CC-licensed references (gitignored)
├── projects/                   # Example Shorts project.json manifests
├── notebooks/                  # Optional Kaggle Level 2 notebook
├── benchmarks/                 # Voice & animation benchmark scripts
├── reports/                    # Architecture, compatibility & benchmark reports
├── requirements-*.lock         # Reproducible lockfiles for each isolated venv
├── setup.sh                    # Interactive one-command setup script
├── Start CreatorOS.command     # Double-click macOS Studio launcher
├── LICENSE                     # MIT License © 2026 Pushp
└── README.md
```

---

## Optional Cloud GPU (Level 2 Kaggle)

Local Levels `0`, `1`, `3`, `4`, and `2.5D` require **no Kaggle or cloud account**. If you want to experiment with optional free Kaggle T4 lip-sync (`notebooks/kaggle_level2_portrait_musetalk.ipynb`), place your own Kaggle token at `~/.kaggle/access_token` (`chmod 600 ~/.kaggle/access_token`). **Never commit API tokens to Git.**

---

## Roadmap

- [ ] Add inline Studio UI screenshots & demo reel to README
- [ ] More animated smartphone & HUD scene templates in `creatoros/ui_scenes.py`
- [ ] Additional voice presets and multi-speaker dialogue support
- [ ] Expanded automated unit tests for `qa.py`, `director.py`, and manifest parsing
- [ ] Verified Linux / Intel / CUDA community setup guide
- [ ] One-click `good first issue` onboarding docs for new contributors

---

## Contributing & Community

Contributions are welcome! Please read:

- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup, RAM/license rules, and PR checklist
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — community standards
- [SECURITY.md](SECURITY.md) — how to report vulnerabilities privately

If CreatorOS helps you build videos locally, consider **starring the repo** ⭐ to support development and help others discover it.

---

## License & Attribution

- **CreatorOS code:** MIT License — Copyright © 2026 **Pushp** ([LICENSE](LICENSE))
- **Third-party architecture patterns & AI models:** See [creatoros/THIRD_PARTY_NOTICES.md](creatoros/THIRD_PARTY_NOTICES.md)

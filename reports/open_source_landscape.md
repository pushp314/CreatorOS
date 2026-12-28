# Open-Source Landscape Assessment — CreatorOS

**Assessment Date:** 2026-12-28  
**Purpose:** Evaluate mature open-source projects to maximize reuse and avoid reinventing CreatorOS Media Engine components.  
**Reference Spec:** [Memo.md](file:///Users/pushp/Desktop/CreatorOS/Memo.md)

---

## 1. Shortlisted Repositories

| Repository | Primary Role | License | Commercial Use | Runtime / Stack | Fit for CreatorOS |
|---|---|---|---|---|---|
| [harry0703/MoneyPrinterTurbo](https://github.com/harry0703/MoneyPrinterTurbo) (`v1.3.14`, commit `9899162`) | End-to-end automated short-video pipeline (API, CLI, WebUI, TTS, Whisper, stock/AI video, FFmpeg/MoviePy, project revisions) | **MIT** *(code only; bundled assets have separate risks — see licensing report)* | Yes (code) | Python `>=3.11`, FastAPI, MoviePy `2.2.1`, FFmpeg, `faster-whisper` | **Primary reuse candidate** — covers ~65–70% of Memo Stages 1–7 out of the box |
| [comfyanonymous/ComfyUI](https://github.com/comfyanonymous/ComfyUI) (`Comfy-Org/ComfyUI`) | Headless node-graph AI media engine (image, video, audio generation) | **GPL-3.0** | Yes (with copyleft if modifying/distributing ComfyUI itself; API usage keeps client separate) | Python, PyTorch (CUDA primary; MPS limited), HTTP queue API (`:8188`) | **Secondary — M5 Remote GPU Worker only** (Wan 2.2 S2V/TI2V + optional Qwen3-TTS custom nodes) |
| [remotion-dev/remotion](https://github.com/remotion-dev/remotion) | Programmatic React-to-video rendering engine (animations, kinetic typography, diagrams) | **Source-available / Remotion License** (Free for individuals & teams `<=3` people; paid Company License `$100+/mo` at `4+` people) | Yes (free if `<=3` people; paid if `4+`) | Node.js, React, Headless Chrome + FFmpeg | **Optional future visual renderer** for rich motion graphics & templates (watch license scaling + 2–4 GB Chrome RAM/render) |
| [n8n-io/n8n](https://github.com/n8n-io/n8n) | Visual workflow automation & social publishing orchestration | **Sustainable Use License (SUL)** | Internal/agency/backend OK; **cannot** let external end-users build/edit workflows or resell SaaS automation | Node.js, Docker, webhooks/cron/API nodes | **Optional outer orchestration layer** (CreatorOS platform scheduling, approvals, publishing — **not** media rendering) |
| [Zulko/moviepy](https://github.com/Zulko/moviepy) (`v2.x`) | Python programmatic video editing library (already embedded in MoneyPrinterTurbo `2.2.1`) | **MIT** | Yes | Python, NumPy, Pillow, `imageio-ffmpeg` | **Already included inside MoneyPrinterTurbo** — do **not** adopt separately for heavy compositing due to Python/NumPy frame overhead |

---

## 2. Detailed Project Evaluations

### 2.1 MoneyPrinterTurbo (`harry0703/MoneyPrinterTurbo`)
- **Inspected locally:** Shallow clone at [research/MoneyPrinterTurbo](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo) (`v1.3.14`, commit `9899162`).
- **Strengths:** Mature FastAPI + CLI + Streamlit codebase, **356 test files**, >70% branch coverage CI gate, clean provider registries (`app/providers/tts/`, `app/providers/material/`, `app/providers/llm/`), `faster-whisper` word-level subtitle generation, **self-hosted Kokoro & Chatterbox OpenAI-compatible HTTP TTS**, `h264_videotoolbox` support, **BT.709 color tagging**, and a surprisingly strong content-addressed local FFmpeg revision engine (`app/services/video_project.py`).
- **Weaknesses:** Heavy cloud-provider sprawl (dozens of sponsor/third-party video APIs), bundled `resource/songs/` and proprietary-looking fonts lacking commercial license clearance, no native `qwen-tts`, no `Wan 2.2`, no `.ass` export, no BGM `sidechaincompress` ducking, no thumbnail export, and default MoviePy rendering is slower than pure FFmpeg.
- **Deep dive:** See [moneyprinterturbo_architecture.md](file:///Users/pushp/Desktop/CreatorOS/reports/moneyprinterturbo_architecture.md).

### 2.2 ComfyUI (`comfyanonymous/ComfyUI` / `Comfy-Org/ComfyUI`)
- **Strengths:** Industry-standard headless execution engine (`python main.py --listen --port 8188`) with JSON prompt-queue API. Strong native **Wan 2.2** support (including **Wan 2.2 S2V / Speech-to-Video** pipelines) and community **Qwen3-TTS** custom nodes (`ComfyUI-Qwen-TTS`, `ComfyUI-Qwen3-TTS`) for building reproducible audio→video graphs on remote CUDA GPUs.
- **Weaknesses:** **GPL-3.0 copyleft** (keep strictly unmodified behind an HTTP API boundary if CreatorOS ever becomes proprietary/distributed). Poor fit for a **16 GB MacBook Air M4** for video models (Wan 2.2 needs 24–80 GB CUDA VRAM or 64 GB+ Apple Silicon unified memory).
- **Verdict:** **Defer to M5** as the execution engine inside a rented CUDA GPU worker (e.g., RunPod/Modal) — do **not** install locally now.

### 2.3 Remotion (`remotion-dev/remotion`)
- **Strengths:** Unmatched developer experience for **animated typography, data visualizations, code walkthroughs, diagrams, and brand templates** in React/CSS/SVG — far cleaner and higher visual quality than FFmpeg `drawtext` or MoviePy `TextClip` for educational tech Shorts like `"How DNS Cache Poisoning Works"`.
- **Weaknesses:**
  - **Licensing cliff:** Free for individuals and for-profit teams up to **3 people**; at **4+ people**, requires a Company License starting at **$100/month minimum** (`$25/mo` Creator seat or `$0.01/render` Automators).
  - **Operational weight:** Renders via Headless Chrome + FFmpeg, requiring **2–4 GB RAM minimum** per concurrent worker (plus Chromium OS dependencies in Docker).
- **Verdict:** **Strong optional visual-scene renderer** for CreatorOS v2 (generate animated overlay/scene MP4s with Remotion, then feed into FFmpeg/MoneyPrinterTurbo `video_project.py`). Not required for M1 prototype.

### 2.4 n8n (`n8n-io/n8n`)
- **Strengths:** Battle-tested self-hosted workflow automation with HTTP Request, webhooks, scheduling, human-in-the-loop approvals, and YouTube/social integrations. Fits Hostinger KVM-8 (`8 vCPU / 32 GB RAM`) well alongside CreatorOS.
- **Weaknesses:** **Sustainable Use License (SUL)** forbids offering automation-as-a-service where *external end-users* create/edit workflows (internal/back-office use and hidden SaaS backends are allowed). Not a video engine.
- **Verdict:** **Complementary outer-layer orchestrator** (M6+ CreatorOS platform layer) to trigger the Media Engine API, track approvals, and schedule publishing — **not** part of the Media Engine itself.

### 2.5 MoviePy (`Zulko/moviepy` v2.x)
- **Strengths:** Permissive **MIT** license; v2.x dropped legacy `ImageMagick`/`OpenCV`/`PyGame`/`scipy` bloat in favor of Pillow + NumPy + `imageio-ffmpeg`. Simple Python compositing API.
- **Weaknesses:** Python/NumPy per-frame processing is substantially slower and more RAM-hungry than native FFmpeg filtergraphs; Pillow version cap conflict (`moviepy==2.2.1` caps Pillow `<12`, forcing MoneyPrinterTurbo to apply an explicit `uv` override to `pillow>=13.0.0,<14`!). Maintenance has historically been intermittent.
- **Verdict:** **Do not adopt independently.** Already bundled inside MoneyPrinterTurbo; prefer pure FFmpeg (`video_project.py` style) for CreatorOS's core rendering path.

---

## 3. Recommended Open-Source Stack Role Split

| Layer | Recommended Tool | Role | When |
|---|---|---|---|
| **Media Engine (Voice + Subtitles + Basic Video/API)** | **MoneyPrinterTurbo** (reused as service / selective modules) | Script→TTS→Whisper→SRT→FFmpeg/MoviePy pipeline, REST API, task queue | M1–M4 |
| **Revision-Safe Rendering Core** | **MoneyPrinterTurbo `app/services/video_project.py`** | Content-addressed pure-FFmpeg scene assembly & export | M3–M4 |
| **Primary / Secondary Local TTS** | **Kokoro-82M** (Apache 2.0) & **Qwen3-TTS** (Apache 2.0) behind OpenAI-compatible `/v1/audio/speech` server | Fits MoneyPrinterTurbo's existing `self_hosted.py` HTTP contract! | M1 |
| **Generative Video Worker (Remote GPU)** | **ComfyUI** (unmodified, headless API) + **Wan 2.2 TI2V-5B / S2V** | Optional AI-generated cinematic scenes | M5 |
| **Rich Motion Graphics (Optional)** | **Remotion** (evaluate headcount vs license) | Animated diagrams & kinetic typography scenes | Post-M4 |
| **Platform Workflow Automation (Optional)** | **n8n** (internal/backend only per SUL) | Topic intake, approval gates, publishing triggers | M6+ |

> **Core Insight:** Combining **MoneyPrinterTurbo** (MIT) with **local/remote OpenAI-compatible TTS servers** (Kokoro-82M + Qwen3-TTS) eliminates rebuilding ~70% of the pipeline, avoids dependency collisions inside one Python env, and keeps ComfyUI/Wan 2.2 cleanly isolated on rented CUDA GPUs.

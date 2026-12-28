# MoneyPrinterTurbo — Deep Source Architecture Audit

**Repository:** `https://github.com/harry0703/MoneyPrinterTurbo`  
**Inspected Checkout:** [research/MoneyPrinterTurbo](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo)  
**Version / Commit:** `v1.3.14` (`9899162`, PR #2021)  
**License:** MIT (`Copyright (c) 2024 Harry`) — [LICENSE](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/LICENSE)  
**Repo Size:** `483M` total (`app/`: `2.2M`, `webui/`: `1.7M`, `test/`: `4.2M`, `resource/`: `197M`, `desktop/`: `616K`)

> Every claim below is verified directly against source files in the shallow clone — not just the README.

---

## 1. High-Level Architecture & Entrypoints

| Entrypoint | File | Purpose |
|---|---|---|
| FastAPI Server | `main.py` → `app/asgi.py` → `app/router.py` | REST API on port `8080` (`/api/v1/*`) |
| CLI | [cli.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/cli.py) (`2,108` lines) | Full headless CLI (`mpt` console script via `app/launcher.py`) |
| Streamlit WebUI | `webui/Main.py` | Browser UI on port `8501` |
| Revision Renderer CLI | [video_project.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/services/video_project.py) (`991` lines) | Standalone local pure-FFmpeg content-addressed project renderer (`python -m app.services.video_project`) |
| Desktop Shell | `desktop/` | Packaged desktop wrapper |

### Core Directory Structure (`app/`)
- `app/config/config.py` (`731` lines) — TOML configuration loader/writer (`config.toml` / `config.example.toml`) with synchronized config sections (`_SynchronizedConfig`).
- `app/models/` — `schema.py` (`698` lines, Pydantic request/response & `VideoParams` models), `const.py`, `exception.py`, `llm_provider.py`.
- `app/controllers/v1/` — `video.py` (`721` lines), `llm.py`, `base.py` (optional API-key bearer auth via `verify_token`).
- `app/controllers/manager/` — `InMemoryTaskManager` and `RedisTaskManager` (`max_concurrent_tasks`, `max_queued_tasks`, atomic queue handling).
- `app/providers/llm/` — Declarative specs (`definitions/`), protocol adapters (`adapters/`), transport & response normalization.
- `app/providers/tts/` — Declarative registry (`registry.py`), HTTP/SDK providers (16 registered providers!), OpenAI-compatible self-hosted transport (`self_hosted.py`).
- `app/providers/material/` — Stock & AI video/image provider registry (`registry.py`), Pexels, Pixabay, Coverr, local files, WaveSpeed, etc.
- `app/services/` — Pipeline orchestration (`task.py`, `2,427` lines), video rendering (`video.py`, `2,456` lines), pluggable backend protocol (`render_backend.py`), local revision engine (`video_project.py`, `991` lines), subtitle generation (`subtitle.py`, `707` lines), voice dispatch (`voice.py`, `1,174` lines), materials (`material.py`, `2,378` lines), BGM (`bgm.py`, `464` lines), atomic task artifacts (`task_artifacts.py`), plus ~20 sponsor/third-party AI video API adapters.
- `app/utils/` — `file_security.py` (path traversal hardening), `subtitle_reader.py`, `subtitle_writer.py`, `request_logging.py`, `logging_utils.py`, `utils.py`.

---

## 2. Dependencies & Installation Requirements

From [pyproject.toml](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/pyproject.toml) (also `.python-version` = **`3.11`**, `uv.lock` = `765 KB`):
- **`requires-python = ">=3.11"`** — matches our locally installed `uv` Python `3.11.16`!
- Key runtime dependencies:
  - `moviepy==2.2.1` + `imageio-ffmpeg==0.6.0`
  - `override-dependencies = ["pillow>=13.0.0,<14"]` *(security override bypassing MoviePy's Pillow `<12` cap!)*
  - `fastapi==0.136.3`, `uvicorn==0.32.1`, `starlette==1.3.1`, `python-multipart==0.0.31`, `redis==5.2.0`
  - `streamlit==1.66.1`, `streamlit-tour==1.1.0` *(heavy UI dep bundled unconditionally)*
  - `faster-whisper==1.1.0`, **`av<19`** *(PyAV 19 removed `metadata_errors` used by `faster-whisper`!)*
  - `edge-tts==7.3.1` *(unofficial Microsoft consumer Read Aloud wrapper)*
  - `openai==2.24.0`, `litellm==1.103.1`, `google-genai==2.11.0`, `dashscope==1.20.14`, `azure-cognitiveservices-speech==1.41.1`
  - `pydub==0.25.1`, `khatt[video]==0.4.0` (HarfBuzz + FreeType subtitle shaping), `freetype-py==2.5.1`
  - `toml==0.10.2`, `pyyaml==6.0.3`, `loguru==0.7.3`, `requests==2.33.1`, `pyjwt[crypto]>=2.15.0,<3`, `filelock>=4.3.0,<5`
- **Notice what is NOT installed by default:** No `torch`, no `torchaudio`, no `transformers`, no `qwen-tts`, no `kokoro`, no `diffusers`. This keeps the core container lightweight and CPU-friendly!

### Deployment & Docker
- [Dockerfile](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/Dockerfile): `python:3.11-slim-trixie`, installs `uv`, `git`, `ffmpeg`, installs Python deps via `uv pip install --overrides requirements-security.txt`. Default `DOCKER_BUILD_MIRROR=china` (override to non-`china` + `PIP_USE_OFFICIAL=1` outside China).
- `Dockerfile.gpu` & `docker-compose.gpu.yml` exist for CUDA builds.
- `docs/security/trivy-2026-10-29.md`: Documents active container CVE remediation (migrating Debian 11 → Debian 13, cutting Critical findings `39 → 1`).

---

## 3. TTS Implementations (`app/providers/tts/`)

From [registry.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/providers/tts/registry.py) and [self_hosted.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/providers/tts/self_hosted.py):
- **Default (`azure-tts-v1`):** `edge-tts` (no key required — **high ToS/commercial risk**, see licensing report).
- **Cloud APIs (13):** Azure Speech (`azure-tts-v2`), SiliconFlow, Google Gemini TTS, Xiaomi MiMo, MiniMax Speech, ElevenLabs, Fish Audio, VoxCPM (cloud API), Aniwaffle, plus 4 `useapi.net` adapters (Kling, Google Vids, MiniMax, Mureka).
- **Self-Hosted OpenAI-Compatible HTTP TTS (2):**
  - **`kokoro`** (`[kokoro]` in `config.example.toml:1288`): targets `http://127.0.0.1:8880/v1/audio/speech` (e.g., `remsky/Kokoro-FastAPI`), supports `GET /audio/voices`, validates decoded audio duration, writes atomically via temp file + `os.replace`, stops unsafe retries on transport errors.
  - **`chatterbox`** (`[chatterbox]` in `config.example.toml:1279`): same `_openai_compatible_tts()` transport on port `4123`.
- **Crucial finding:** There is **no** native Python `qwen-tts` or `kokoro` library import, and **no** `qwen3-tts` registry entry. However, `_openai_compatible_tts()` is designed so any OpenAI-compatible `/v1/audio/speech` server (including a thin FastAPI wrapper around **Qwen3-TTS** or **Kokoro**) plugs straight into MoneyPrinterTurbo without rewriting the pipeline!
- **Timestamp limitation:** `self_hosted.py` explicitly notes self-hosted servers return no word-level timestamps — it returns a full-text `SubMaker` and instructs operators to set `subtitle_provider = "whisper"`.

---

## 4. Video Generation & Material Integrations

From [app/providers/material/registry.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/providers/material/registry.py):
- **Stock Video:** `pexels`, `pixabay`, `coverr`, `aigei`.
- **Local Files:** `local` (user-provided video clips or images).
- **Cloud AI Video (20+):** `metaso_minimax`, `ofox`, `infistar`, `modelflare`, `hiapi`, `jalapeno`, `hotapi`, `wavespeed`, `muapi`, `useapi`, `yir`, `pixelrouter`, `martllm`, `loopling`, `volcengine_seedance`, etc. *(All external paid APIs / sponsors.)*
- **AI Images:** `codex_image`, `useapi_image`, `clipcloud_image`, plus a documented standalone local SDXL server (`docs/local-image-server/server.py`, RealVisXL V5.0 Lightning, requires ~6.6 GB weights + 16 GB NVIDIA GPU).
- **Wan 2.2:** **Zero references or integrations exist anywhere in `app/` or `config.example.toml`.**

---

## 5. Rendering Pipeline: Dual Architecture!

MoneyPrinterTurbo actually has **two** rendering engines:

### Engine A — Default Pipeline (`app/services/video.py` via `LocalMoviePyBackend`)
- Wrapped behind `RenderBackend` Protocol in [render_backend.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/services/render_backend.py).
- Uses **MoviePy `2.2.1`** (`CompositeVideoClip`, `ImageClip`, `TextClip`, `SubtitlesClip`) + direct FFmpeg concat.
- **Strong details found in source:**
  - Supports codecs: `libx264`, `h264_nvenc`, `h264_amf`, `h264_qsv`, `h264_mf`, and **`h264_videotoolbox`** (Apple Silicon hardware encoding!) with automatic runtime fallback to `libx264`.
  - Applies **BT.709 color matrix & tags** (`_BT709_VIDEO_FILTER`) so YouTube/players don't shift sRGB→BT.601 colors.
  - Default `audio_codec = "aac"`, `audio_bitrate = "192k"`, `fps = 30`.
  - Uses `ExitStack` to prevent leaked FFmpeg child processes.
  - Supports clip transitions, image motion, cover/fit aspect handling, and `pop_spring` subtitle animation (`_SUBTITLE_SPRING_DURATION_SECONDS = 0.18`).
- **Weaknesses:** Default encoding is MoviePy-mediated (slow CPU rendering for 1080×1920), no `sidechaincompress` audio ducking, no `loudnorm` loudness normalization, and no `.ass` export.

### Engine B — Opt-In Revision Engine (`app/services/video_project.py` — Hidden Gem!)
- **Pure FFmpeg (`local-ffmpeg-v3`)** — zero MoviePy, zero API calls, zero credentials!
- **Content-addressed SHA-256 stage graph:** `audio → timing → scene → assembly → export`. Changing BGM **never** invalidates scene renders!
- **Security & reliability:** OS-level `fcntl`/`msvcrt` file locks, atomic JSON + temp-file `os.replace`, `-protocol_whitelist file,pipe` (prevents SSRF via malicious playlists), `-format_whitelist`, exact PCM sample→frame rounding, even-dimension validation, `-pix_fmt yuv420p`, `-bf 0` (prevents DTS overlap on concat), `-movflags +faststart`, cancel/retry support, and FFmpeg toolchain fingerprint tracking.
- **Limitation:** Expects *pre-prepared* per-scene footage/audio; does not burn subtitles, generate TTS, or apply `sidechaincompress` ducking (`amix` fixed volume only).

---

## 6. Subtitle Generation (`app/services/subtitle.py`)
- Supports two paths: TTS `SubMaker` timestamps (Edge/Azure) **or** local **`faster-whisper`** (`cpu`/`cuda`, `int8` default, `vad_filter=True`, `word_timestamps=True`, `initial_prompt`, explicit `language`).
- Modes in `app/models/schema.py`: `sentence` or `word_by_word`; animation `none` or `pop_spring`.
- Uses `khatt` (HarfBuzz + FreeType) for complex/Arabic script shaping.
- **Missing:** Only writes **`.srt`** (`app/utils/subtitle_writer.py`). No **`.ass`** export, no active karaoke word-color highlighting within a full phrase line, no keyword emphasis styling.

---

## 7. API, CLI, Persistence, Tests & Error Handling
- **REST API (`app/controllers/v1/video.py`):**
  - `POST /api/v1/videos`, `/subtitle`, `/audio`
  - `GET /api/v1/tasks`, `GET/DELETE /api/v1/tasks/{task_id}`
  - `GET/POST /api/v1/musics`, `GET/POST /api/v1/materials`
  - `GET/HEAD /api/v1/stream/{file_path}` (HTTP Byte-Range streaming!), `GET/HEAD /api/v1/download/{file_path}`
  - `POST /api/v1/llm/*` (script/terms generation)
  - Optional bearer token auth via `verify_token` + path-traversal validation (`file_security.py`).
- **Task Persistence & Concurrency:** `InMemoryTaskManager` or `RedisTaskManager`, per-task directory locking (`task_directory_lock`), atomic `script.json` writes (`task_artifacts.py`), stale cross-post recovery.
- **Testing & Code Quality:** **356 test files** (`test_*.py`), pytest branch coverage gate `fail_under = 70%`, `ruff` linting, GitHub Actions CI (`ci.yml`, `docker-ghcr.yml`, `security.yml`).
- **Configuration:** Single `config.toml` file (from `config.example.toml`, `65 KB`) — comprehensive, though sprawling with sponsor/API sections.

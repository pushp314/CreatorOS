# Recommended CreatorOS Architecture (Open-Source-First)

**Assessment Date:** 2026-12-28  
**Decision Milestone:** Open-Source-First Architecture Revision  
**Status:** Recommendation Ready — **Awaiting Pushp's Approval Before Modifying Code or Installing**

---

## 1. Integration Strategy Comparison (Options A vs B vs C)

| Criterion | **Option A: Independent Service** (Run unmodified MPT via API/CLI) | **Option B: Fork & Customize MPT** | **Option C: Selective Module Reuse + Own Orchestration** *(Recommended)* |
|---|---|---|---|
| **Reuse vs Reinvention** | High reuse, but forces MPT's single-track voice, random stock assembly, SRT-only, no-ducking workflow | High reuse initially, but inherits full 15k-LOC + 20+ sponsor APIs + Streamlit bloat | **Optimal reuse** — borrows MPT's cleanest MIT modules (`video_project.py`, `subtitle.py`, `self_hosted.py` contract, `file_security.py`, `task_artifacts.py`) without legacy baggage |
| **Maintainability** | Good until CreatorOS needs segmented WAVs, ASS styling, ducking, or QA gates — then messy workarounds | **Poor** — hard merges against fast-moving upstream PRs (already at PR #2021+!) | **Excellent** — small, clean CreatorOS codebase (~1–2k LOC) with explicit contracts and no bloat |
| **Dependency Conflicts** | Cleanly isolated HTTP boundary | **High** — drags in `streamlit`, `litellm`, `moviepy==2.2.1` (`pillow>=13` override), `dashscope`, `edge-tts`, `av<19`, plus future `transformers==4.57.3` | **Minimal** — core uses only `ffmpeg-full`, `pillow`, `numpy`, `pydantic`, `pyyaml`, `faster-whisper`; TTS runs in isolated worker venvs |
| **Upgrade Compatibility** | Easy to pull Docker images | Painful rebase/merge conflicts across 19k+ lines | Cherry-pick targeted upstream improvements (e.g., `video_project.py` v4 updates) safely |
| **Performance (16 GB Mac / KVM-8)** | MoviePy default path is slow & RAM-heavy; Streamlit + 20 provider imports add overhead | Same unless core `video.py` is ripped out | **Fastest** — pure FFmpeg (`video_project.py` pattern), zero MoviePy overhead, zero idle heavy models |
| **Licensing Safety** | Must still block `edge-tts`, `resource/songs/`, uncleared fonts via config | Easy to accidentally ship uncleared `resource/` assets | **Cleanest** — MIT source attribution only; **never copy** `resource/songs/`, proprietary fonts, or `edge-tts` |
| **Character Consistency / Wan 2.2 Readiness** | Poor fit (MPT has no scene-identity or Wan concept) | Awkward bolt-on to stock-clip pipeline | **First-class** — scene manifest natively accepts image, programmatic clip, or future remote Wan 2.2 MP4 |

### **Final Recommendation: Option C — Selective Module Reuse + Lightweight CreatorOS Orchestrator (with OpenAI-Compatible TTS Microservice Pattern)**

**Why Option C beats A and B (evidence-based):**
1. **Option B (forking)** traps CreatorOS in merging against a rapidly churning 483 MB repo packed with Streamlit UI, 20+ sponsor video APIs, `edge-tts` ToS risk, unlicensed `resource/songs/`, and MoviePy's Pillow `<12` cap conflict.
2. **Option A (running MPT unmodified as a service)** is great for quick stock-clip experiments, *but* breaks down on CreatorOS's core Memo requirements: segmented per-scene WAV masters, exact voice↔scene lock, ASS animated keyword subtitles, `sidechaincompress` audio ducking, `loudnorm`, `thumbnail.jpg`, automated QA, and clean project export layout (`output/<project>/`).
3. **Option C** harvests the **best ~60% of the engineering work already solved** in MIT-licensed MoneyPrinterTurbo (plus adopts MPT's proven HTTP `/audio/speech` contract!) while keeping CreatorOS lean, legal, fast on M4/KVM-8, and ready for Wan 2.2 in M5.

*(Pragmatic bonus: During M1–M2, you may still run unmodified MPT Docker/CLI **as a reference benchmark** against CreatorOS output if helpful — zero code changes required.)*

---

## 2. Target CreatorOS Architecture

```text
                    ┌──────────────────────────────────────────┐
                    │   CreatorOS Platform / Optional n8n      │  (M6+: approvals, scheduling,
                    │   (internal ops only per n8n SUL)        │   publishing — NOT rendering)
                    └────────────────────┬─────────────────────┘
                                         │ JSON job spec (project.json)
                                         ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     CreatorOS Media Engine (Python 3.11)                   │
│                         [lightweight .venv-core]                           │
│                                                                            │
│  1. Input & Segmenter ──► segments.json (script → scene_001..N)            │
│  2. TTS Client ──────────► OpenAI-compatible HTTP /v1/audio/speech         │
│                            (reused pattern from MPT self_hosted.py)        │
│  3. Subtitle Engine ─────► reused MPT subtitle.py (faster-whisper int8)    │
│                            + new SRT/words → subtitles.ass converter       │
│  4. Visual Prep ─────────► Pillow scenes/diagrams (now)                    │
│                            │  plug-in: Pexels/Pixabay (attr. tracked)      │
│                            │  plug-in: Remotion scenes (optional v2)       │
│                            │  plug-in: Remote ComfyUI/Wan 2.2 (M5)         │
│  5. Revision Renderer ───► adapted MPT video_project.py (pure FFmpeg!)     │
│                            + sidechaincompress ducking + loudnorm (-14 LUFS)│
│                            + libass subtitle burn-in + BT.709 +faststart   │
│                            + thumbnail.jpg                                 │
│  6. QA Validator ────────► ffprobe, blackdetect, ebur128, duration 27–33s  │
└────────────────────────────────────────────────────────────────────────────┘
         │                                               │
         ▼                                               ▼
┌──────────────────────────────┐        ┌────────────────────────────────────┐
│  TTS Worker(s) [HTTP /v1]    │        │  M5 Remote GPU Worker [HTTP API]   │
│  • Local M4: Kokoro-82M      │        │  • Unmodified ComfyUI (GPL-3.0 API)│
│    (.venv-kokoro, Apache 2.0)│        │  • Wan 2.2 TI2V-5B / S2V (Apache)  │
│  • Local M4 test / Remote:   │        │  • Optional Qwen3-TTS 1.7B         │
│    Qwen3-TTS 0.6B/1.7B       │        │  • RunPod / Modal (RTX 4090/A100)  │
│    (.venv-qwen-tts, Apache)  │        │  • Explicit budget gate required   │
│  • KVM-8 Prod: Kokoro CPU    │        └────────────────────────────────────┘
└──────────────────────────────┘
```

### Exact MoneyPrinterTurbo Modules to Reuse (with MIT Notice)
| Source File (MIT) | Reuse Mode | Purpose |
|---|---|---|
| `app/services/video_project.py` | **Adapt directly** | Content-addressed pure-FFmpeg DAG, SHA-256 caching, atomic writes, `fcntl` locking, `-protocol_whitelist file,pipe`, `-movflags +faststart`, selective scene rebuilds |
| `app/providers/tts/self_hosted.py` | **Reuse pattern** | OpenAI-compatible `/v1/audio/speech` client, atomic temp-file validation, safe retry boundaries |
| `app/services/subtitle.py` | **Adapt directly** | Lazy `faster-whisper` loading, `vad_filter`, `word_timestamps`, sentence boundary handling |
| `app/services/task_artifacts.py` | **Reuse directly** | Thread-safe atomic JSON artifact persistence |
| `app/utils/file_security.py` | **Reuse directly** | Safe path-resolution preventing directory traversal |
| `app/services/video.py` (`_BT709_VIDEO_FILTER` + codec probe snippet) | **Cherry-pick snippet** | BT.709 color tagging & `h264_videotoolbox` / `libx264` fallback |

### Explicitly Excluded from MoneyPrinterTurbo
- `resource/songs/` (unlicensed YouTube music risk)
- Proprietary/unverified fonts (`MicrosoftYaHei*`, `STHeiti*`, `UTM Kabel KT.ttf`)
- `edge-tts` / `azure-tts-v1` (Microsoft consumer ToS risk)
- Streamlit WebUI & `streamlit-tour`
- 20+ sponsor/paid AI video API wrappers
- MoviePy as core renderer (pure FFmpeg replaces it cleanly)

---

## 3. Updated Milestone Roadmap (Minimizing Rebuilt Work)

| Milestone | Scope | Reused | New Code |
|---|---|---|---|
| **M0 + Arch Rev (Done)** | Hardware audit + open-source evaluation + 6 reports | — | — |
| **M1 — Voice Workers** | Install `ffmpeg-full`, `sox`, `espeak-ng`; build tiny `/v1/audio/speech` workers for **Kokoro-82M** & **Qwen3-TTS 0.6B** (`.venv-kokoro`, `.venv-qwen-tts`, Python 3.11); benchmark Technical Presenter sample (RAM, RTF, MPS vs CPU); optional 1.7B solo test | MPT `self_hosted.py` HTTP contract | ~150-line FastAPI TTS wrapper + benchmark script |
| **M2 — Subtitles & Visuals** | Adapt MPT `subtitle.py` (`faster-whisper small.en`, `int8` CPU); add SRT/word→`.ass` keyword-highlight builder; Pillow educational scene/diagram generator; licensed OFL fonts & BGM | MPT `subtitle.py`, `task_artifacts.py` | `.ass` exporter + Pillow scene templates |
| **M3 — FFmpeg Render Engine** | Adapt MPT `video_project.py` into CreatorOS render core: add `sidechaincompress` ducking, `loudnorm`, `libass` burn-in, BT.709 tags, `thumbnail.jpg` | MPT `video_project.py`, `_BT709_VIDEO_FILTER` | Mix/ducking + ASS + thumbnail filters |
| **M4 — Automated QA** | Build `ffprobe` + `blackdetect` + `ebur128` + sync + 27–33s verifier; produce first complete 30s vertical MP4 | — | QA script + benchmark JSON report |
| **M5 — Wan 2.2 Experiment** | Rented CUDA GPU (budget approval required) running unmodified **ComfyUI** headless API + Wan 2.2 TI2V-5B / S2V | ComfyUI + official Wan 2.2 workflows | Thin client feeding clips into `video_project.py` |
| **M6 — CreatorOS Readiness** | FastAPI wrapper, Dockerfiles (KVM-8 CPU + optional GPU worker), optional Remotion templates & n8n publishing flows | MPT `file_security.py`, queue patterns | Service API + Docker + docs |

---

## 4. Approval Checklist Before Starting M1

Please confirm:
1. **Approve Architecture Option C** (selective MIT module reuse + clean CreatorOS orchestrator + HTTP `/v1/audio/speech` TTS workers — keeping upstream `research/MoneyPrinterTurbo/` read-only with attribution).
2. **Approve M1 system installs:** `brew install sox espeak-ng ffmpeg-full`.
3. **Approve M1 Python environments & downloads:** `uv` Python `3.11.16` venvs (`.venv-core`, `.venv-kokoro`, `.venv-qwen-tts`), downloading `hexgrad/Kokoro-82M` (~0.5 GB) and `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (~2.5 GB) only (1.7B deferred until 0.6B results reviewed).
4. **Confirm cleanup policy for `research/MoneyPrinterTurbo/`:** Keep as read-only reference while extracting cited MIT modules (with `LICENSE` notice preserved), or remove after extraction?

**Ready for Pushp's approval to begin M1.**

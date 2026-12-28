# M0 Dependency Plan — CreatorOS Media Engine

**Assessment Date:** 2026-12-28  
**Milestone:** M0 — Environment Assessment (plan only; nothing installed)  
**Target Python:** **`3.11.16` (`arm64`, already installed via `uv`)**  
**Environment Tool:** **`uv 0.12.5`** (already installed via Homebrew)

---

## 1. Python Version Selection & Requirements

| Component | Official Python Requirement | Compatible with `3.11.16`? | Compatible with Homebrew `3.14.6`? | Compatible with System `3.9.6`? |
|---|---|---|---|---|
| `Memo.md` specification | `>= 3.11` | **Yes** | Yes (in theory) | **No** |
| `qwen-tts` (`0.1.1`) | `>= 3.9` (classifiers 3.9–3.13) | **Yes** | **Risky / Unlisted** | Yes (but violates Memo) |
| `kokoro` (`0.9.4`) | `>= 3.10, < 3.14` | **Yes** | **No (explicitly excluded)** | **No** |
| `faster-whisper` / `ctranslate2` | `3.10+` (`3.11`/`3.12` most stable) | **Yes** | Installed (`1.2.1` / `4.8.1`), but `av` wheel risk on new minors | **No** |
| `openai-whisper` | `>= 3.8` (`3.10–3.12` recommended) | **Yes** | Risky (depends on `numba`/`llvmlite`/`torch`) | Yes |
| `Wan2.2` (separate M5 env) | `>= 3.8` (`3.10–3.11` recommended) | **Yes** (Linux/CUDA worker) | **No** | **No** |
| `PyTorch` (macOS arm64 MPS) | `3.10–3.13` (broadest wheel matrix) | **Yes** | Delayed/limited ecosystem wheels | Dropping support |

### Recommendation
Use **`/Users/pushp/.local/bin/python3.11` (`cpython-3.11.16-macos-aarch64-none`)** with an isolated project-local `.venv` managed by `uv`. Do **not** install into Homebrew Python `3.14.6` (268 existing packages, `numpy==2.5.2`, excluded by `kokoro`) or macOS system Python `3.9.6`.

*(Alternative if a future package requires 3.12: `uv` lists `cpython-3.12.14-macos-aarch64-none` as available to download, though 3.11.16 is already cached locally and satisfies every approved dependency.)*

---

## 2. Official Package Dependencies (Verified)

### A. Qwen3-TTS (`qwen-tts==0.1.1`, `QwenLM/Qwen3-TTS`)
From `pyproject.toml`:
- `requires-python = ">=3.9"` (classifiers: 3.9–3.13)
- Exact pins:
  - **`transformers==4.57.3`** *(strict pin)*
  - **`accelerate==1.12.0`** *(strict pin)*
- Unpinned dependencies:
  - `gradio` *(pulls in `fastapi`, `uvicorn`, `pydantic`, `starlette`, `httpx`, etc.)*
  - `librosa` *(pulls in `numba`, `llvmlite`, `scipy`, `scikit-learn`, `soundfile`, `soxr`)*
  - `torchaudio` *(must match installed `torch` version)*
  - `soundfile` *(bundles `libsndfile`)*
  - `sox` *(Python wrapper — expects system `sox` binary for certain operations)*
  - `onnxruntime`
  - `einops`
- Optional CUDA-only acceleration (do **NOT** install on macOS):
  - `flash-attn` (CUDA only; fails to build on Apple Silicon)

### B. Kokoro-82M (`kokoro>=0.9.4`, `hexgrad/kokoro`)
From `pyproject.toml`:
- `requires-python = ">=3.10, <3.14"`
- Dependencies:
  - `huggingface_hub`
  - `loguru`
  - `misaki[en]>=0.9.4` *(G2P library; pulls in `spacy` / `num2words` / `phonemizer` / `espeakng-loader`)*
  - `numpy`
  - `torch`
  - `transformers`
- System dependency:
  - **`espeak-ng`** (required for OOD English fallback & non-English languages)

### C. Whisper / faster-whisper
- **`faster-whisper`** (`SYSTRAN/faster-whisper`): `ctranslate2`, `huggingface_hub`, `tokenizers`, `onnxruntime`, `av` (PyAV). Note: already installed in Homebrew Python 3.14 as `1.2.1`, **not** in Python 3.11.
- **`openai-whisper`** (`openai/whisper`): `torch`, `numpy`, `numba`, `tiktoken`, `tqdm`, `more-itertools`. Requires system `ffmpeg`.

### D. Core Pipeline Libraries (per `Memo.md` Section 3)
- `pillow` (image preparation, resizing, cropping, overlays)
- `numpy` (audio/timing math)
- `pyyaml` (templates & configs)
- `pydantic` (structured project config validation)
- `fastapi` + `uvicorn` (M6 API layer — **defer until M6** or keep optional extra)

### E. Wan 2.2 TI2V-5B (`Wan-Video/Wan2.2` — **Separate Environment / M5 Only**)
- `torch>=2.4.0`, `torchvision`, `diffusers>=0.31.0`, `transformers>=4.49.0`, `flash_attn` (CUDA only)
- **Must NOT be installed into the main Media Engine `.venv`** (conflicts with `qwen-tts` pins and requires CUDA-specific PyTorch wheels).

---

## 3. Identified Dependency Conflicts & Risks

| # | Conflict / Risk | Severity | Details | Mitigation |
|---|---|---|---|---|
| 1 | **Strict `transformers==4.57.3` pin in `qwen-tts`** | **High** | `qwen-tts==0.1.1` hard-pins `transformers==4.57.3` and `accelerate==1.12.0`. Installing `kokoro`, `qwen-asr`, or newer `diffusers` later can attempt to upgrade `transformers` and break `qwen-tts`. | Create **one locked main env** anchored on `transformers==4.57.3`, or **separate venvs** (`venv-qwen`, `venv-kokoro`) if `kokoro`/`misaki` conflict during resolution. Keep `Wan 2.2` completely isolated. |
| 2 | **Homebrew Python `3.14.6` vs `kokoro` & `numpy 2.5.2`** | **High** | `kokoro` specifies `<3.14`. Global `python3.14` already has `numpy==2.5.2`, which breaks packages with `numpy<2` or older `numba`/`spacy`/`librosa` wheels. | Never use `/opt/homebrew/bin/python3` or plain `pip3`. Explicitly pass `--python /Users/pushp/.local/bin/python3.11` to `uv venv`. |
| 3 | **`numba` / `llvmlite` / `spacy` / `numpy` interaction** | **Medium** | `librosa` (via `qwen-tts`), `openai-whisper`, and `spacy` (via `misaki[en]` for `kokoro`) can disagree on `numpy 1.x` vs `2.x` depending on resolved versions. | Prefer `faster-whisper` over `openai-whisper` in the core pipeline. Lock resolved versions with `uv lock` / `uv pip compile` and test dry-run resolution before installing. |
| 4 | **`gradio` transitive footprint in `qwen-tts`** | **Low–Med** | `qwen-tts` lists `gradio` as a hard dependency even for headless CLI use, pulling in `fastapi`, `pydantic`, `starlette`, `httpx`, and pinning ranges that may collide with M6's FastAPI version. | Isolate M6 API server dependencies or verify exact `gradio`/`fastapi` compatibility before locking M6. |
| 5 | **`flash-attn` on macOS Apple Silicon** | **High** | CUDA-only package; fails to compile on macOS arm64. | Never install `flash-attn` on the Mac. Use `sdpa` / eager attention in PyTorch. |
| 6 | **Missing `sox`, `espeak-ng`, and `ffmpeg` binaries** | **High** | Python wrappers (`sox`, `phonemizer`, subtitle burning) will fail at runtime without system binaries. | Install via Homebrew prior to Python model testing. |
| 7 | **Homebrew `ffmpeg` vs `ffmpeg-full`** | **Medium** | Default Homebrew `ffmpeg` formula omits `libass`/`freetype`/`fontconfig`, removing `subtitles`, `ass`, and `drawtext` filters needed for `Memo.md` Stages 4 & 6. | Install `ffmpeg-full` (keg-only) and configure its explicit path `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg` in Media Engine config (or verify standard `ffmpeg` flags first). |
| 8 | **Single-model `torch` / `torchaudio` mismatch** | **Medium** | Installing `qwen-tts` after `torch` may pull an incompatible `torchaudio` version if unpinned. | Install matching `torch` + `torchaudio` arm64 wheels **first**, explicitly pinned together. |
| 9 | **HF Hub version skew** | **Low** | `transformers==4.57.3` expects compatible `huggingface-hub` (`<1.0` in many 4.x releases). Note Homebrew `python3.14` has `huggingface-hub==1.29.0` globally — another reason to isolate in `.venv`. | Let `uv` resolve `huggingface-hub` strictly within `.venv` matching `transformers==4.57.3`. |

---

## 4. Recommended Environment Layout (Do Not Create Yet)

```text
CreatorOS/
├── .venv-core/         # Python 3.11.16 — Pipeline orchestration, Pillow, NumPy, PyYAML, faster-whisper, (M6 FastAPI)
├── .venv-qwen-tts/     # Python 3.11.16 — Isolated Qwen3-TTS (transformers==4.57.3, accelerate==1.12.0, torch+torchaudio)
├── .venv-kokoro/       # Python 3.11.16 — Isolated Kokoro-82M benchmark (avoids any conflict with qwen-tts pins)
└── experiments/wan-2.2/ # M5 only — Linux CUDA GPU worker environment (NOT local macOS)
```

*Alternative (simpler if dry-run resolution is clean):* A single `.venv` containing both `qwen-tts` and `kokoro` can be tested via `uv pip compile --dry-run` at the start of M1. Because **separate worker venvs** eliminate cross-model pin conflicts and keep memory/process boundaries clean (also simplifying subprocess-based model unloading on 16 GB RAM), **separate TTS venvs** are recommended as the safer production pattern.

---

## 5. System Dependencies Required Before M1

| Package (Homebrew) | Purpose | Required For |
|---|---|---|
| `ffmpeg-full` *(keg-only)* | Video/audio encoding (`libx264`, `h264_videotoolbox`, `aac`), `libass` / `drawtext` / `subtitles` filters | M3 Rendering, M4 QA, audio mastering |
| `sox` | Audio processing binary required by `sox` Python wrapper in `qwen-tts` | M1 Qwen3-TTS |
| `espeak-ng` | Phonemization binary required for Kokoro-82M English OOD & non-English | M1 Kokoro-82M benchmark |

*Already present (no reinstall needed):* `uv 0.12.5`, `git 2.55.0`, `portaudio 19.7.0`, `freetype 2.14.3`, `harfbuzz 14.3.0`, `fontconfig 2.18.2`, `webp 1.6.0`, Apple CLT `clang 21.0.0`.

---

## 6. Proposed Installation Sequence (Awaiting Pushp's Approval — M1+)

1. **System dependencies (M1 Step 1):**
   - `brew install sox espeak-ng`
   - `brew install ffmpeg-full` *(verify `ffmpeg -encoders` and `-filters` for `libx264`, `h264_videotoolbox`, `aac`, `subtitles`, `ass`, `drawtext`, `zoompan`, `sidechaincompress`, `loudnorm`)*
2. **Create isolated Python 3.11 environment(s) (M1 Step 2):**
   - `uv venv --python /Users/pushp/.local/bin/python3.11 .venv-qwen-tts`
   - Install matching `torch` and `torchaudio` (arm64 macOS wheels) and **run a 2-second MPS smoke check** (`torch.backends.mps.is_built()`, `torch.backends.mps.is_available()`, `torch.device("mps")` matmul) before installing any model packages.
3. **Dry-run resolve & install Qwen3-TTS (M1 Step 3):**
   - Dry-run resolve `qwen-tts==0.1.1` against installed `torch`/`torchaudio` (confirm no `flash-attn`, no downgrades).
   - Install `qwen-tts==0.1.1` (exact version recorded via `uv pip freeze > requirements-qwen-tts.lock`).
4. **Verify disk & RAM, then download one Qwen3-TTS checkpoint (M1 Step 4):**
   - Start with **`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`** (~2.5 GB total repo incl. tokenizer).
   - Test short sample generation, record peak RSS, wall-clock time, RTF, and MPS vs CPU behavior.
   - Only after 0.6B passes, optionally test **`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`** (~3.9 GB) one at a time (unloaded between runs).
5. **Isolated Kokoro-82M benchmark env (M1 Step 5):**
   - `uv venv --python /Users/pushp/.local/bin/python3.11 .venv-kokoro`
   - Install `torch`, `kokoro>=0.9.4`, `soundfile`, `misaki[en]>=0.9.4`.
   - Test with `PYTORCH_ENABLE_MPS_FALLBACK=1` (and compare CPU vs MPS timing) on the same benchmark script.
6. **Core pipeline & subtitle alignment env (M2 Step 1):**
   - `uv venv --python /Users/pushp/.local/bin/python3.11 .venv-core`
   - Install `pillow`, `numpy`, `pyyaml`, `pydantic`, `soundfile`, `faster-whisper`.
   - Reuse already-cached `Systran/faster-whisper-tiny.en` (74 MB) for smoke test; evaluate `small.en` (~484 MB) for alignment quality.
7. **Deferred:**
   - `fastapi` / `uvicorn` + Docker image setup → **M6**
   - `Wan 2.2 TI2V-5B` + CUDA stack → **M5 (external GPU worker only)**

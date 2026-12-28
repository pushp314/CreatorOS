# M0 Model Compatibility Report — CreatorOS Media Engine

**Assessment Date:** 2026-12-28  
**Target Local Machine:** MacBook Air M4 (`Mac16,13`), 10-core CPU / 10-core GPU (`Metal 4`), 16 GB Unified Memory, `220 GiB` (`235.8 GB`) free SSD  
**Target Production VPS:** Ubuntu 24.04 Hostinger KVM-8 (CPU only, no assumed GPU)

> **Evidence Note:** Because PyTorch is **not yet installed**, Apple Silicon compatibility assessments below are based on official repository specifications, known backend characteristics, and confirmed hardware/MLX Metal availability. **Actual runtime validation on MPS vs CPU must occur in M1 before finalizing the default model.** No weights were downloaded in M0.

---

## 1. Summary Matrix

| Model | Official Repo | Licence | Commercial Use | Disk Storage (Est.) | Runtime Peak RAM (Est.) | Mac M4 16 GB Practicality | Recommended Backend (Mac) |
|---|---|---|---|---|---|---|---|
| **Qwen3-TTS 0.6B** | `QwenLM/Qwen3-TTS` | Apache 2.0 | Yes | ~2.5 GB | ~3.5–5.5 GB (bf16/fp16) | **Likely Practical** (test in M1) | PyTorch `mps` (test vs `cpu`); optional MLX later if approved |
| **Qwen3-TTS 1.7B** | `QwenLM/Qwen3-TTS` | Apache 2.0 | Yes | ~3.9–4.5 GB | ~6–10 GB (bf16/fp16) | **Tight / Marginal** (close other apps; may swap) | PyTorch `mps` (if fast) or external CUDA GPU |
| **Kokoro-82M** | `hexgrad/kokoro` | Apache 2.0 | Yes | ~0.5–1.0 GB | ~0.8–2.0 GB | **Highly Practical** | PyTorch `mps` (`PYTORCH_ENABLE_MPS_FALLBACK=1`) or `cpu` |
| **faster-whisper** | `SYSTRAN/faster-whisper` | MIT | Yes | 0.07–1.6 GB (size-dependent) | ~0.3–3.0 GB (`int8`) | **Highly Practical** | CTranslate2 `cpu` (`int8`) or experimental `mps` |
| **openai/whisper** | `openai/whisper` | MIT | Yes | 0.14–3.1 GB | ~1.0–10 GB | **Practical** (`tiny`–`medium`) | PyTorch `mps` / `cpu` (prefer `faster-whisper`) |
| **Wan 2.2 TI2V-5B** | `Wan-Video/Wan2.2` | Apache 2.0 | Yes | ~20–34 GB weights (+50–100 GB workspace) | ~24–56 GB | **NOT Practical Locally** | External CUDA GPU (`24 GB+` VRAM min; `80 GB` rec.) |

---

## 2. Detailed Model Evaluations

### 2.1 Qwen3-TTS 0.6B (Primary TTS Candidate)

- **Official repository:** `https://github.com/QwenLM/Qwen3-TTS` (PyPI: `qwen-tts==0.1.1`)
- **Exact model / checkpoints (Hugging Face):**
  - `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` *(preset speakers + style instructions — best fit for Memo's 3 voice profiles)*
  - `Qwen/Qwen3-TTS-12Hz-0.6B-Base` *(3-second voice cloning; do not clone without explicit permission)*
  - Shared speech tokenizer: `Qwen/Qwen3-TTS-Tokenizer-12Hz` (`682 MB` `model.safetensors`, bundled under `speech_tokenizer/` in full repos)
- **Licence:** **Apache 2.0** (code and weights; commercial use permitted with notice preservation).
- **Hardware requirements:**
  - Designed primarily for NVIDIA CUDA GPUs with `bfloat16`/`float16` and `flash_attn` (FlashAttention-2).
  - Approximate weight memory: ~1.8 GB on disk for `model.safetensors`, plus tokenizer (682 MB) and KV-cache/activations → ~3.5–5.5 GB runtime memory in half precision; doubles if forced to `float32`.
- **Compatibility with Apple Silicon (M4, 16 GB):**
  - **Moderate / Needs M1 Runtime Test.** No CUDA or `flash-attn` on macOS. Must run PyTorch `mps` (using `sdpa` or eager attention) or `cpu`.
  - Fits comfortably within 16 GB unified memory *if background apps are trimmed* (currently only ~4–6 GB free before swap under heavy desktop load).
  - *Note:* Community MLX ports (e.g., `qwen3-tts-apple-silicon`) exist and may run significantly faster/cooler on M4, **but they are not the official `QwenLM/Qwen3-TTS` implementation** and would require explicit approval before use.
- **Estimated storage:**
  - Single checkpoint repo (`0.6B-CustomVoice` incl. tokenizer/configs): **~2.5 GB** (`model.safetensors` ≈ `1.81–1.83 GB`, tokenizer ≈ `682 MB`).
  - Python venv (PyTorch + `torchaudio` + `transformers` + `librosa` + `gradio` + `onnxruntime`): **~2.5–3.5 GB**.
  - Combined footprint (1 checkpoint + venv): **~5.0–6.0 GB**.
- **Recommended inference backend:**
  - Local M4: Official `qwen-tts` via PyTorch `mps` (`torch.bfloat16` / `torch.float16` tested in M1; fallback to `cpu` only if MPS hits op/precision errors).
  - VPS (CPU-only): Expect very slow generation; evaluate Kokoro-82M or remote GPU worker.
- **Known limitations:**
  - Hard-pins `transformers==4.57.3` and `accelerate==1.12.0` (conflict risk).
  - Requires system `sox` binary.
  - `flash-attn` unavailable on macOS; autoregressive multi-codebook decoding can be slow and memory-bandwidth bound even on GPUs, and potentially much slower on MPS due to missing fused kernels or silent CPU fallbacks.
  - Fanless MacBook Air may throttle during long batch generations.
  - Avoid single giant text blocks; segment generation (per `Memo.md` Stage 1) improves stability, timing, and throughput.

---

### 2.2 Qwen3-TTS 1.7B (Higher-Quality TTS Candidate)

- **Official repository:** `https://github.com/QwenLM/Qwen3-TTS` (PyPI: `qwen-tts==0.1.1`)
- **Exact model / checkpoints (Hugging Face):**
  - `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` *(preset speakers + richer emotion/style instruction control)*
  - `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` *(free-form natural-language voice description)*
  - `Qwen/Qwen3-TTS-12Hz-1.7B-Base` *(voice cloning)*
  - Shared tokenizer: `Qwen/Qwen3-TTS-Tokenizer-12Hz` (`682 MB`)
- **Licence:** **Apache 2.0** (code and weights; commercial use permitted).
- **Hardware requirements:**
  - Primarily NVIDIA CUDA GPU (6–12 GB+ VRAM recommended for `bf16` + FlashAttention-2).
  - Peak runtime memory on unified RAM/MPS: ~6–10 GB in `bf16`/`fp16` (risks >12–14 GB if any fallback forces `fp32`).
- **Compatibility with Apple Silicon (M4, 16 GB):**
  - **Tight / Marginal for Official PyTorch MPS.** At inspection time, 15 GB of 16 GB was already in use (6.7 GB wired + 4.0 GB compressed, 2.5 GB swap). Loading a 1.7B model + tokenizer + activations alongside desktop apps **will cause heavy SSD swapping or OOM pressure**.
  - Running with most desktop apps closed is mandatory for any local 1.7B test.
  - Best suited for **external CUDA GPU** if official PyTorch MPS proves too slow or memory-constrained.
- **Estimated storage:**
  - Per checkpoint repo: **~3.9–4.5 GB** (`model.safetensors` ≈ `3.83 GB` + tokenizer/config; note CustomVoice reported ~3.9 GB total download, Base/VoiceDesign similar ~4.5 GB worst-case).
  - If keeping *both* `0.6B-CustomVoice` + `1.7B-CustomVoice`: **~6.5–7.0 GB** weights (plus ~3 GB venv).
- **Recommended inference backend:**
  - Local M4 (evaluation only, strictly solo process): Official `qwen-tts` via PyTorch `mps` (`bf16`/`fp16`).
  - Reliable production / bulk runs: External CUDA GPU (e.g., L4 / RTX 4090 / A10G) with `bf16` + `flash_attention_2`.
- **Known limitations:**
  - Same `transformers==4.57.3`, `sox`, and no-`flash-attn` limitations as 0.6B.
  - Higher RAM/swap risk and noticeably slower autoregressive generation per second of audio on fanless MacBook Air.
  - Cannot run concurrently with Whisper, LLM, browser tabs, or Docker Desktop on 16 GB RAM.

---

### 2.3 Kokoro-82M (Secondary / Lightweight TTS Benchmark)

- **Official repository:** `https://github.com/hexgrad/kokoro` (PyPI: `kokoro>=0.9.4`)
- **Exact model / checkpoint (Hugging Face):**
  - `hexgrad/Kokoro-82M`
  - Weight file: `kokoro-v1_0.pth` (`327 MB`) + voicepack `.pt` files (54 voices across 8+ languages/accents including 20 American English & 8 British English voices).
- **Licence:** **Apache 2.0** (both library and weights; commercial use permitted).
- **Hardware requirements:**
  - Ultra-lightweight: 82M parameters, `<2 GB` VRAM/RAM during inference. Runs effortlessly on modern CPUs (including Hostinger KVM-8 VPS) and Apple Silicon.
- **Compatibility with Apple Silicon (M4, 16 GB):**
  - **Excellent.** Compatible with both PyTorch `mps` (requires `PYTORCH_ENABLE_MPS_FALLBACK=1`) and fast `cpu` inference.
  - Low thermal and RAM footprint — practical even with normal desktop apps open.
  - *Note:* Community `mlx-audio` port also exists for Apple Silicon if even faster inference is ever desired (requires explicit approval; not needed to run reliably on M4).
- **Estimated storage:**
  - Model weights + voicepacks: **~0.5 GB** (`kokoro-v1_0.pth` ≈ `327 MB`, plus selected voice tensors).
  - Isolated Python 3.11 venv (with `torch`, `misaki[en]`, `spacy`, etc.): **~1.5–2.2 GB** (or ~0.5 GB incremental if sharing `torch`).
- **Recommended inference backend:**
  - Local M4: Official `kokoro` (`KPipeline`) with `PYTORCH_ENABLE_MPS_FALLBACK=1` (benchmark `mps` vs `cpu` in M1).
  - Production VPS (CPU-only): Official `kokoro` on CPU (very strong fallback/primary option for cost-effective self-hosting).
- **Known limitations:**
  - **`requires-python = ">=3.10, <3.14"`** — incompatible with Homebrew Python `3.14.6` (solved by using `uv` Python `3.11.16`).
  - Requires system `espeak-ng` for phonemization/OOD fallback.
  - Less granular free-form emotion/style instruction control compared to Qwen3-TTS (`CustomVoice` / `VoiceDesign`).
  - Some ops lack native MPS kernels, so `PYTORCH_ENABLE_MPS_FALLBACK=1` is required to prevent crashes.
  - Cannot perform zero-shot voice cloning out of the box (fixed preset voices, though voice blending is possible).

---

### 2.4 Whisper / faster-whisper (Transcription & Alignment)

- **Official repositories:**
  - `https://github.com/SYSTRAN/faster-whisper` *(recommended)*
  - `https://github.com/openai/whisper` *(reference alternative)*
- **Exact model / checkpoints:**
  - *Already cached locally:* `Systran/faster-whisper-tiny.en` (**74 MB** in `~/.cache/huggingface/hub/`)
  - Recommended for subtitle verification/word alignment: `Systran/faster-whisper-base.en` (~145 MB) or `Systran/faster-whisper-small.en` (~484 MB)
  - Optional high-accuracy: `large-v3-turbo` (~1.6 GB) or `large-v3` (~3.1 GB)
- **Licence:** **MIT License** (`faster-whisper`, `ctranslate2`, and `openai/whisper` weights/code; commercial use permitted).
- **Hardware requirements:**
  - `tiny.en` / `base.en`: `<1–1.2 GB` RAM
  - `small.en`: ~1.0–2.5 GB RAM (`int8` quantized lowers footprint substantially)
  - `large-v3-turbo`: ~2.3–6.0 GB RAM
  - `large-v3`: ~3.9–10.0 GB RAM
- **Compatibility with Apple Silicon (M4, 16 GB):**
  - **Excellent.** `faster-whisper` runs fast on Apple M4 CPU using `compute_type="int8"` via CTranslate2 (`4.8.1` already confirmed working on arm64 in Python 3.14). CTranslate2 also provides an experimental `device="mps"` backend (`float32` typical).
  - `openai/whisper` supports PyTorch `mps` (`tiny`–`medium` fit cleanly; `large-v3` tight).
  - Note: Do **not** keep `large-v3` loaded at the same time as Qwen3-TTS on 16 GB RAM.
- **Estimated storage:**
  - `tiny.en`: **74 MB** *(already cached)*
  - `small.en`: **~484 MB**
  - `large-v3-turbo`: **~1.6 GB**
- **Recommended inference backend:**
  - `faster-whisper` on `cpu` with `compute_type="int8"` (stable, deterministic, low RAM, zero PyTorch dependency, fast enough for 30s audio in seconds on M4). Run as a separate stage **after** TTS model unloads.
- **Known limitations:**
  - CTranslate2 `mps` backend is marked experimental; `device="auto"` may default to `cpu`.
  - Word-level timestamps from Whisper can have slight drift on stylized pauses/music, so `Memo.md`'s script-first alignment + Whisper verification approach is correct.
  - `openai/whisper` requires system `ffmpeg` binary (`faster-whisper` uses PyAV `av`).

---

### 2.5 Wan 2.2 TI2V-5B (Separate M5 Experiment — Reviewed Separately)

- **Official repository:** `https://github.com/Wan-Video/Wan2.2`
- **Exact model / checkpoints (Hugging Face):**
  - `Wan-AI/Wan2.2-TI2V-5B` (native Wan2.2 format)
  - `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Hugging Face `diffusers` `WanPipeline` format)
- **Licence:** **Apache 2.0** (code and weights; commercial use permitted).
- **Component & storage breakdown (raw `.safetensors`):**
  - Diffusion Transformer (DiT, 5B): **~10 GB** (FP16) *(~5 GB if 8-bit quantized)*
  - Text Encoder (UMT5-XXL): **~11 GB** (BF16) *(~3.7 GB if FP8/GGUF quantized)*
  - Wan 2.2 VAE (16×16×4 compression): **~1.4–2.6 GB**
  - **Total weights on disk:** **~20–34.2 GB** (depending on packaging/precision; Diffusers full repo uncompressed ≈ 34.2 GB).
  - **Recommended workspace disk:** **50–100 GB free SSD** (repo, venv, caches, generated video clips).
- **Hardware requirements (VRAM / Compute):**
  - **Standard CUDA minimum:** **24 GB VRAM** (e.g., RTX 4090) with dtype optimization and CPU offloading.
  - **Optimal / no-offload CUDA:** **80 GB VRAM** (A100 / H100).
  - **Community constrained workarounds:** 8–16 GB NVIDIA VRAM *only* via ComfyUI block-swapping + VAE tiling + abundant system RAM (slow, brittle).
  - **Software stack:** Python `3.10`/`3.11`, CUDA `11.8+` (`12.x` preferred), `torch>=2.4.0`, `diffusers>=0.31.0`, `transformers>=4.49.0`, `flash_attn` (CUDA).
- **Compatibility with Apple Silicon (M4, 16 GB):**
  - **NOT Compatible / NOT Practical.**
  - Even quantized community setups (`ComfyUI` MPS or `mlx-video`) report **32 GB unified memory as too tight** for native FP16 execution and recommend **64 GB+ unified memory (M3/M4 Max)** because peak inference memory reaches **30–56 GB** during VAE decoding.
  - On a **16 GB fanless MacBook Air M4**, attempting to load UMT5-XXL + 5B DiT + Wan2.2 VAE will immediately hit severe SSD swap thrashing or OOM crashes, plus extreme thermal throttling and unacceptable multi-minute-to-hour per-clip runtimes.
  - Also **not** suitable for the Hostinger KVM-8 CPU-only VPS.
- **Recommended inference backend:**
  - **M5 Only — External Rented CUDA GPU** (minimum RTX 4090 24 GB / L40S 48 GB / A100 80 GB, **only after Pushp's explicit budget approval**). Run in `experiments/wan-2.2/` completely isolated from the Media Engine.
- **Known limitations:**
  - Very heavy compute/VRAM/storage demand; risk of MPS color-banding bugs on certain PyTorch versions (when run on larger Macs).
  - Output is 720p @ 24 FPS (must be upscaled/cropped/frame-converted to match Media Engine's 1080×1920 @ 30 FPS vertical spec).
  - Do **not** integrate into production until M5 benchmark proves ROI vs programmatic motion graphics.

---

## 3. Cumulative Storage Budget Estimate (Local MacBook Air)

Current free disk space: **`220 GiB` (`235.8 GB` decimal)**

| Component | Est. Disk Footprint | Cumulative | Notes |
|---|---|---|---|
| System tools (`ffmpeg-full`, `sox`, `espeak-ng`) | ~0.3–0.6 GB | ~0.6 GB | Homebrew bottles |
| Core Python env (`.venv-core`: Pillow, NumPy, PyYAML, `faster-whisper`) | ~0.8–1.2 GB | ~1.8 GB | No PyTorch needed in core env |
| `Qwen3-TTS` venv (`.venv-qwen-tts`, incl. PyTorch arm64) | ~2.5–3.5 GB | ~5.3 GB | Includes `gradio`, `librosa`, `onnxruntime` |
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` weights (incl. tokenizer) | ~2.5 GB | ~7.8 GB | Primary local TTS candidate |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` weights *(optional)* | ~3.9–4.5 GB | ~12.3 GB | Download only if testing 1.7B |
| `Kokoro-82M` venv + weights (`kokoro-v1_0.pth` + voices) | ~1.5–2.2 GB | ~14.5 GB | Lower if sharing torch |
| `faster-whisper` (`small.en`; `tiny.en` 74 MB already cached) | ~0.5 GB | ~15.0 GB | Alignment/verification |
| Output assets / renders / temp WAVs (10–20 short videos) | ~2–5 GB | ~20.0 GB | WAV masters + 1080×1920 MP4s |
| **Total Prototype Footprint (excl. Wan 2.2)** | **~15–20 GB** | **~20 GB** | **<10% of free 220 GiB SSD** |
| *Excluded:* `Wan 2.2 TI2V-5B` + CUDA stack | *~50–100 GB* | *—* | **Keep off Mac; run on remote GPU in M5** |

**Storage Conclusion:** Disk space (`220 GiB` free) is **not** a bottleneck for M1–M4. **Unified memory (16 GB)** and **fanless sustained throughput** are the primary local constraints.

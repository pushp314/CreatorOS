# Model Integration & Hardware Compatibility Assessment

**Assessment Date:** 2026-12-28  
**Local Hardware Baseline (Verified in M0):** MacBook Air M4 (`Mac16,13`), 10-core CPU (4P+6E), 10-core GPU (`Metal 4`), **16 GB unified memory** (`15G` used / `2.5G` swap under desktop load; ~10–12 GB max when trimmed), **`220 GiB` free SSD**, fanless chassis.  
**Production VPS (Specs Verified Online):** Hostinger KVM-8 (`8 vCPU`, `32 GB RAM`, `400 GB NVMe`, Ubuntu 24.04 LTS, **no GPU**).

---

## 1. Key Principle: Package Install ≠ Runtime Compatibility

A Python package installing cleanly (`pip`/`uv`) does **not** guarantee usable inference:
- **CUDA-only kernels** (e.g., `flash-attn`) fail or fall back silently on Apple Silicon.
- **Memory headroom** on 16 GB unified RAM includes OS overhead (~4–6 GB), leaving ~10–12 GB ceiling at best — never enough for multi-model residency or 5B video models.
- **Thermals:** The fanless MacBook Air throttles on sustained multi-minute compute.
- **PyTorch MPS status:** `torch` is **not yet installed** anywhere on this machine (confirmed in [environment_report.md](file:///Users/pushp/Desktop/CreatorOS/reports/environment_report.md)); only hardware Metal 4 and `mlx==0.32.0` (`metal_is_available: True`) are verified so far.

---

## 2. Per-Model Integration Assessment (Mac vs KVM-8 VPS vs Remote GPU)

| Model | Local Mac Air M4 (16 GB) | Hostinger KVM-8 (8 vCPU / 32 GB, CPU) | Remote CUDA GPU (RunPod / Modal / Vast) | MoneyPrinterTurbo Integration Path |
|---|---|---|---|---|
| **Kokoro-82M** (`hexgrad/Kokoro-82M`, Apache 2.0, ~327 MB weights) | **Practical & Fast** (`<2 GB` RAM; PyTorch MPS w/ `PYTORCH_ENABLE_MPS_FALLBACK=1` or CPU) | **Practical & Cost-Optimal** (runs well on 8 vCPU CPU, zero GPU cost!) | Unnecessary | **Native config match!** Point `[kokoro] base_url` in MPT at local/container `remsky/Kokoro-FastAPI` (or thin Python 3.11 server) |
| **Qwen3-TTS 0.6B** (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, Apache 2.0, ~2.5 GB) | **Test-First / Likely Practical Solo** (~3.5–5.5 GB RAM in `bf16`/`fp16`; no `flash-attn`; benchmark MPS vs CPU in M1) | Slow on CPU (benchmark before relying on it in prod) | **Fast & Reliable** (even entry L4 / RTX 4090) | Wrap `qwen-tts` in tiny OpenAI-compatible `/v1/audio/speech` server (Python 3.11 isolated `.venv`) → plug into MPT `self_hosted.py` transport |
| **Qwen3-TTS 1.7B** (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, Apache 2.0, ~3.9–4.5 GB) | **Tight / Marginal** (~6–10 GB RAM; risks heavy swap on 16 GB desktop; solo test only after 0.6B) | **Impractical** (too slow on CPU) | **Recommended target** (`L4` 24 GB or `RTX 4090` 24 GB with `bf16` + `flash-attn`) | Same `/v1/audio/speech` HTTP server contract — zero pipeline changes when moving from Mac → remote GPU! |
| **faster-whisper** (`tiny.en` 74 MB cached / `small.en` ~484 MB, MIT) | **Practical & Fast** (`int8` CPU via CTranslate2; `<1–2.5 GB` RAM) | **Practical** (`int8` CPU on 8 vCPU; avoid `large-v3` for speed) | Only for heavy `large-v3` batching | **Built directly into MPT** (`app/services/subtitle.py`); just set `model_size = "small.en"` (or `"base.en"`) |
| **Wan 2.2 TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B`, Apache 2.0, ~20–34 GB weights) | **NOT Compatible** (needs 24–80 GB VRAM CUDA or 64 GB+ unified RAM Mac; OOM/swap crash on 16 GB) | **NOT Compatible** (CPU inference orders of magnitude too slow) | **Required** (`RTX 4090` 24 GB min w/ offload, `A100` 80 GB optimal) | **Outside MPT entirely.** Run headless **ComfyUI** on rented CUDA worker in M5; output MP4 clips feed into CreatorOS `video_project.py` |

---

## 3. Why the OpenAI-Compatible `/v1/audio/speech` Boundary Solves Almost Everything

MoneyPrinterTurbo already defines the HTTP speech contract in [self_hosted.py](file:///Users/pushp/Desktop/CreatorOS/research/MoneyPrinterTurbo/app/providers/tts/self_hosted.py#L116-L218):
```text
POST {base_url}/audio/speech
{ "model": "...", "input": "...", "voice": "...", "response_format": "mp3"|"wav", "speed": 1.0 }
```
This gives CreatorOS **location transparency**:
1. **Dev (M1 on Mac Air):** Run `tts-worker` locally on `http://127.0.0.1:8880/v1` (Kokoro-82M) or `:8881/v1` (Qwen3-TTS 0.6B). Separate process & venv = zero `transformers==4.57.3` dependency clash with MoneyPrinterTurbo!
2. **Prod CPU-only (Hostinger KVM-8):** Run `Kokoro-FastAPI` in Docker right beside CreatorOS (`32 GB` RAM easily holds Kokoro + Whisper `small.en` + FFmpeg + n8n!).
3. **High-quality Voice Burst (Remote GPU):** Point the exact same `base_url` at a Modal/RunPod serverless **Qwen3-TTS 1.7B** endpoint — **zero code changes** in the orchestrator or renderer.
4. **Memory Safety on 16 GB Mac:** Run TTS worker *on demand* and shut down / unload model between stages so Whisper and FFmpeg never compete with PyTorch for unified memory.

---

## 4. Python Dependency Compatibility Check (MPT vs TTS Models)

| Package | MoneyPrinterTurbo `v1.3.14` (`pyproject.toml`) | `qwen-tts==0.1.1` | `kokoro>=0.9.4` | Conflict If Merged? |
|---|---|---|---|---|
| Python | `>=3.11` | `>=3.9` (3.9–3.13) | `>=3.10, <3.14` | **Clean on Python `3.11.16`** |
| `fastapi` | `0.136.3` | transitive via `gradio` | none | **Yes (potential pin clash!)** |
| `transformers` | not installed | **`==4.57.3` (strict!)** | unpinned | **Yes (if adding Wan/new HF)** |
| `pillow` | **`>=13.0.0,<14` override** | transitive | transitive | **Yes (risk with `gradio`/MoviePy)** |
| `av` (PyAV) | **`<19`** (for `faster-whisper`) | none | none | Safe if isolated |
| `torch` | not installed | required | required | Keeping isolated prevents MPT bloat |

**Conclusion:** **Do NOT merge `qwen-tts` or `kokoro` into MoneyPrinterTurbo's Python environment.** Keep them in separate `uv` Python `3.11.16` worker services communicating over HTTP (or subprocess CLI).

# CreatorOS — Verified Hardware & Software Profile (`docs/HARDWARE_PROFILE.md`)

**Verified:** 2027-01-01 (Phase 0 read-only checks + `reports/m1_voice_benchmark.md`)

---

## 1. Host Machine

| Component | Verified Value |
|---|---|
| Model | Apple MacBook Air M4 (`Mac16,13`, fanless passive cooling) |
| CPU | `Apple M4`, `10` logical cores (`4` Performance + `6` Efficiency) |
| Memory | `16 GiB` (`17,179,869,184` B) unified memory (leave `>= 4–5 GiB` for macOS) |
| OS | macOS `27.2.1` (Build `26B131`, `arm64`) |
| Storage | `460 GiB` APFS root volume, **`184 GiB` available** (2027-01-01) |
| GPU / Accel | Apple M4 10-core GPU (`Metal 4`), PyTorch MPS `available=True`, MLX `0.32.5` |
| Video Encode | `ffmpeg-full 9.1_1` (`/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`), `h264_videotoolbox`, `hevc_videotoolbox`, `libx264`, `aac`, `aac_at` |
| Audio Tools | `sox 14.4.2_6`, `espeak-ng 1.52.0`, `loudnorm`, `alimiter`, `sidechaincompress` |

---

## 2. Eco-Cap Resource Governor Profiles (`creatoros/resource_guard.py`)

| Profile | MLX Mem Cap | MLX Cache Cap | CPU Threads | E-Cores Only (`taskpolicy -b`) | Nice | Duty Sleep | Use Case |
|---|---:|---:|---:|---|---:|---:|---|
| **`eco_4gb`** *(R&D default)* | `4.0 GB` | `0.75 GB` | `2` | Yes | `20` | `3.5 s / step` | Safe background runs, MLX LoRA, procedural renders |
| `balanced_6gb` | `6.0 GB` | `1.25 GB` | `3` | Yes | `15` | `1.5 s / 2 steps` | Multitasking interactive Studio runs |
| `fast_8gb` | `8.0 GB` | `1.50 GB` | `6` | No | `5` | `0.3 s / 4 steps` | Solo overnight runs (close heavy tabs first) |

Never raise `memory_limit_gb` above `9.5 GB` (`resource_guard.py` hard guardrail prevents swap thrashing on 16 GB unified memory).

---

## 3. Isolated Python `3.11.16` Environments

| Venv | Key Verified Packages | Missing / Caveat |
|---|---|---|
| `.venv-core` | `numpy 2.4.6`, `PIL 13.0.0`, `soundfile 0.14.0`, `loguru`, `faster-whisper 1.2.1`, `fastapi 0.169.0`, `uvicorn 0.58.0`, `pydantic 2.14.4` | No `cv2`, no `torch` |
| `.venv-mflux` | `numpy 2.4.6`, `cv2 5.1.0`, `PIL 13.0.0`, `torch 2.16.0`, `mlx 0.32.5`, `transformers 5.24.1`, `mflux` | No `loguru`, no `soundfile`, no `scipy`, no `pymunk` |
| `.venv-kokoro` | `kokoro 0.9.4`, `misaki 0.9.4`, `torch 2.16.0`, `transformers 5.27.1`, `en-core-web-sm 3.8.0` | TTS worker only (`tts_worker_kokoro.py`) |
| `.venv-qwen-tts` | `qwen_tts 0.1.1`, `torch 2.16.0` (`mps: True`), `torchaudio 2.11.1`, `transformers 4.57.3`, `soundfile 0.14.0` | No `flash-attn` (uses manual PyTorch path) |

---

## 4. Verified Local Hugging Face Model Cache (`~/.cache/huggingface/hub/`)

| Cached Model | License | Verified Status | Measured M4 Perf |
|---|---|---|---|
| `mflux-community/flux2-klein-4b-mflux-q4` | **Apache-2.0** | Complete | `txt2img ~2.92–2.96 GB` MLX; `edit ~4.05 GB` MLX |
| `mflux-community/flux-1-schnell-mflux-q4` | **Apache-2.0** | Complete | Fast draft stills |
| `mflux-community/anima-turbo-mflux-q4` | **NC ONLY** (CircleStone + NVIDIA) | Complete | **Non-commercial only — DO NOT use for Render Sandbox `COMMERCIAL_SAFE`!** |
| `hexgrad/Kokoro-82M` | **Apache-2.0** | Complete (`af_heart`, `am_michael`, `am_puck`, `bm_george`) | **`1.75s` load, `RTF 0.129` (~7.8× RT)** on MPS (`1.25 GB` RSS) |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | **Apache-2.0** | Complete (`model.safetensors`, `speech_tokenizer/`) | **`7.77s` load, `RTF 0.761` (~1.3× RT)** on MPS `bfloat16` (`1.03 GB` RSS excl. Metal) |
| `depth-anything/Depth-Anything-V2-Small-hf` | **Apache-2.0** | Complete | `4.31s` MPS segmentation (`RS-0016`) |
| `Systran/faster-whisper-small`, `tiny.en` | **MIT** | Complete | CPU `int8` word-level alignment |
| `onnx-community/BiRefNet_lite-ONNX` | Check card before commercial cut | Complete | Lightweight ONNX cutout candidate |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | Complete | Text embedding utility |
| `mlx-community/MuseTalk-1.5-q4` | *N/A* | **INCOMPLETE (`refs/` empty — NO weights)** | Not runnable offline without download |

---

## 5. Practical Local Workload Split

- **Fast & Cool on M4 (CPU + VideoToolbox):** 2D skeletal FK/IK, LBS deformable meshes, Verlet/spring physics, compositing, particles, audio mastering, `h264_videotoolbox` encoding (`~0.24–0.35 GB` RSS, `cool`, `0 MB` swap growth).
- **Moderate on M4 (`eco_4gb` sequential subprocesses):** `Kokoro-82M` TTS (`~5s`), `Qwen3-TTS-0.6B` TTS (`~30s`), `faster-whisper` word alignment, `flux2-klein-4b` q4 single image (`~3–4 GB` MLX; watch swap when running 5+ sequential `edit` calls!).
- **Avoid Locally on 16 GB Air:** Large video diffusion models (`Wan 2.2`, `MiniMax H3`, full-res `LTX` fine-tuning) and unauthorized large downloads.

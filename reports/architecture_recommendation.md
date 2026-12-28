# M0 Architecture Recommendation — CreatorOS Media Engine

**Assessment Date:** 2026-12-28  
**Milestone:** M0 — Environment Assessment  
**Reference:** [Memo.md](file:///Users/pushp/Desktop/CreatorOS/Memo.md)

---

## 1. Is Local Inference Practical on This MacBook Air M4?

**Yes — selectively, with strict sequential execution and memory discipline.**

| Factor | Actual Evidence | Implication |
|---|---|---|
| CPU / GPU | Apple M4 (10-core CPU, 10-core GPU, Metal 4) | Strong single-video compute; FFmpeg rendering, Pillow compositing, Kokoro-82M, and `faster-whisper` (`int8` CPU) will be fast. |
| Unified Memory | 16 GB total (`15G used`, `2.5G swap` under desktop load; ~10–12 GB max when apps closed) | **Hard constraint.** Only **one** neural model process may run at a time; must exit/unload before next stage starts. |
| Thermals | Fanless MacBook Air chassis; currently tested on battery | Short 30s renders and segmented TTS are fine. Multi-minute heavy loops should run on AC power and avoid sustained saturation. |
| Disk Space | `220 GiB` (`235.8 GB`) free APFS SSD | Easily accommodates the entire M1–M4 stack (~15–20 GB). Not big enough/appropriate to justify hosting Wan 2.2 locally alongside dev work. |
| Acceleration | No CUDA; PyTorch not yet installed (MPS runtime unverified); MLX `0.32.0` confirms Metal works | `flash-attn` is unavailable. Official Qwen3-TTS MPS throughput must be benchmarked in M1 before committing to it as default. |

---

## 2. Workload Placement Strategy (Local vs VPS vs External GPU)

| Workload | MacBook Air M4 (Dev / Prototype) | Hostinger KVM-8 VPS (CPU-Only Prod) | External CUDA GPU (Optional / Future) |
|---|---|---|---|
| Project config, segmentation, orchestration | **Local** (negligible RAM/CPU) | **VPS** (ideal) | Not needed |
| **Kokoro-82M** TTS (82M, Apache 2.0) | **Local** (fast, <2 GB RAM) | **VPS** (practical on CPU!) | Not needed |
| **Qwen3-TTS 0.6B** (Apache 2.0) | **Local** (test MPS in M1; run solo) | Benchmark first (CPU likely slow) | Recommended for high-volume batching |
| **Qwen3-TTS 1.7B** (Apache 2.0) | **Test cautiously solo** (close apps; risk swap) | **No** (too slow on CPU) | **Recommended** if 1.7B quality is required |
| **faster-whisper** (`tiny.en`/`small.en`, `int8`) | **Local** (fast on M4 CPU, low RAM) | **VPS** (practical on CPU) | Only if scaling to `large-v3` batches |
| Visual prep (Pillow, graphics, motion, ASS/SRT) | **Local** (very fast) | **VPS** (ideal) | Not needed |
| **FFmpeg** rendering (1080×1920 @ 30 FPS H.264) | **Local** (`libx264` or `h264_videotoolbox`) | **VPS** (`libx264` CPU; fast for 30s) | Not needed |
| **Wan 2.2 TI2V-5B** (M5 experiment) | **DO NOT RUN LOCALLY** (needs 24–80 GB VRAM / 64 GB+ Mac) | **DO NOT RUN** | **Required** (e.g., RTX 4090 24 GB / A100 80 GB — approval required) |

---

## 3. Recommended Media Engine Architecture

Because memory is 16 GB and `qwen-tts==0.1.1` has strict `transformers==4.57.3` pins, **do not import all AI models into one monolithic Python process**.

Use a **stage-based, subprocess-isolated pipeline** with a clean provider interface:

```text
Stage 1: Input & Script Segmentation   [core env — light Python]
         │  writes project.json + segments.json
         ▼
Stage 2: Voice Generation Provider     [subprocess worker: .venv-qwen-tts OR .venv-kokoro OR future remote HTTP GPU worker]
         │  writes audio/segment_NNN.wav + audio/final_voice.wav + tts_metrics.json
         │  (process EXITS → 100% RAM/VRAM reclaimed deterministically!)
         ▼
Stage 3: Subtitle Alignment & Styling  [core env subprocess: faster-whisper int8 CPU]
         │  writes subtitles.srt + subtitles.ass + alignment.json
         │  (process EXITS → RAM reclaimed!)
         ▼
Stage 4: Visual Asset Preparation      [core env: Pillow + programmatic graphics/templates]
         │  writes visuals/scene_NNN.png + timeline.json
         ▼
Stage 5: Audio Mixing & Ducking        [FFmpeg filtergraph: voice + BGM + SFX + loudnorm]
         ▼
Stage 6: FFmpeg Final Render           [ffmpeg-full: libx264/h264_videotoolbox, aac, yuv420p, +faststart, libass burn-in]
         │  writes final.mp4 + thumbnail.jpg + render_metadata.json
         ▼
Stage 7: Automated QA Validation       [ffprobe stream check, loudness/clipping, black-frame detect, duration 27–33s]
```

### Why Subprocess-Isolated Workers Matter Here
1. **Guaranteed memory release:** PyTorch MPS allocator caches can hold onto unified memory inside a long-lived process. Terminating the TTS worker process guarantees macOS reclaims 100% of model RAM before Whisper or FFmpeg runs.
2. **Zero dependency conflicts:** `.venv-qwen-tts` (`transformers==4.57.3`), `.venv-kokoro` (`<3.14`, `misaki[en]`), and `.venv-core` (`pillow`, `numpy`, `faster-whisper`) stay cleanly decoupled.
3. **Seamless CreatorOS & Remote GPU readiness:** Swapping the local TTS subprocess for an HTTP client calling a rented CUDA worker (or an MLX worker if Pushp later approves one) requires **zero changes** to Stages 1, 3–7 — fulfilling `Memo.md` Section 2 ("Prepare an independent GPU-worker interface") and Section 11.
4. **No silent model substitutions:** Each worker explicitly declares its provider name, repo, checkpoint hash/revision, licence, device, precision, and package versions in `render_metadata.json`.

### Key Hardware-Specific Design Decisions
- **Segmented WAV generation:** Generate one WAV per script segment (matching `Memo.md` Stage 1 & 2) with consistent sample rate (normalize to 24 kHz or 48 kHz mono/stereo master, `loudnorm` target e.g. `-14 LUFS` for YouTube Shorts) and small crossfades/natural pauses.
- **Explicit binary configuration:** Resolve `ffmpeg-full` path (`/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`) via config rather than assuming `PATH` has `libass`/`drawtext`.
- **Two encoding profiles:**
  - Local dev/preview: `h264_videotoolbox` (hardware accelerated) *or* `libx264` (`veryfast`).
  - Final reproducible export (local & Linux VPS): `libx264`, `-pix_fmt yuv420p`, `-movflags +faststart`, `aac` audio — ensures byte-level feature parity between macOS and Ubuntu 24.04 VPS.
- **AC Power & Memory Gate:** Add a lightweight pre-flight check (`psutil` / `vm_stat` / `df`) before model loading to warn/abort if free RAM or disk falls below configured thresholds (respecting `Memo.md` Rules 8 & 9).

---

## 4. Fallback & Decision Tree (For M1 Results)

Because MPS performance for official `qwen-tts` has not yet been measured:

1. **If Qwen3-TTS 0.6B runs reliably and acceptably fast on M4 MPS:** Use it as the default prototype TTS; keep Kokoro-82M as the benchmarked lightweight fallback.
2. **If official Qwen3-TTS 0.6B is too slow on PyTorch MPS (e.g., excessive CPU fallback):** Present benchmark numbers to Pushp with three explicit options (no silent switching):
   - *Option A:* Approve evaluating an Apple Silicon **MLX port** of Qwen3-TTS (keeps Qwen3-TTS weights, Apache 2.0, faster native Metal path).
   - *Option B:* Approve using **Kokoro-82M** (Apache 2.0, already approved as secondary benchmark) as the local/VPS default for M1–M4 while reserving Qwen3-TTS for a future CUDA GPU worker.
   - *Option C:* Approve an on-demand **external CUDA GPU worker** for Qwen3-TTS 0.6B / 1.7B.
3. **Qwen3-TTS 1.7B:** Test only after 0.6B passes and with heavy desktop apps closed; do not make it the local 16 GB default unless peak RAM & latency prove comfortable.
4. **Wan 2.2 TI2V-5B:** Strictly deferred to **M5** on an approved external CUDA GPU (`24 GB+` VRAM minimum).

---

## 5. Proposed Execution Sequence (M0 → M1 → M6)

| Step | Milestone | Action | Gate / Approval |
|---|---|---|---|
| 1 | **M0 (Done)** | Deliver 4 read-only assessment reports | **STOP — Await Pushp's explicit approval** |
| 2 | M1.1 | Install Homebrew `sox`, `espeak-ng`, `ffmpeg-full` & verify encoders/filters | Approval required (system install) |
| 3 | M1.2 | Create `.venv-qwen-tts` (Python `3.11.16` via `uv`), install `torch`/`torchaudio`, verify MPS smoke test | Approval required |
| 4 | M1.3 | Install `qwen-tts==0.1.1` (dry-run checked, lockfile saved) | Included in M1 approval |
| 5 | M1.4 | Download `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (~2.5 GB), benchmark Technical Presenter sample (RAM, RTF, quality) | Approval required (model download) |
| 6 | M1.5 | Create `.venv-kokoro` (Python `3.11.16`), download `hexgrad/Kokoro-82M` (~0.5 GB), benchmark same script | Approval required |
| 7 | M1.6 | *(Optional)* Benchmark `Qwen3-TTS-12Hz-1.7B-CustomVoice` (~3.9 GB) solo with apps closed | Separate go/no-go after 0.6B |
| 8 | M2–M4 | Visuals, `faster-whisper` alignment, `ffmpeg-full` render, QA on first 30s vertical MP4 | Milestone-by-milestone approval |
| 9 | M5 | Wan 2.2 TI2V-5B benchmark in `experiments/wan-2.2/` on rented CUDA GPU | Explicit budget approval required |
| 10 | M6 | FastAPI wrapper, Docker packaging, Hostinger KVM-8 readiness | After M4 passes QA |

---

## 6. Open Decisions Needed From Pushp Before M1

1. **Approve system installs:** `brew install sox espeak-ng ffmpeg-full`?
2. **Approve isolated `uv` Python `3.11.16` environments:** Separate `.venv-qwen-tts`, `.venv-kokoro`, and `.venv-core` (recommended) vs single shared `.venv`?
3. **Approve initial weight downloads:** `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (~2.5 GB) and `hexgrad/Kokoro-82M` (~0.5 GB) only for M1 (holding off on 1.7B until 0.6B metrics are reviewed)?
4. **Confirm pre-approved fallback policy:** If official PyTorch MPS for Qwen3-TTS 0.6B proves excessively slow, should M1 test the MLX port of Qwen3-TTS as an additional benchmark option?

**Status: M0 complete. Waiting for Pushp's explicit approval before proceeding to M1.**

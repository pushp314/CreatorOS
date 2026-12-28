# M1 Voice Generation & Environment Setup Report

**Date:** 2026-12-28  
**Milestone:** M1 — System Tooling, Isolated Python 3.11 Environments, PyTorch MPS Check, and Voice Generation Benchmark  
**Hardware:** MacBook Air M4 (`Mac16,13`), 10-core CPU / 10-core GPU (`Metal 4`), 16 GB Unified Memory, macOS `27.2.1` (`arm64`)  
**Benchmark Script:** [m1_script.txt](file:///Users/pushp/Desktop/CreatorOS/benchmarks/m1_script.txt) (4 segments, Technical Presenter cybersecurity narration)

---

## 1. Installed System Tools & Verified Capabilities

Installed via Homebrew (`HOMEBREW_NO_AUTO_UPDATE=1 brew install sox espeak-ng ffmpeg-full`):
- **`ffmpeg-full 9.1_1`** (keg-only at `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg` and `ffprobe`)
  - **Encoders verified:** `libx264`, `libx264rgb`, `h264_videotoolbox`, `aac`, `aac_at`, `libopus`
  - **Filters verified:** `ass`, `subtitles`, `drawtext`, `zoompan`, `sidechaincompress`, `loudnorm`, `acrossfade`, `blackdetect`
- **`sox 14.4.2_6`**
- **`espeak-ng 1.52.0`** (`/opt/homebrew/Cellar/espeak-ng/1.52.0/share/espeak-ng-data`)

---

## 2. Isolated Python `3.11.16` Environments & Lockfiles

All three environments use `/Users/pushp/.local/bin/python3.11` (`cpython-3.11.16-macos-aarch64-none`) managed by `uv`. Homebrew Python `3.14.6` and system Python `3.9.6` were **not** modified.

| Environment | Size | Lockfile | Key Verified Versions |
|---|---|---|---|
| `.venv-core` | `224M` | [requirements-core.lock](file:///Users/pushp/Desktop/CreatorOS/requirements-core.lock) | `faster-whisper==1.2.1`, `ctranslate2==4.9.5`, `av==18.1.1`, `pillow==13.0.0`, `numpy==2.4.6`, `fastapi==0.169.0`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `soundfile==0.14.0`, `huggingface-hub==2.8.0` |
| `.venv-kokoro` | `943M` | [requirements-kokoro.lock](file:///Users/pushp/Desktop/CreatorOS/requirements-kokoro.lock) | `kokoro==0.9.4`, `misaki==0.9.4`, `en-core-web-sm==3.8.0`, `torch==2.16.0`, `transformers==5.27.1`, `huggingface-hub==2.8.0`, `tokenizers==0.23.3` *(removed unused `spacy-curated-transformers` — see §4)* |
| `.venv-qwen-tts` | `1.3G` | [requirements-qwen-tts.lock](file:///Users/pushp/Desktop/CreatorOS/requirements-qwen-tts.lock) | `qwen-tts==0.1.1`, `transformers==4.57.3`, `accelerate==1.12.0`, `huggingface-hub==0.36.2`, `tokenizers==0.22.2`, `torch==2.16.0`, `torchaudio==2.11.1`, `sox==1.5.0`, `soundfile==0.14.0`, `pillow==12.3.0`, `gradio==6.17.3` |

**PyTorch MPS Verification (Actual Runtime Output):**
```text
torch: 2.16.0 torchaudio: 2.11.1
mps_built: True mps_avail: True
MPS matmul smoke test: OK, shape= (512, 512)
```

**Total Disk Consumed (Venvs + Brew + Downloaded Models):** ~`8 GiB` delta; **`212 GiB` free** remaining on SSD.

---

## 3. Actual Voice Benchmark Results (Same 4-Segment Script)

All runs executed **sequentially** (one model loaded per process, exited before next run).

| Model | Licence | Device / Dtype | Voice | Load Time | Audio Dur | Gen Time | Overall RTF | Segs 2–4 RTF | Peak Amp | Clipped? | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`hexgrad/Kokoro-82M`** | Apache 2.0 | **`mps`** (`MPS_FALLBACK=1`) | `am_michael` | **`1.75 s`** | `36.70 s` | **`4.72 s`** | **`0.129`** *(~7.8× RT)* | `0.065–0.078` | `0.5199` | No | `1,248.7 MB` |
| **`hexgrad/Kokoro-82M`** | Apache 2.0 | **`cpu`** | `am_michael` | **`1.52 s`** | `36.70 s` | **`6.26 s`** | **`0.171`** *(~5.9× RT)* | `0.099–0.119` | `0.5237` | No | `2,139.8 MB` |
| **`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`** | Apache 2.0 | **`mps`** / `bfloat16` | `ryan` *(warm)* | **`7.77 s`** | `37.79 s` | **`28.76 s`** | **`0.761`** *(~1.3× RT)* | `0.759–0.762` | `0.5820` | No | `1,030.7 MB` *(excl. Metal)* |
| **`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`** | Apache 2.0 | **`mps`** / `bfloat16` | `aiden` *(cold w/ 2.49 GB dl)* | `406.37 s` | `32.91 s` | `30.06 s` | `0.913` | `0.766–0.929` | `0.9297` | No | `811.7 MB` *(excl. Metal)* |

*Note on Qwen3-TTS:* Supported preset speakers returned by the checkpoint are lowercase: `['aiden', 'dylan', 'eric', 'ono_anna', 'ryan', 'serena', 'sohee', 'uncle_fu', 'vivian']`.

### `ffprobe` Validation of Generated Masters
```text
output/m1_benchmark/kokoro/kokoro_mps_full.wav         -> pcm_s16le, 24000 Hz, 1 ch, 36.700000s, 1761644 bytes, 384009 bps
output/m1_benchmark/kokoro/kokoro_cpu_full.wav         -> pcm_s16le, 24000 Hz, 1 ch, 36.700000s, 1761644 bytes, 384009 bps
output/m1_benchmark/qwen3_0.6b/qwen3_mps_bfloat16_full.wav -> pcm_s16le, 24000 Hz, 1 ch, 37.790000s, 1813964 bytes, 384009 bps
```
Raw JSON metrics:
- [kokoro_mps.json](file:///Users/pushp/Desktop/CreatorOS/output/m1_benchmark/kokoro_mps.json)
- [kokoro_cpu.json](file:///Users/pushp/Desktop/CreatorOS/output/m1_benchmark/kokoro_cpu.json)
- [qwen3_0.6b_mps_bf16_warm.json](file:///Users/pushp/Desktop/CreatorOS/output/m1_benchmark/qwen3_0.6b_mps_bf16_warm.json)

---

## 4. Real Issues Caught & Resolved During M1

1. **Confirmed venv isolation necessity:** `.venv-qwen-tts` pinned `transformers==4.57.3` + `huggingface-hub==0.36.2` + `pillow==12.3.0`, whereas `.venv-kokoro` resolved `transformers==5.27.1` + `huggingface-hub==2.8.0` and `.venv-core` resolved `pillow==13.0.0`. A single venv would have failed immediately.
2. **spaCy auto-download inside non-activated `uv` venv:** `misaki` failed trying to invoke `uv`/pip without `VIRTUAL_ENV`. Resolved permanently by installing `en-core-web-sm==3.8.0` directly into `.venv-kokoro`.
3. **`torch==2.16.0` removed `torch.jit.script`:** `spacy-curated-transformers` (an unused entry point pulled in by spaCy) crashed on `@torch.jit.script`. Verified neither `kokoro` nor `misaki` uses `torch.jit.script`, uninstalled `spacy-curated-transformers`, `curated-transformers`, and `curated-tokenizers`, and re-locked `requirements-kokoro.lock`.
4. **Qwen3-TTS lowercase speaker IDs:** Passing `"Ryan"` silently fell back to `"aiden"`; passing `"ryan"` selected Ryan properly. Our voice-profile mapper must normalize/validate speaker IDs explicitly against `get_supported_speakers()`.
5. **`flash-attn` warning on macOS:** Expected (CUDA-only); manual PyTorch/MPS path still achieved **faster-than-real-time RTF `0.761`**.

---

## 5. Engineering Recommendation From M1 Data

- **Both approved open-weight Apache 2.0 models work excellently locally on your MacBook Air M4 (16 GB) at ₹0 cost!**
- **Kokoro-82M (`mps` or `cpu`):** Ultra-fast (`~4.7s` for `36.7s` of audio, `1.75s` load) and ideal for rapid iteration, drafts, **and Hostinger KVM-8 CPU-only production**.
- **Qwen3-TTS 0.6B (`mps`, `bfloat16`):** **Faster than real time (`28.8s` for `37.8s` of audio, `7.8s` warm load)** with expressive natural-language instruction control (`instruct`) for Technical Presenter / Storyteller / Professional Presenter profiles!
- **Next decision (human listening check):** Please listen to:
  - [kokoro_mps_full.wav](file:///Users/pushp/Desktop/CreatorOS/output/m1_benchmark/kokoro/kokoro_mps_full.wav) (`am_michael`)
  - [qwen3_mps_bfloat16_full.wav](file:///Users/pushp/Desktop/CreatorOS/output/m1_benchmark/qwen3_0.6b/qwen3_mps_bfloat16_full.wav) (`ryan`, instructed Technical Presenter)
- **Next milestone (Step 2 / M2–M3):** Build the thin CreatorOS orchestrator reusing MIT modules from `research/MoneyPrinterTurbo/` (`video_project.py`, `subtitle.py`, `self_hosted.py` HTTP pattern) + `.ass` animated captions + `sidechaincompress` ducking + `loudnorm` + `thumbnail.jpg` to render **Video #1 (complete 30–45s vertical MP4)**.

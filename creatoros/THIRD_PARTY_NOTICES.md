# Third-Party Notices

CreatorOS source code is licensed under the MIT License (`Copyright (c) 2026 Pushp`).
External tools, architecture patterns, and AI model weights retain their own licenses:

## Architecture Patterns Adapted
- **MoneyPrinterTurbo** (`v1.3.14`, commit `9899162`) — MIT License (`Copyright (c) 2024 Harry`)
  - Repository: https://github.com/harry0703/MoneyPrinterTurbo
  - Adapted patterns: SHA-256 content-addressed stage caching, lazy `faster-whisper` loading, and BT.709 color-matrix/tag FFmpeg filter patterns.
  - Intentionally excluded: `edge-tts` / `azure-tts-v1`, unverified bundled songs/fonts, and paid sponsor APIs.

## Local AI Models (Downloaded Separately — Not Included in This Repo)
| Model | Source | License | Commercial Use |
|---|---|---|---|
| **FLUX.2 [klein] 4B q4** | `mflux-community/flux2-klein-4b-mflux-q4` | Apache 2.0 | Allowed |
| **FLUX.1 Schnell q4** | `mflux-community/flux-1-schnell-mflux-q4` | Apache 2.0 | Allowed |
| **Anima-Turbo q4** | `mflux-community/anima-turbo-mflux-q4` | CircleStone Labs Non-Commercial + NVIDIA Open Model | **Non-commercial only** |
| **Kokoro-82M** | `hexgrad/Kokoro-82M` | Apache 2.0 | Allowed |
| **Faster-Whisper tiny.en** | `Systran/faster-whisper-tiny.en` | MIT | Allowed |
| **Depth-Anything-V2-Small** | `depth-anything/Depth-Anything-V2-Small-hf` | Apache 2.0 | Allowed |
| **Qwen3-TTS 0.6B** *(optional)* | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | Apache 2.0 | Allowed |

## Open-Source Libraries & Services
- **mflux / MLX** — MIT License (Apple Silicon local diffusion inference)
- **FFmpeg (`ffmpeg-full`)** — LGPL/GPL (Homebrew binary installed by user, not bundled)
- **Openverse API & Wikimedia Commons API** — Used strictly for `CC0` / `PDM` / `CC-BY` reference image search with automatic sidecar attribution metadata.

# CreatorOS vs MoneyPrinterTurbo — Capability Gap Analysis

**Assessment Date:** 2026-12-28  
**Baseline Spec:** [Memo.md](file:///Users/pushp/Desktop/CreatorOS/Memo.md)  
**Compared Repo:** `MoneyPrinterTurbo v1.3.14` (`9899162`)

---

## 1. Classification Legend
- **Already Implemented (Direct Reuse):** Works out of the box with config only.
- **Partially Implemented (Modify / Extend):** Foundation exists; needs targeted customization or wrapper.
- **Not Implemented (Build New / External):** Missing from MoneyPrinterTurbo and must be built or integrated separately.

---

## 2. Capability Comparison Matrix

| CreatorOS Requirement (`Memo.md`) | Status | MoneyPrinterTurbo Evidence | Gap / Action Needed |
|---|---|---|---|
| **Structured JSON config / input API** | **Already Implemented** | `app/models/schema.py` (`TaskVideoRequest`, `VideoParams`), `POST /api/v1/videos`, `cli.py` | Thin adapter to map CreatorOS `project.json` schema → MPT request |
| **Vertical 1080×1920 @ 30 FPS H.264/AAC MP4** | **Already Implemented** | `app/services/video.py` (`fps=30`, `aac 192k`, `libx264`/`h264_videotoolbox`, BT.709 tags) & `video_project.py` (`yuv420p`, `+faststart`) | Configure explicit portrait `1080×1920` output |
| **Faster-Whisper transcription & word timestamps** | **Already Implemented** | `app/services/subtitle.py` (`faster-whisper`, `int8` CPU, `vad_filter=True`, `word_timestamps=True`, `initial_prompt`) | Reuse directly (`model_size="small.en"` or `"base.en"` instead of default `"large-v3"` on 16 GB Mac) |
| **Kokoro-82M TTS integration** | **Partially Implemented** | `app/providers/tts/self_hosted.py:267` (`kokoro_tts` OpenAI-compatible HTTP client) | **Does not bundle weights/server.** Run lightweight Kokoro HTTP server (or `remsky/Kokoro-FastAPI`) and point `[kokoro] base_url` at it |
| **Qwen3-TTS 0.6B / 1.7B integration** | **Not Implemented** (Easy Bridge) | Zero `qwen-tts` references in `app/` | Expose Qwen3-TTS behind an OpenAI-compatible `/v1/audio/speech` microservice → reuse `self_hosted.py` pattern (or add one `TTSProviderSpec` entry) |
| **Voice profiles (Tech Presenter, Storyteller, Professional)** | **Partially Implemented** | Single voice ID + `voice_rate` / `voice_volume` per task | Add preset mapping table in CreatorOS (`profile_id → provider, voice_id, instruct, rate`) |
| **Segmented audio generation (per-scene WAV masters)** | **Partially Implemented** | MPT generates a single voice track per task; `video_project.py` supports per-scene pre-prepared WAVs! | **Key gap:** Generate per-segment WAV masters in CreatorOS / TTS worker, then feed into `video_project.py` |
| **Audio clipping check, normalization (`loudnorm`), silence/transition control** | **Not Implemented** | Fixed `volume=` + `amix` / `CompositeAudioClip` only; no `loudnorm` | Add FFmpeg `loudnorm=I=-14:TP=-1.5:LRA=11` + `ebur128` QA check |
| **BGM audio ducking during speech** | **Not Implemented** | No `sidechaincompress` or envelope ducking in `app/` | Add FFmpeg `sidechaincompress` filter (or gain envelope) in final mix stage |
| **Commercial-safe bundled music & fonts** | **Partially Implemented (Risk!)** | `resource/songs/` (unlicensed YouTube music warning in `README-en.md:662`); `MicrosoftYaHei`/`STHeiti` fonts lack licenses | **Strip/ignore `resource/songs/` and uncleared fonts**; supply only OFL/Apache fonts (e.g., Inter, Noto) & licensed audio |
| **Subtitle SRT output** | **Already Implemented** | `app/utils/subtitle_writer.py`, `app/services/subtitle.py` | Reuse directly |
| **Subtitle ASS output & keyword/active-word highlighting** | **Not Implemented** | Only `.srt` + MoviePy `TextClip`/`SubtitlesClip` (`sentence` / `word_by_word` + `pop_spring`) | Build small SRT/word-JSON → `.ass` generator + burn via `ffmpeg-full` `libass` |
| **Automated programmatic editing (zoom/pan, diagrams, brand templates)** | **Partially Implemented** | `video_effects.py`, image motion, transitions in `video.py`; cover/crop in `video_project.py` | Sufficient for basic Shorts; add **Pillow diagram generator** (M2) or **Remotion** (post-M4) for polished educational graphics |
| **Voice ↔ scene timeline synchronization** | **Partially Implemented** | MPT concatenates stock clips randomly to match total audio length; `video_project.py` syncs exact audio duration *per scene*! | Use `video_project.py` scene model so visual `scene_NNN` strictly matches `segment_NNN.wav` duration |
| **Character consistency (multi-scene)** | **Not Implemented** | Stock/clip-based architecture has zero character ID / reference-image / LoRA / seed state | **Genuinely new work** (belongs in M5+ ComfyUI/Wan 2.2/image-gen workflow, not MPT) |
| **Wan 2.2 TI2V-5B / S2V video generation** | **Not Implemented** | Zero Wan references in `app/` | Build isolated **M5 remote GPU worker** (ComfyUI headless API or Diffusers) |
| **Project persistence & selective scene regeneration** | **Already Implemented** (Opt-In!) | `app/services/video_project.py`: SHA-256 asset snapshots, `revisions/`, `status.json`, `cancel.json`, dependency DAG | Reuse `video_project.py` directly! Extend manifest for `subtitles.ass`, `thumbnail.jpg`, `script.txt`, `render_metadata.json` |
| **Thumbnail generation (`thumbnail.jpg`)** | **Not Implemented** | No thumbnail generator in `app/` | Trivial FFmpeg frame extraction + Pillow overlay (~30 lines) |
| **Automated QA validation (black frames, sync, clipping, duration 27–33s)** | **Not Implemented** | `tts_audio.py` checks audio decode/duration only | Build lightweight `ffprobe` + `blackdetect` + `ebur128` QA verifier |
| **Async job queue, Redis state, auth, HTTP streaming** | **Already Implemented** | `RedisTaskManager`, `InMemoryTaskManager`, `verify_token`, `GET/HEAD /stream` | Reuse directly when running MPT as a service |
| **Automated test suite** | **Already Implemented** | 356 `test_*.py` files, CI branch coverage >=70% | Huge quality signal; run targeted tests for reused modules |

---

## 3. Summary of Effort Saved vs Genuinely New Development

- **Reuse directly (~50%):** FastAPI API/queue/auth/streaming, `faster-whisper` subtitle engine, OpenAI-compatible HTTP TTS client pattern, `video_project.py` content-addressed FFmpeg engine, `h264_videotoolbox` / BT.709 encoding helpers, Pexels/Pixabay/local material providers, atomic file persistence & path-security utilities.
- **Modify / Wrap lightly (~25%):** Per-segment WAV generation calling Qwen3-TTS/Kokoro HTTP endpoints, voice-profile preset mapper, SRT→ASS converter with keyword highlight, commercial-safe font/BGM replacement, `render_metadata.json` schema adapter.
- **Build genuinely new (~25%):**
  1. Thin OpenAI-compatible `/v1/audio/speech` server for **Qwen3-TTS** (and **Kokoro** if not using `Kokoro-FastAPI`).
  2. **Audio mastering & ducking** (`sidechaincompress` + `loudnorm`).
  3. **Automated QA suite** (`ffprobe`, `blackdetect`, `ebur128`, 27–33s window check, `thumbnail.jpg`).
  4. **Programmatic educational visual generator** (diagrams/typography scenes, later Remotion optional).
  5. **M5 Remote GPU Worker** (Wan 2.2 + character consistency via ComfyUI API).

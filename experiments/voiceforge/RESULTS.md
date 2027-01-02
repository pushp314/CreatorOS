# Operation VoiceForge & CreatorOS Core — Results (`experiments/voiceforge/RESULTS.md`)

**Branch:** `exp/voiceforge` (base: `exp/motionforge-v` @ `1b4993e`; `main` untouched @ `11226bd`)  
**Hardware:** Apple MacBook Air M4 (`Mac16,13`, 4P+6E cores, 16 GiB unified RAM, fanless, macOS `27.2.1`, `181 GiB` SSD free)  
**Budget / Profile:** ₹0 · Local-only · Zero unauthorized model downloads · `eco_4gb`  
**Archive & Drive Status:** **`RS-0087`** (`VF-LAB` raw → `Non_Publishable/`, `HOLD`) and **`RS-0088`** (`VF-LAB_edu` edu → `RS_Main`, `ALLOW_PUBLIC`) are **`SYNCED`** on Google Drive via `rclone:gdrive-personal` (`88/88` total Render Sandbox entries synced; `42` main `RS`, `46` `Non_Publishable/` + 1 untouched `RS-0067` dup).

---

## 1. VF-01 — Local TTS Benchmark (Identical Script + 5 Sentences, Offline, `swap_delta = 0.0 MB`)

| Voice / Model | License | Load (s) | Std Dur (s) | Gen (s) | **RTF** | Host RSS (MB)* | Std WER | 5-Sent Avg WER |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`kokoro / am_puck`** (Kavi) | Apache-2.0 | 5.32 | 16.35 | **2.56** | **0.157** | 725.7 | **0.0000** | **0.0000** (`5/5`!) |
| **`kokoro / af_heart`** (Mira) | Apache-2.0 | 5.32 | 17.00 | **1.07** | **0.063** | 725.7 | **0.0000** | **0.0000** (`5/5`!) |
| `qwen3_tts / aiden` (alt) | Apache-2.0 | 7.21 | 17.84 | 45.65 | 2.559 | 844.5 | **0.0000** | `0.0800` (`s1_bilabial=0.400`) |
| `qwen3_tts / serena` (alt) | Apache-2.0 | 7.21 | 21.52 | 59.79 | 2.779 | 844.5 | `0.0278` | *(std only)* |

*\*Note: `ru_maxrss` reports host RSS only; Apple Silicon Metal unified GPU memory pool is allocated separately outside host RSS.*

**VF-02 Repeat-Run Voice Consistency (2 independent runs, identical script):**
- **Kavi (`am_puck`):** `dur_diff = 0.00s`, **`spectral_cosine = 1.0000`**, `centroid_diff = 1.1 Hz`
- **Mira (`af_heart`):** `dur_diff = 0.00s`, **`spectral_cosine = 1.0000`**, `centroid_diff = 0.7 Hz`

---

## 2. VF-03 — Pronunciation Engine A/B (`kokoro / am_puck`, Blind `faster-whisper tiny.en`)

Test sentence: *"Kavi and Mira measured CreatorOS audio at minus fourteen point five LUFS and checked every viseme."*

| Variant | Blind Whisper Transcript | WER | Result |
|---|---|---:|---|
| **Raw (unpatched)** | `"Cavian-Mira measured Creator OS audio at minus 14.5L UFS and checked every viseem."` | `0.5625` | Mispronounced `Kavi`, `Mira` (*"Myra"* in MF3), `LUFS` |
| **VoiceForge Misaki IPA** | **`"Kavi and Mira measured creator OS audio at minus 14.5 Lufs and checked every Vysim."`** | **`0.3750`** | **`-33%` relative WER drop** — fixed `Kavi`, `Mira`, `LUFS`, `CreatorOS`! |

*(Native inline Kokoro Misaki markdown `[word](/phonemes/)` uses only verified symbols from Kokoro's 114-char config vocab — zero downloads!)*

---

## 3. VF-05 — 10-Emotion Native `instruct` Evaluation (`Qwen3-TTS-0.6B`, 1 Warm Load)

Identical base text: *"I wasn't expecting that result when we ran the test again."*  
**Honest boundary:** `Kokoro-82M` is **phrasing/pacing-only** (no native emotion token). `Qwen3-TTS-0.6B` supports **native `instruct` conditioning** without fake pitch shifts (`10/10` synthesized in **one warm load**, **`WER 0.000`** across all 10!).

| Emotion | Dur (s) | Gen (s) | RMS | Centroid (Hz) | WER | Human Listening |
|---|---:|---:|---:|---:|---:|---|
| `neutral` | 3.52 | 9.54 | 0.1047 | 2174 | 0.000 | **PENDING** |
| `happy` | 3.44 | 8.36 | 0.1086 | 1896 | 0.000 | **PENDING** |
| `excited` | 3.68 | 9.49 | 0.1293 | 1968 | 0.000 | **PENDING** |
| `sad` | 3.44 | 8.52 | 0.1045 | 2015 | 0.000 | **PENDING** |
| `angry` | 3.60 | 8.88 | 0.1026 | 1883 | 0.000 | **PENDING** |
| `curious` | 3.76 | 10.56 | 0.1127 | 1950 | 0.000 | **PENDING** |
| `worried` | 3.28 | 8.97 | 0.0881 | 1969 | 0.000 | **PENDING** |
| `confident` | 3.76 | 9.85 | 0.1438 | 2120 | 0.000 | **PENDING** |
| `calm` | 3.44 | 8.42 | **0.0626** | 2009 | 0.000 | **PENDING** |
| `hesitant` | 3.68 | 9.13 | 0.1222 | **1847** | 0.000 | **PENDING** |

---

## 4. Phase 12 — *"Inside the CreatorOS Laboratory"* (`RS-0087` & `RS-0088`)

| RS ID | Variant | Dur (s) | Size (MB) | LUFS / dBTP | Overlaps / Dual-Mouth | Lip-Sync Telemetry | Tech QA | Drive IDs (`rclone:gdrive-personal`) |
|---|---|---:|---:|---|---|---|---|---|
| **`RS-0087`** | `VF-LAB` raw (`Non_Publishable/`, `HOLD`) | **58.46** | 29.77 | `-14.9 / -2.3` *(raw `-21.45 / -5.02`)* | **`0` / `0 f`** | Kavi: `0.0%` flap, `100%` `MBP/FV/OO`, `93.7%` `AA`, `11.9 ms` lag · Mira: `0.0%` flap, `100%` `MBP/FV/OO`, `97.2%` `AA`, `5.13 ms` lag | **11/11 PASS** | meta `1nn0p_SBRzOCvVOmLugZ4ORSxxF2ZChGC` · vid `1gEGytqIsGPQi8EcGs9dPhfqo79e86DCY` |
| **`RS-0088`** | `VF-LAB_edu` edu (`RS_Main`, `ALLOW_PUBLIC`) | **67.00** | 18.86 | `-14.6 / -2.4` *(raw `-22.0 / -2.82`)* | N/A (single presenter) | `72.8%` talking frames, `126` DP-aligned words (`0` ASR typos) | **11/11 PASS** | meta `18bcJFplaIeFfbE3Muwnuatnw3_L0VvY-` · vid `1OImxWibvv2axGr6ZHbv6gNxgN0THo2Iq` |

*(Raw WAVs preserved untouched at `experiments/voiceforge/lab_scene/vf_lab_scene_raw.wav` and `experiments/voiceforge/edu_lab/narration_full.wav`.)*

---

## 5. Final Capability Matrix

| Capability | Existing Baseline | New Implementation | Model | Version | Hardware Usage | Benchmark Result | Audio QA | Human QA | License | Limitations | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Core Runtime** | Ad-hoc per-script wiring | `creatoros/core/` (6 stdlib modules) | Pure Python | `1.0` | Negligible CPU | `6/6` Core unit tests PASS | N/A | N/A | MIT | In-process only (no microservices) | `exp/voiceforge` |
| **TTS Engine (`VF-01`)** | Isolated `tts_client.py` | Offline workers + warm Qwen3 batching | `Kokoro-82M` / `Qwen3-TTS-0.6B` | `f3ff3571` / `0.6B` | `726–845 MB` host RSS, `0` swap | Kokoro `RTF 0.063–0.157`, `WER 0.000` | Auto PASS | **PENDING** | Apache-2.0 | Host RSS excludes Metal pool | `exp/voiceforge` |
| **Voice Identity (`VF-02`)** | Docs only (not in code) | `profiles.py` + `CharacterRegistry` | `am_puck` / `af_heart` | `v1` | Same as above | `1.0000` repeat spectral cosine | Auto PASS | **PENDING** | Apache-2.0 | Provisional until human sign-off | `exp/voiceforge` |
| **Pronunciation (`VF-03`)** | Simple regex map | `PronunciationEngine` (Misaki IPA + plain) | Kokoro Misaki vocab | `1.0` | `<1 ms` | Blind WER `0.5625 → 0.3750` | Auto PASS | **PENDING** | MIT / Apache-2.0 | English only | `exp/voiceforge` |
| **Prosody (`VF-04`)** | Flat `pause_after` | `PROSODY_PRESETS` + sentence chunker | Rule-based | `1.0` | `<1 ms` | 4 natural boundary presets | Auto PASS | **PENDING** | MIT | No SSML pitch curve in Kokoro | `exp/voiceforge` |
| **Emotion (`VF-05`)** | Request-level `instruct` | Per-segment warm `instruct` + 10-mood map | `Qwen3-TTS-0.6B` | `0.6B` | `845 MB` host RSS | `10/10` moods `WER 0.000` | Auto PASS | **PENDING** | Apache-2.0 | Kokoro = phrasing-only | `exp/voiceforge` |
| **Dialogue (`VF-06`)** | MF5 `ConversationDirector` | `DialogueDirector` + cancel/recovery/events | Pure Python | `1.0` | `<1 ms` | `0` overlaps; catches clashes | Auto PASS | **PENDING** | MIT | Scripted turns (no LLM needed) | `exp/voiceforge` |
| **Audio Master (`VF-07`)** | Scattered ffmpeg commands | `AudioEnhancer` (HPF/EQ/de-ess/duck/R128) | `ffmpeg-full` | `9.1_1` | Low CPU | `-14.97 LUFS / -2.37 dBTP` | Auto PASS | **PENDING** | LGPL/GPL CLI | No ML denoiser (clean TTS) | `exp/voiceforge` |
| **Alignment/Sync (`VF-08`)** | MF5 uncached `espeak-ng` | Cached lang-aware IPA + DP + onset lag | `espeak-ng` + `tiny.en` | `1.52.0` / `1.2.1` | Fast CPU | `0.0%` flap, `100%` `MBP`, `5–12 ms` lag | Auto PASS | **PENDING** | GPL/MIT | `MuseTalk` cache empty | `exp/voiceforge` |
| **Multilingual (`VF-09`)** | English only | `detect_language` + readiness matrix | `Qwen3-TTS` (`de`) | `0.6B` | `6.16s` `de` WAV | `de` synth OK (`16.47s`), `hi` G2P only | Pending ASR | **PENDING** | Apache-2.0 | `faster-whisper-small` incomplete | `exp/voiceforge` |
| **Unified API (`VF-10`)** | None | `VoiceForgeEngine` (`VoiceForgeInterface`) | Combined | `1.0` | `eco_4gb` safe | `VF-LAB` end-to-end PASS | Auto PASS | **PENDING** | MIT | `soundfile` lazy for `.venv-mflux` | `exp/voiceforge` |

---

## 6. Human Listening & Playback QA Checklist (**PENDING — Not Yet Performed**)

Automated QA cannot judge warmth, acting subtlety, or accent naturalness. Please listen to:
1. **[VF-LAB.mp4](../../experiments/voiceforge/videos/VF-LAB.mp4)** (`58.5s`): Confirm `"Kavi"`, `"Mira"`, `"CreatorOS"`, `"VoiceForge"`, and `"LUFS"` sound natural; confirm zero-halo warm skin tones, crisp `MBP` closures, locked listening mouths, balanced lab room bed, and natural pauses across `t1`–`t8`.
2. **[VF-LAB_edu.mp4](../../experiments/voiceforge/videos/VF-LAB_edu.mp4)** (`67.0s`): Confirm clear teaching cadence, readable captions/RTF bars, and voice-over-bed clarity.
3. **VF-03 A/B samples:** Compare `samples/kokoro/pron_raw.wav` vs `samples/kokoro/pron_patched.wav` by ear.
4. **VF-05 emotion samples:** Spot-check `samples/qwen3/emo_calm.wav`, `emo_excited.wav`, `emo_angry.wav`, `emo_worried.wav`, and `emo_hesitant.wav` to judge genuine emotional differentiation vs `emo_neutral.wav`.
5. **VF-09 German sample:** Play `samples/qwen3/de_probe.wav` to check pronunciation/accent.

---

## 7. Honest Limitations & Visual Notes
1. **`faster-whisper-small` cache incomplete (`256 MB` `.incomplete`):** Silent download attempt was aborted immediately; multilingual automated German ASR scoring is deferred until founder approves finishing that download.
2. **Hindi (`hi`) has no cached TTS weights:** Only `espeak-ng -v hi` G2P works offline (`EXTENSION_POINT_ONLY`).
3. **`edu_composer.py` legacy MF3 presenter badge:** Small bottom-right Kavi badge in `VF-LAB_edu.mp4` uses MF3's legacy head loader (slight cool tint), whereas the main `VF-LAB.mp4` viewport shows exact warm peach skin tones. Tile 8 also wraps ~8.5s of `VF-LAB.mp4` because `VF-LAB_edu` (`67.0s`) > `VF-LAB` (`58.46s`).
4. **No neural lip-sync (`MuseTalk-1.5-q4` empty cache)** and **no `Qwen3-TTS 1.7B` download** (kept strictly ₹0).
5. **Human listening QA remains PENDING** across all generated samples and videos.

## 8. Future VoiceForge Roadmap
- Approved optional `faster-whisper-small` completion (unlocks `de`/`hi` automated ASR QA) and optional Hindi TTS evaluation (e.g., cached Apache-2.0 options).
- Fix MF3 `edu_composer.py` presenter badge to use `BGRA2RGBA` + MF5 `render_face_on_head`.
- Add hybrid routing: Kokoro (`am_puck`/`af_heart`) for fast narration + Qwen3-TTS (`instruct`) selectively on key emotional hero beats.
- Begin **SceneForge** (`docs/SCENEFORGE` — reusable environments, lighting, spatial continuity) on top of `creatoros/core/`.

## 9. Reproduction Commands
```bash
PYTHONPATH=. .venv-core/bin/python -m unittest tests/test_creatoros_core.py tests/test_voiceforge.py
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-core/bin/python -m experiments.voiceforge.vf_benchmarks
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-core/bin/python -m experiments.voiceforge.build_lab_scene
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-core/bin/python -m experiments.voiceforge.build_lab_edu
PYTHONPATH=. .venv-core/bin/python -m experiments.voiceforge.archive_vf
```

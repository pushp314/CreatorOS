# CreatorOS — VoiceForge Research & Phase 0 Audit (`docs/VOICEFORGE_RESEARCH.md`)

**Programme:** Operation VoiceForge (`exp/voiceforge`, branched from `exp/motionforge-v` @ `1b4993e`; `main` untouched @ `11226bd`)  
**Hardware:** Apple MacBook Air M4 (`Mac16,13`, 4P+6E cores, 16 GiB unified RAM, fanless, macOS `27.2.1`, `181 GiB` SSD free)  
**Budget / Profile:** ₹0 · Local-only · Zero unauthorized large model downloads · `eco_4gb` default  

---

## 1. Phase 0 Ground-Truth Capability Audit

Every component below was verified directly from source files, venv imports, and local model snapshots on disk (not copied from earlier summaries).

| # | Component | Verified State & Version | Location / Cache | Honest Assessment & Gap Found |
|---|---|---|---|---|
| 1 | **Kokoro-82M** | `kokoro 0.9.4`, `torch 2.16.0`, **Apache-2.0**, snapshot `f3ff3571...` | HF cache (`kokoro-v1_0.pth`, 4 voices: `af_heart`, `am_michael`, `am_puck`, `bm_george`) | Fast, crisp, clean. **Key finding:** natively supports Misaki inline phoneme overrides `[word](/phonemes/)` (114-char vocab). **Default bugs found:** `"Kavi"` → `kˈævi` (should be `kˈɑvi`), `"Mira"` → `mˈIəɹə` (*"Myra"*, explaining `RS-0013` ASR glitch!), `"LUFS"` spelled out (`ˌɛljˌuˌɛfˈɛs`), `"viseme"` → `vˈIsim`. |
| 2 | **Qwen3-TTS-0.6B** | `qwen-tts 0.1.1`, `torch 2.16.0`, **Apache-2.0** | HF cache `Qwen3-TTS-12Hz-0.6B-CustomVoice` | **9 speakers:** `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian`. **10 languages + 2 dialects:** `english`, `german`, `french`, `italian`, `spanish`, `portuguese`, `russian`, `chinese`, `japanese`, `korean`, `beijing_dialect`, `sichuan_dialect` (**NO Hindi**). **Worker bug found:** `tts_worker_qwen.py` only read request-level `instruct`/`speaker` (forcing cold reloads per emotion) and applied linear `np.interp` speed change (shifts pitch!). |
| 3 | **eSpeak NG** | `1.52.0` CLI | Homebrew | Supports `en-us`, `en-gb`, **`hi` (Hindi)**, **`de` (German)** G2P/IPA offline. **Gap:** `lip_sync.py` shelled out per word with no cache and hardcoded English. |
| 4 | **faster-whisper** | `1.2.1`, **MIT** | HF cache `tiny.en` complete; **`small` INCOMPLETE (`256 MB` `.incomplete` blob!)** | Verified working offline for English `tiny.en`. Multilingual `small` is **NOT** usable offline — silent download aborted immediately per zero-unauthorized-download rule. |
| 5 | **IPA & Visemes** | `experiments/motionforge_v/lip_sync.py` | 9 visemes (`X, MBP, FV, TH, LT, EE, AA, OH, OO`) | Verified `0.0%` silence flap, `100.0%` `MBP` closure (`MF5-C`). Reuse directly behind a cached, language-aware adapter — do **not** rebuild. |
| 6 | **DP Caption Aligner** | `align_script_to_whisper_dp()` | `lip_sync.py` | Eliminated Whisper ASR typos across all 11 MF5 edu videos. Reuse directly. |
| 7 | **Audio Mastering** | `ffmpeg-full` two-pass `loudnorm` + `alimiter` | Scattered across `run_mf5_edu.py`, `sandbox_narrator.py`, `audio_fx.py` | No single reusable audio enhancement chain preserving raw WAV separately from mastered WAV. Build `VF-07`. |
| 8 | **Dialogue Director** | `ConversationDirector` (`dialogue_perf.py`) | MF5 | Has overlap detector & 10 delayed listening states, but lacks cancellation, failure recovery, interruption handling, and `EventBus` hooks. Upgrade in `VF-06`. |
| 9 | **Kavi Voice** | `kokoro/am_puck` | `CHARACTER_VOICE_PROFILES.md` (not yet in `config.py`!) | Provisional baseline; register formally in `creatoros/voiceforge/profiles.py` and `CharacterRegistry`. |
| 10 | **Mira Voice** | `kokoro/af_heart` | `CHARACTER_VOICE_PROFILES.md` (`fable_female` in `config.py`) | Provisional baseline; register formally with distinct license & pronunciation overrides. |
| 11 | **MotionForge V** | `exp/motionforge-v` @ `1b4993e` | `facial_rig.py`, `expressions.py`, `eye_behavior.py`, `acting_engine.py`, `mira_head_clean.png` | Verified `0.965 ms/f` 1 head / `7.306 ms/f` 8 heads CPU-only. Reuse directly without redesigning Kavi or Mira. |
| 12 | **MuseTalk-1.5-q4** | **Incomplete cache** (empty `refs/`) | HF cache | Do NOT download. Retain local 2D hybrid viseme rig as ₹0 baseline. |
| 13 | **Drive Transport** | `rclone:gdrive-personal` | Local config (outside git) | Private free Google Cloud OAuth quota; verified `86/86` Render Sandbox entries synced. |

---

## 2. Key Technical Question Answered

**Which existing components are strong enough to retain, and which hold back voice quality?**
- **Retain & wrap:** `Kokoro-82M`, `espeak-ng 1.52.0`, `faster-whisper`, MF5 9-viseme coarticulated lip sync, DP script aligner, MF5 hybrid facial rig + zero-halo Mira, two-pass EBU R128 mastering.
- **Upgrade / fix (high impact, ₹0):**
  1. **Native Kokoro Misaki phoneme overrides (`VF-03`)** — fixes `"Mira"` (*"Myra"* → *"MEE-rah"*), `"Kavi"` (*"CAVY"* → *"KAA-vee"*), `"LUFS"`, `"viseme"`.
  2. **Per-segment `instruct`/`speaker`/`language` in `tts_worker_qwen.py` (`VF-05`)** — one warm model load synthesizes all 10 emotions cleanly without crude `np.interp` pitch warping.
  3. **Centralized reusable `AudioEnhancer` (`VF-07`)** — always keeps raw generated WAV separate from mastered WAV (`-14 to -16 LUFS`, `<= -1.0 dBTP`).
  4. **Cached, language-aware IPA + `DialogueDirector` + `VoiceForgeEngine` (`VF-06/08/10`)** integrated cleanly with **CreatorOS Core**.

---

## 3. Research & Implementation Matrix (`VF-01`–`VF-10`)

| Module | Scope | Core Deliverable |
|---|---|---|
| `VF-01` | Local TTS Benchmarking | Identical standard script + 5 sentences on Kokoro vs Qwen3-TTS (`RTF`, RSS, swap, SR, consistency, failure rate) |
| `VF-02` | Character Voice Identity | Versioned `CharacterVoiceProfile` (`kavi`, `mira`, plus Qwen3 alternate eval profiles) |
| `VF-03` | Pronunciation Engine | Model-specific adapters (Kokoro Misaki IPA vs Qwen plain text normalization) + fixtures |
| `VF-04` | Natural Prosody | Punctuation/pause/rate presets compared vs external segmentation (no fake pitch hacks) |
| `VF-05` | Emotional Speech | 10-emotion evaluation matrix (`neutral`, `happy`, `excited`, `sad`, `angry`, `curious`, `worried`, `confident`, `calm`, `hesitant`) — honest native vs phrasing-only |
| `VF-06` | Dialogue Orchestration | `DialogueDirector` with turn-taking, interruptions, cancel, failure recovery, overlap guard |
| `VF-07` | Audio Enhancement | Reusable local HPF/EQ/trim/fade/duck/loudnorm/alimiter chain keeping raw WAV intact |
| `VF-08` | Alignment & MF5 Bridge | Cached `espeak-ng` IPA + 9 visemes + DP captions + measured timing error telemetry |
| `VF-09` | Multilingual Readiness | `en` (production), `de` (Qwen3 + espeak-ng), `hi` (espeak-ng + Whisper small only; no cached TTS weights) |
| `VF-10` | Unified Voice Production | `VoiceForgeEngine` implementing `creatoros.core.VoiceForgeInterface` |

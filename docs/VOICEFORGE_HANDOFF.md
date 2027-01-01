# VoiceForge Handoff — Natural Speech, Emotion, Pronunciation & Lip Sync (`docs/VOICEFORGE_HANDOFF.md`)

**Prepared from:** MotionForge V (`exp/motionforge-v`, Apple M4 16 GB, `eco_4gb`, ₹0 budget)  
**Status:** **Handoff Only — Do NOT begin VoiceForge automatically until founder assigns it.**

---

## 1. Ready Foundations Verified in MotionForge III–V

- **Offline TTS adapters:** `creatoros/tts_client.py` supporting `Kokoro-82M` (`am_puck`, `af_heart`, `am_michael`, `bm_george`, Apache-2.0) and `Qwen3-TTS-12Hz-0.6B-CustomVoice` (`aiden`, Apache-2.0, local snapshot loader `tts_worker_qwen.py`).
- **IPA phoneme-to-viseme engine:** `experiments/motionforge_v/lip_sync.py` (`espeak-ng -q --ipa` → 9 visemes `X, MBP, FV, TH, LT, EE, AA, OH, OO`, `0.0%` silence flapping, `100.0%` `MBP` closure hit rate!).
- **DP script-to-Whisper aligner:** `align_script_to_whisper_dp()` (preserves 100% clean script text with zero ASR typos).
- **Turn-taking & speaker lock:** `ConversationDirector` (`dialogue_perf.py`) enforcing voice ownership and catching overlapping speech clashes.
- **Mastering chain:** Two-pass EBU R128 `loudnorm` (`-14.5..-14.8 LUFS`) + `alimiter=0.74..0.76` (`<= -1.2 dBTP`).

---

## 2. VoiceForge Gap Matrix

| Area | Current MF5 Capability | Remaining Gap | VoiceForge Target |
|---|---|---|---|
| **Speech synthesis** | `Kokoro-82M` (`~4.5s`, fast) + `Qwen3-TTS 0.6B` (`~12.4s`, slow) | Trade-off between speed & nuance | Evaluate `Qwen3-TTS 1.7B` quantized / cached options (ask before download!) |
| **Voice identity** | Kavi (`am_puck`), Mira (`af_heart`) | Only 4 cached Kokoro voices | Build audited multi-character voice registry with unique licenses |
| **Natural prosody** | Punctuation/pause pacing (Kokoro) | No explicit pitch/stress/contour markup | Phrase-level prosody tags (`[pause:0.35]`, `[emphasis]`, breath cues) |
| **Emotion-conditioned speech** | `Qwen3-TTS 0.6B` `instruct` verified (`MF5-G`) | Subjective listening pending; slower than Kokoro | Benchmark emotion consistency across 8 moods × 3 intensities |
| **Pronunciation** | Regex map (`IK`, `LBS`, `LUFS`, etc.) | Occasional proper-noun slips (`"Kavi"` → `"Covey"` in Qwen) | Phoneme/IPA override dictionary directly fed to TTS where supported |
| **Multilingual speech** | English (`en-US` / `en-GB`) only | No Hindi / Hinglish / Japanese support tested | Evaluate cached multilingual pipelines & script-specific G2P (`espeak-ng -v hi`) |
| **Voice consistency** | Single-seed per segment | Minor energy/timbre drift across long multi-line scenes | Cross-line LUFS & spectral centroid normalization |
| **Speaker separation** | Discrete per-turn WAV files | No overlap-aware mix or crossfade J/L-cut automation | Automated J/L-cuts & subtle room-tone continuity |
| **Dialogue timing** | `faster-whisper tiny.en` word spans | Approximate sub-word phoneme boundaries | Lightweight forced phoneme aligner (e.g., MFA / CTC aligner if approved) |
| **Audio quality** | Clean `-14.6 LUFS`, procedural ambient bed | No subtle room impulse reverb or breath/sigh foley | Lightweight CC0 impulse convolution & emotional breath/laughter cues |
| **Lip-sync interfaces** | `build_coarticulated_viseme_track()` JSON/arrays | `MuseTalk-1.5-q4` cache empty | Stable versioned viseme stream schema (`[{t, viseme, open, width, jaw}]`) |

## 3. Strict Non-Negotiable Constraints Carried Forward
- Zero paid APIs, zero unauthorized large downloads, zero voice cloning or real-person imitation, separate code/weight/output licensing checks, human listening sign-off required before marking voice quality final.

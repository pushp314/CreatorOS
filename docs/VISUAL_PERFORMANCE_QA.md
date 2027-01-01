# Visual, Audio & Educational Performance QA Standard (`docs/VISUAL_PERFORMANCE_QA.md`)

**Rule:** Never collapse all checks into one `passed` flag. Never claim smooth motion from contact sheets alone. Never claim subjective voice quality without live human listening.

---

## 1. Four Independent QA Tracks

### Track A — Technical QA
- Valid MP4 (`1080×1920`, `30 FPS`, `H.264`, `yuv420p`, `BT.709`, `+faststart`)
- Valid audio stream (`48 kHz`, stereo AAC, `<= -1.0 dBTP`, `-16..-14 LUFS` for edu)
- Expected duration, zero unintended black frames, SHA-256 checksum, `<= 45 MB`

### Track B — Facial Animation QA
- Stable character identity (Kavi blue-black hair & gold eyes; Mira auburn ponytail & amber jacket; zero white halo)
- Correct expression silhouettes across low (`0.30`), medium (`0.65`), high (`1.00`) intensity
- Smooth transition interpolation (measured max per-frame parameter jump `<= 0.25` normalized!)
- Unobstructed dark hair bangs (skin-masked brows/lids never paint over hair)
- Natural asymmetric blinking, eye saccades, head-eye lead, subtle microexpressions
- Zero mouth distortion or jaw clipping artefacts

### Track C — Lip Synchronization & Dialogue QA
- Correct speaker-to-voice mapping (`kavi -> am_puck`, `mira -> af_heart`)
- `espeak-ng` IPA phoneme-to-viseme alignment + DP script-to-Whisper token timing
- **Measured metrics:** `timing_error_ms`, `silence_flap_pct` (target `0.0%`!), `closure_hit_rate` (`MBP` bilabial frames), `missed_speech_events`
- Listener mouth strictly closed (`viseme="X"`, `mouth_open=0.0`) during partner's speech
- Human listening check explicitly marked **PENDING** until reviewed by founder

### Track D — Educational QA
- Answers all 8 MotionForge V questions in plain English (what, problem, why, method, old limit, change, actual results, remaining limits)
- Script-forced clean subtitles (`0` Whisper ASR typos in burned mobile pills!)
- Safe-zone compliance, readable mobile typography, honest caveats (no exaggerated claims)

## 2. Required Visual Evidence Artifacts (`experiments/motionforge_v/results/`)
- `facial_rig_debug_MF5-A.jpg`
- `expressions_15x3_MF5-B.jpg` (all 15 presets × 3 intensities!) + `strip_MF5-B.jpg`
- `visemes_9_MF5-C.jpg` + `plot_MF5-C.png` (audio RMS vs viseme openness!)
- `gaze_trajectory_MF5-E.png`
- `sheet_MF5-A..K.jpg` + `sheet_MF5-A_edu..K_edu.jpg` + `strip_MF5-A..K.jpg` + `plot_MF5-A..K.png`

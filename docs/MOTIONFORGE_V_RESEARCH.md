# MotionForge V — Research Plan & Phase 0 Dependency Audit (`docs/MOTIONFORGE_V_RESEARCH.md`)

**Programme:** Operation Emotional Intelligence (MotionForge V)  
**Branch:** `exp/motionforge-v` (base: `exp/motionforge-iv` @ `e959c8d`; `main` untouched @ `11226bd`)  
**Hardware:** Apple MacBook Air M4 (`Mac16,13`, 4P+6E, 16 GiB RAM, `183 GiB` SSD free, `eco_4gb`, ₹0)  
**Objective:** Build a character-agnostic, reusable facial acting, phoneme-to-viseme lip synchronization, emotional performance, gaze/microexpression, and multi-character dialogue reaction engine — without downloading unauthorized large models or generating static expression image packs for every mood.

---

## 1. Phase 0 — MotionForge IV Dependency Audit

| Dependency / Subsystem | Classification | Verified Evidence | Action in MF5 |
|---|---|---|---|
| `exp/motionforge-iv` baseline (`e959c8d`) | **Verified complete** | Clean git status, `memory_check errors=0`, `13/13` core + `16/16` anim tests | Branch base |
| Kavi `head.png` (`164×170`) & 14-part LBS rig | **Verified complete** | Visually inspected via 0.1-grid overlay; exact anchors measured | Reuse cleanly |
| Kavi multi-view turnaround (`EXP-26`) | **Partially implemented** | `front`, `side`, `rear` PNGs exist (minor hair hue warmth drift) | Documented; `3/4` hero used |
| Mira `mira_neutral.png` (`260×879`) | **Partially implemented** | Single neutral sprite + white sticker halo on `mira_head.png` | Crop `mira_head.png`, flood-fill remove white halo, measure exact anchors |
| `voice_and_face.py` (MF3 `EXP-30`) | **Partially implemented** | 6 exprs, 8 visemes, simple letter rules, no jaw/cheek warp, no saccades | Upgrade with modular MF5 engine (keep MF3 intact!) |
| `edu_composer_v4.py` script-forced captions | **Partially implemented** | 0 ASR typos; proportional intra-segment timing | Upgrade to **DP token-to-script alignment** |
| `espeak-ng 1.52.0` CLI (IPA G2P) | **Verified complete** | Verified live (`mˈeɪbiː fˈaɪv θˈɪk ...`), zero downloads | Power `EXP-43` true phoneme-to-viseme engine |
| `hexgrad/Kokoro-82M` cached voices | **Verified complete** | `af_heart.pt`, `am_puck.pt`, `am_michael.pt`, `bm_george.pt` | Distinct Kavi (`am_puck`) & Mira (`af_heart`) voices |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | **Verified complete** | Cached Apache-2.0 (`model.safetensors`), `tts_worker_qwen.py` offline fix | Benchmark `instruct` emotion control (`EXP-47`) |
| `Systran/faster-whisper` (`tiny.en`, `small`) | **Verified complete** | MIT, CPU `int8` word timestamps | Timing anchor provider |
| `mlx-community/MuseTalk-1.5-q4` | **Missing (empty cache)** | Only empty `refs/` dir — zero weights | Do NOT download; rely on local parameterized 2D rig |
| MotionForge IV world stack (`collision`, `multi_char`, `scene_graph`, `event_audio`) | **Verified complete** | `RS-0047..RS-0064`, `5/5` tests | Integrate into `MF5-F`, `MF5-I`, `MF5-K` |
| `sandbox_publisher.py` + `codev2.gs` | **Verified complete** | Local highest `RS-0064` → next `RS-0065` | Reuse directly with 65s rate-limit backoff |
| Drive remote ID check | **Unverified (transient 403)** | `RATE_LIMIT_EXCEEDED` on shared quota at Phase 0 check | Re-verify remotely before Phase 19 sync |
| Upload Manager Sheet | **Missing / External** | `404` to local `gdrive` account | Note in lifecycle report (`SYNCED` ≠ `PUBLISHED`) |

---

## 2. Experiment Plan (`EXP-41`..`EXP-51` → `MF5-A`..`MF5-K`)

| Exp ID | Video | Research Question / Hypothesis | Primary Deliverable |
|---|---|---|---|
| `EXP-41` | `MF5-A` | Parameterized 2D rig + deformation beats static sprite switching & preserves identity | `facial_rig.py` + 3-way comparison + live rig slider debug |
| `EXP-42` | `MF5-B` | 15 expressions at 3 intensities + smooth blendshape curves prevent popping | `expressions.py` + 15×3 sheet + transition strip |
| `EXP-43` | `MF5-C` | `espeak-ng` IPA + DP Whisper alignment + RMS closure + coarticulation beats loop/letter/RMS | `lip_sync.py` + 4-way comparison + timing error metrics |
| `EXP-44` | `MF5-D` | Continuous 6D emotion state + persistence/decay + mixed moods outperforms binary swaps | `emotion_engine.py` + 8-transition demo & valence/arousal plot |
| `EXP-45` | `MF5-E` | Saccades, gaze pursuit, head-eye lead & asymmetric blinks beat static staring eyes | `eye_behavior.py` + static vs responsive split demo |
| `EXP-46` | `MF5-F` | Priority `PerformanceTimeline` coordinates head nods, tilts, posture & face without conflicts | `acting_engine.py` + 5 acting patterns demo |
| `EXP-47` | `MF5-G` | Honest Kokoro pacing/segmentation vs `Qwen3-TTS 0.6B` `instruct` emotion control | `dialogue_perf.py` + audio waveform & WER comparison |
| `EXP-48` | `MF5-H` | Context-aware 10-state listener reactions + strict silence mouth lock feel conversational | `dialogue_perf.py` + listener reaction matrix demo |
| `EXP-49` | `MF5-I` | Multi-character emotional turn-taking prevents dual speaking, wrong voice & cloned reactions | 2-character Kavi+Mira scenario reel + conflict test |
| `EXP-50` | `MF5-J` | Modular `PerformanceEngine` cleanly separates config, voice, emotion, eye, acting & render | Character-agnostic JSON schema + `1/2/4/8` char bench |
| `EXP-51` | `MF5-K` | Integrated narrative **"The Explanation"** proves full emotional intelligence in real dialogue | `38–44s` cinematic scene + `50–70s` edu breakdown |

*(Target: `11` raw technical demos → `Non_Publishable/` `HOLD`, `11` narrated educational twins → main `RS` `ALLOW_PUBLIC`, total `22` videos starting at `RS-0065` after re-verifying remote Drive.)*

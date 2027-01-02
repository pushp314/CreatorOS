# Operation AnimeForge Genesis — Phase AF-01 Repository Audit (`docs/ANIMEFORGE_AUDIT.md`)

**Date:** `2027-01-02`  
**Audit Base Commit:** `58244874406b4ae5c854a2133ef572097dbb9460` (`exp/freecanvas`)  
**Working Branch:** `exp/animeforge-genesis` (`main` untouched @ `11226bd6a633e67f19e317520a7b57655b9fb87e`)  
**Hardware:** Apple M4 (`Mac16,13`, `4P + 6E` cores), `16 GiB` unified memory, `188.8 GB` free SSD  
**Budget:** ₹0 local-first (`eco_4gb` default, `HF_HUB_OFFLINE=1`)

---

## 1. Executive Finding

`creatorOSTrainin/NewEra` and `creatorOSTrainin/process` were drafted from inspecting `main` and `Memo.md`. On our experimental branches (`exp/motionforge-ii..v`, `exp/voiceforge`, `exp/sceneforge`, `exp/freecanvas`), **CreatorOS already contains ~80% of the animation, audio, scene, and archival foundation** described in those proposals — what was genuinely missing is the **closed-loop learning layer**:

1. Automated un-clamped **motion defect critic** (foot sliding, ground penetration, knee pop, posture stiffness, stopping overshoot).
2. Persistent **SQLite experiment/preference/skill database** (`LearnForge`) linked to the canonical `docs/EXPERIMENT_REGISTRY.md`.
3. Bounded **iterative learning loop** (`GENERATE -> EVALUATE -> IDENTIFY DEFECT -> CORRECT -> REGENERATE -> COMPARE -> VALIDATE -> PRESERVE`) with explicit regression rejection.
4. Versioned **reusable skill library** (`skill_library/locomotion/walk.json`, etc.) validated across unseen characters, speeds, scenes, and transitions.
5. **Character-proportion-agnostic skeleton builder** (existing `AdvancedLocomotionRig` hardcoded `build_kavi_skeleton()`).

Zero subsystems will be rebuilt from scratch.

---

## 2. Existing Capability Inventory (Reused vs Incomplete vs Absent)

| Capability | Existing Location | Status | Reuse Plan |
|---|---|---|---|
| **Core Runtime** | `creatoros/core/` (6 stdlib modules) | **Verified complete** (`6/6` tests) | Reuse `CharacterRegistry`, `AssetRegistry`, `EventBus`, `TimelineEngine`, `LearnForgeHook` |
| **VoiceForge** | `creatoros/voiceforge/` + `tts_worker_{kokoro,qwen}.py` | **Verified complete** (`7/7` tests) | Reuse `kokoro/am_puck` + Misaki IPA + `AudioEnhancer` (`-14.6 LUFS`) |
| **SceneForge** | `creatoros/sceneforge/` (6 modules) | **Verified complete** (`5/5` tests) | Reuse `city_alley_rain`, `creatoros_lab`, `rooftop_sunset`, `WindField`, `LightRig` |
| **Skeletal Rig & IK** | `experiments/motionforge_ii/rig_core.py` | **Verified complete** | Reuse `Skeleton2D`, `Pose`, `WorldBone`, `solve_two_bone_ik` (`0.64 µs`) |
| **Kavi 14-Part Rig & Pack** | `experiments/motionforge_ii/parts/` + `mf3/characters/kavi/` | **Verified complete** | Reuse Kavi (`Apache-2.0`, FLUX.2 Klein 4B) |
| **Mira Courier Asset** | `experiments/motionforge_iv/characters/mira/` | **Partial** (single neutral sprite, no 14-part cut) | Do not fake full multi-limb Mira walking; use distinct-proportion procedural rig `taro_rig` for true skeletal transfer + Mira cameo where appropriate |
| **10-State Locomotion** | `experiments/motionforge_iii/locomotion.py` | **Partial (3 gaps found)** | Gaps: (a) hardcoded `build_kavi_skeleton()`, (b) fixed `duty=0.54` + no toe-off floor pivot compensation, (c) zero arm phase lag / stop decel / heel-strike latch |
| **Mesh Skinning & Cloth** | `mf3/mesh_skin.py`, `mf3/secondary_physics.py` | **Verified complete** | Reuse LBS + 240 Hz PBD scarf (`0.0%` stretch) |
| **Facial Rig & Lip Sync** | `mf5/facial_rig.py`, `mf5/expressions.py`, `mf5/lip_sync.py` | **Verified complete** (`0.965 ms/f`) | Reuse 14-channel face, 15 exprs, `espeak-ng 1.52.0` 9-viseme sync |
| **FreeCanvas Procedural** | `experiments/freecanvas/` | **Verified complete** (`RS-0091..0092`) | Keep intact; informs cinematic composition |
| **Technical QA** | `creatoros/qa.py` (11-point FFmpeg QA) | **Verified complete** | Reuse for Video A & Video B (`1080×1920`, `30 FPS`, H.264/AAC, LUFS/dBTP) |
| **Render Sandbox & Sync** | `creatoros/render_sandbox.py`, `sandbox_publisher.py`, `rclone:gdrive-personal` | **Verified complete** (`92/92` synced) | Reuse unchanged (Metadata first, MP4 second, `codev2.gs` untouched) |
| **Resource Governor** | `creatoros/resource_guard.py`, `system_monitor.py` | **Verified complete** | Enforce `eco_4gb`, `taskpolicy -b nice -n 20`, 1 heavy job at a time |
| **Legacy Motion Modules** | `anime_action_runner.py`, `anime_fx.py`, `ash_and_thunder.py` | **Legacy / brand-specific** | Leave untouched; Ash & Thunder excluded from Render Sandbox |
| **HF Model Caches** | Local HF cache (`HF_HUB_OFFLINE=1`) | **Partial** | `MuseTalk-1.5-q4` empty `refs/`; `faster-whisper-small` `.incomplete` (256 MB) — DO NOT trigger downloads |
| **Training Data** | `trainingdata/` (`54 MB`: `MotionForge.html`, `video.mp4`, reference clips) | **Verified** | Preserved untouched; SQLite DB added in `trainingdata/animeforge/` |
| **Motion Defect Critic** | *(missing)* | **Missing -> Built AF-02** | `creatoros/animeforge/critic.py` |
| **LearnForge SQLite + Loop** | *(missing)* | **Missing -> Built AF-02/03** | `creatoros/learnforge/{store.py,loop.py}` |
| **Skill Library** | *(missing)* | **Missing -> Built AF-02/05** | `skill_library/locomotion/walk.json` + curriculum JSON |

---

## 3. Conflicts Identified & Explicitly Resolved (Per Constitution §8)

1. **Branch naming:** `creatorOSTrainin/process` suggested `feature/animeforge-genesis`; `AGENTS.md` mandates `exp/*` for experimental R&D → using **`exp/animeforge-genesis`**.
2. **Single source of truth for docs:** Prompt lists `LEARNING_MEMORY.md`, `ANIMATION_STANDARDS.md`, `EXPERIMENT_REGISTRY.md`, `PRODUCTION_RULES.md`. Rather than duplicating `docs/EXPERIMENT_REGISTRY.md`, `docs/EXPERIMENT_REGISTRY.md` stays the **sole canonical registry**, paired with `docs/LEARNING_MEMORY.md`, `docs/ANIMATION_STANDARDS.md`, and `docs/PRODUCTION_RULES.md` (cross-referenced from `AGENTS.md` / `PROJECT_MEMORY.md`).
3. **Brand separation:** `NewEra`/`process` reference *ASH & THUNDER* (`Veer`/`Kaal`), whereas permanent rules exclude Ash & Thunder from Render Sandbox. All AnimeForge Genesis experiments use **Kavi** (primary Render Sandbox rig) and **Taro** (original distinct-proportion procedural transfer rig) so validated skills transfer cleanly to *any* future character without leaking excluded brand IP.
4. **Two-Video Rule & `RS_Main` curation:** Constitution requires **separate** Video A (`raw_benchmark` → `Non_Publishable/`, `HOLD`) and Video B (`educational`, Kavi `am_puck`, **10 questions**, `ALLOW_PUBLIC`, 2 tags `["CreatorOS", "<technique>"]`, zero `<`/`>`).
5. **Honesty boundary on "training":** Parameter optimization, skill JSON accumulation, and code fixes are **NOT neural network weight training**. No model weights are modified during AnimeForge Genesis.

---

## 4. Baseline Technical Limitations Recorded

1. `AdvancedLocomotionRig` in `locomotion.py` hardcodes `build_kavi_skeleton(scale=self.scale)`, blocking proportion-transfer tests on other rigs.
2. Open-loop FK walk exhibits heavy stance-foot sliding; even existing IK walk uses fixed `duty=0.54`, no toe-off sole-pivot lift compensation, no arm phase lag, no dynamic torso/head lag, and snaps feet on `stop`.
3. Only `3/4` Kavi view has a full 14-part cut (`side`/`rear` exist as whole sprites, not cut parts).
4. `Qwen3-TTS` and `Kokoro-82M` lack native Hindi weights offline; scene dialogue uses English (`am_puck` + Misaki IPA).
5. Automated motion critic detects **geometric/kinematic defects only** — subjective appeal still requires human supervisor evaluation (`human_score` kept `NULL` until provided).

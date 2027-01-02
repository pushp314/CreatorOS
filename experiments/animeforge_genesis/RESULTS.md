# Operation AnimeForge Genesis — Results & Verification (`RESULTS.md`)

**Branch:** `exp/animeforge-genesis` (base: `exp/freecanvas @ 58244874406b4ae5c854a2133ef572097dbb9460`; `main` untouched @ `11226bd`)  
**Hardware:** Apple M4 MacBook Air (`16 GiB` unified memory, `eco_4gb`, `taskpolicy -b nice -n 20`)  
**Budget:** ₹0 · **Large model downloads:** None (`HF_HUB_OFFLINE=1`)

---

## 1. Ten Independent Completion Gates (Constitution §5)

| Gate | Status | Evidence |
|---|---|---|
| 1. `IMPLEMENTED` | **PASS** | `creatoros/animeforge/`, `creatoros/learnforge/`, `skill_library/locomotion/walk.json`, `docs/{ANIMEFORGE_AUDIT,LEARNING_MEMORY,ANIMATION_STANDARDS,PRODUCTION_RULES}.md` |
| 2. `AUTOMATED_TESTED` | **PASS** | `4/4` `test_animeforge.py`, `5/5` `test_sceneforge.py`, `16/16` Core/VoiceForge/Memory PASS |
| 3. `ENGINEERING_VIDEO_RENDERED` | **PASS** | `AF-GENESIS-RAW.mp4` (`42.0s`) + standalone `AF-SCENE-SIGNAL.mp4` (`14.0s`) |
| 4. `ENGINEERING_VIDEO_QA_PASSED` | **PASS (auto)** | `11/11` FFmpeg checks + sheets visually inspected; *human full-motion playback PENDING* |
| 5. `EDUCATIONAL_VIDEO_RENDERED` | **PASS** | `AF-GENESIS_edu.mp4` (`99.433s`, 10/10 questions, `244` DP-aligned words) |
| 6. `EDUCATIONAL_VIDEO_QA_PASSED` | **PASS (auto)** | `11/11` FFmpeg checks + sheet inspected (`-14.6 LUFS`, `-2.4 dBTP`); *human listening PENDING* |
| 7. `LEARNING_MATERIAL_DOCUMENTED` | **PASS** | SQLite DB (`trainingdata/animeforge/learnforge.sqlite`), JSONL export, script/SRT, `RESULTS.md` |
| 8. `METADATA_VALIDATED` | **PASS** | `RS-0093.json` & `RS-0094.json`, 2 tags each, zero `<`/`>`, `codev2.gs` schema validated |
| 9. `GOOGLE_DRIVE_SYNCED` | **See sync summary** | `rclone:gdrive-personal` (Metadata first, MP4 second, size/MD5 verified) |
| 10. `FINAL_ARCHIVE_VERIFIED` | **See `memory_check`** | `docs/EXPERIMENT_REGISTRY.md` updated (`RS-0093..RS-0094`) |

---

## 2. Bounded Walking Learning Cycle (`AF-WALK-00..10`)

> **Honesty notice:** These improvements are **controlled parameter optimization, reusable skill engineering, and kinematic code corrections — NOT neural network weight training.** `human_score` remains `NULL` in SQLite until Pushp supervises playback.

| Exp ID | Status | Mechanism | Auto Score | Slide (`px/f`) | Ground Pen (`px`) | Knee Vel (`°/f`) | Stop Jump (`px`) | Defects |
|---|---|---|---:|---:|---:|---:|---:|---|
| `AF-WALK-00` | `BASELINE` | baseline (open-loop FK) | **12.19** | 11.89 | 19.8 | 50.6 | 103.0 | `foot_sliding, ground_penetration, knee_pop_snap, stiff_arms, no_weight_transfer, abrupt_stop_snap` |
| `AF-WALK-01` | `RETAINED` | `code_fix` (2-bone IK) | 45.33 | 2.29 | 0.8 | 27.4 | 18.0 | `foot_sliding, knee_pop_snap, stiff_arms, no_weight_transfer, abrupt_stop_snap` |
| `AF-WALK-02` | `RETAINED` | `code_fix` (world foot lock) | 64.62 | **0.00** | **0.0** | 27.0 | 43.5 | `knee_pop_snap, stiff_arms, no_weight_transfer, abrupt_stop_snap` |
| `AF-WALK-03` | `REJECTED` | `code_fix` (sole-pivot only) | 64.59 | 0.00 | 0.0 | 27.0 | 43.5 | same (0.03-pt dip vs `AF-WALK-02`) |
| `AF-WALK-04` | `RETAINED` | `param_opt` (duty 0.60 + pelvis drop) | 75.27 | 0.00 | 0.0 | 31.4 | 21.3 | `knee_pop_snap, stiff_arms, abrupt_stop_snap` |
| `AF-WALK-05` | `RETAINED` | `param_opt` (hip bob `0.042` + sole pivot) | 78.52 | 0.00 | 0.0 | 27.0 | 21.3 | `knee_pop_snap, stiff_arms, abrupt_stop_snap` |
| `AF-WALK-06` | `REJECTED` | `param_opt` (torso/head lag) | 78.24 | 0.00 | 0.0 | 27.0 | 21.3 | rejected (`-0.28` vs `AF-WALK-05`) |
| `AF-WALK-07` | `RETAINED` | `param_opt` (arm swing `32°`, lag `0.02`) | 80.61 | 0.00 | 0.0 | 27.0 | 21.3 | `knee_pop_snap, abrupt_stop_snap` |
| **`AF-WALK-08`** | **`RETAINED (WINNER)`** | `param_opt` (stop decel `0.45s` + sole pivot) | **95.01** | **0.00** | **0.0** | **12.6** | **1.2** | **`[]` (NONE)** |
| `AF-WALK-09` | `REJECTED` | `ablation_negative` (`bob=0.14`, `duty=0.38`) | 73.28 | 0.00 | 0.0 | 47.0 | 1.7 | `knee_pop_snap, stiff_arms, excessive_bounce` |
| `AF-WALK-10` | `REJECTED` | `param_opt` (longer stride `0.48`) | 91.42 | 0.00 | 0.0 | 20.1 | 1.2 | `knee_pop_snap` |

*(Total loop wall time incl. all 11 `360×640 @ 15 FPS` preview MP4s + transfer validation: `30s`.)*

---

## 3. Phase AF-05 — Unseen Skill Transfer (`skill_library/locomotion/walk.json`)

| Test | Configuration | Auto Score | Slide (`px/f`) | Defects | Result |
|---|---|---:|---:|---|---|
| **T1** Different Rig | `Taro` (tall procedural rig, `+18%` legs, `+12%` torso) | **94.46** | 0.003 | `[]` | **PASS** |
| **T2** Speed Sweep | `slow_95` / `normal_155` / `brisk_240` px/s | **93.84 / 95.01 / 92.34** | 0.002 / 0.003 / 0.004 | `[]` / `[]` / `['knee_pop_snap']` | **PASS** |
| **T3** Different Scene | `SceneForge` `city_alley_rain` (`ground_y=1460`) | **94.27** | 0.002 | `[]` | **PASS** |
| **T4** Full Transition | `idle → walk → stop` (Kavi / Taro) | **93.01 / 93.47** | 0.000 / 0.003 | `[]` / `[]` | **PASS** |

---

## 4. Video QA Metrics & Honest Visual Findings

| Deliverable | Duration | Size | Loudness / Peak | Render Time | SHA-256 (short) | Auto QA |
|---|---:|---:|---:|---:|---|---|
| `AF-GENESIS-RAW.mp4` (`RS-0093`) | `42.0s` | `28.69 MiB` | `-16.9 LUFS` / `-2.3 dBTP` | `322.01s` | `b84df825…0d1b43` | **11/11 PASS** |
| `AF-SCENE-SIGNAL.mp4` *(standalone AF-06)* | `14.0s` | `10.47 MiB` | `-14.4 LUFS` / `-2.3 dBTP` | *(shared pass)* | `d9282b56…169f6` | **11/11 PASS** |
| `AF-GENESIS_edu.mp4` (`RS-0094`) | `99.433s` | `49.92 MiB` | `-14.6 LUFS` / `-2.4 dBTP` | `232.82s` | `135fe7cb…603b` | **11/11 PASS** |

**Honest visual observations (inspected via `sheet_raw.jpg`, `sheet_scene.jpg`, `sheet_edu.jpg`):**
1. **`AF-GENESIS-RAW.mp4` loudness (`-16.9 LUFS`):** Quiet instrumental lab bed on `0–28s` lowered the overall integrated loudness `0.9 LU` below `-16.0` (dialogue scene alone is `-14.4 LUFS`, and EDU is `-14.6 LUFS`).
2. **Slight crouched stance:** `stand_hip_h = 0.935 * leg_len` leaves Kavi's knees subtly flexed (`~12–28°`) during walking/stopping rather than full straight-legged idle height.
3. **Verlet scarf occlusion in `AF-SCENE-SIGNAL.mp4`:** Scarf renders cleanly in frame 1 (`0.6s`) but swings behind the torso and is largely occluded during `walk`/`stop` because `draw_ribbon()` runs prior to `draw_character_rig()`.
4. **Reach gesture stops shy of beacon:** Kavi's right-arm IK bends toward the ground beacon during `7.1–9.1s`, visually suggesting discovery, without physically touching the prop (~80 px clearance).
5. **Single-view `3/4` Kavi limitation & Mira limb cut:** Only Kavi's `3/4` view has a 14-part cut; Taro proves proportion transfer procedurally; Mira still awaits a 14-part cut.
6. **Brisk speed `240 px/s`:** Passed the transfer gate (`92.34`) while honestly logging a mild `knee_pop_snap` warning.
7. **Human QA:** Subjective full-motion playback and listening evaluations (`human_score`) remain **PENDING** founder review.

# CreatorOS — Learning Memory (`docs/LEARNING_MEMORY.md`)

Permanent structured memory of **verified animation defects, corrections, retained parameters, rejected approaches, and reusable skills** accumulated by **AnimeForge** and **LearnForge**.

> Integrates directly with [LESSONS_LEARNED.md](LESSONS_LEARNED.md) and [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md) (sole authoritative experiment registry). Never duplicate or fork `EXPERIMENT_REGISTRY.md`.

---

## 1. Learning Honesty Boundary

- **Not neural network training:** Parameter optimization, reusable skill JSON artifacts, and AI-assisted code fixes **do not modify neural model weights**.
- **Future ML readiness:** The `preferences` table and per-frame pose trajectories stored in `trainingdata/animeforge/learnforge.sqlite` establish clean training data for future lightweight motion predictors or preference rankers on Apple M4 (`16 GB`) once sufficient human ratings exist.
- **No blind promotion:** Never promote a candidate because it is newer. Every promotion requires higher verified objective quality AND passing invariants AND unseen transfer checks.

---

## 2. Defect → Correction Knowledge Base

| Defect Tag | Observed Symptom | Verified Root Cause | Validated Correction | Evidence / Status |
|---|---|---|---|---|
| `foot_sliding` | Stance foot skates horizontally while hip translates | Open-loop FK or unlatched stance target drifts with hip velocity | Analytical 2-bone IK + persistent world-space `stance_lock_x` latched at heel strike | `RS-0019`, `RS-0028`, `AF-WALK-01/02` |
| `knee_pop_snap` | Straight-leg snap or sudden knee velocity spike at end of stance | Locked foot exceeds `max_leg_reach` while pelvis stays fixed high | Dynamic pelvis reachability drop (`max_reach = 0.992 * (thigh+shin)`) | `AF-WALK-03` |
| `ground_penetration` | Sole or toe sinks beneath `ground_y` during heel strike / toe off | Ankle rotates around fixed ankle height ignoring foot-sole length during roll | Sole-pivot ankle height lift (`sin(|roll|) * toe_len`) + hard floor clamp | `AF-WALK-04` |
| `stiff_posture` | Flat head/pelvis path, robotic torso, lockstep arms | Zero vertical weight transfer, static torso/pelvis, zero arm phase lag | Double-wave hip bob (contact recoil + mid-stance rise), torso counter-bob, head lag, arm phase lag + elbow whip | `AF-WALK-05..07` |
| `abrupt_stop` | Character snaps into fixed standing pose with teleported feet | `stop` state overwrote `lock_x` directly to `±36px` | Velocity-coupled stride deceleration (`stop_decel_s`) into balanced planted stance | `AF-WALK-08` |
| `bone_deformation` | Limbs stretch or detach from hip/shoulder during squash or turns | Unscaled `local_offset` or hardcoded `build_kavi_skeleton()` on different rigs | Parameterize `Skeleton2D` directly from `CharacterPack.bone_lengths_unscaled` + uniform scaling | `AF-05` transfer |
| `bgra_skin_swap` | Cool blue skin tones on OpenCV-loaded RGBA sprites | `cv2.imread(..., IMREAD_UNCHANGED)` returns `BGRA`, not `RGBA` | Always convert via `cv2.cvtColor(..., cv2.COLOR_BGRA2RGBA)` | `VF-LAB`, `SF-LAB_edu` |

---

## 3. Rejected Approaches Log

- **Farnebäck optical flow pose blending (`RS-0016`):** Severe double-exposure ghosting (`0.893 GB` RSS). Permanently rejected for locomotion.
- **Static pose sliding (`RS-0014..RS-0017`):** Camera/background pan over frozen pose does not constitute character animation. Permanently rejected.
- **Over-exaggerated bounce / short duty cycle (`AF-WALK-09` ablation):** Deliberately tested (`hip_bob_ratio=0.14`, `duty_factor=0.38`) inside AnimeForge Genesis; scored **`73.28`** vs incumbent `95.01` (`knee_pop_snap=47.0°/f`, `excessive_bounce`, `stiff_arms`) and was strictly **`REJECTED`**.
- **Longer stride tweak (`AF-WALK-10`):** Scored **`91.42`** vs incumbent `95.01` (`knee_pop_snap=20.1°/f`) and was strictly **`REJECTED`** (never promote solely because newer).
- **Subtle torso/head lag combo (`AF-WALK-06`):** Scored **`78.24`** vs incumbent `78.52` (`-0.28`) and was **`REJECTED`**.
- **Sole-pivot only before hip bob (`AF-WALK-03`):** Scored **`64.59`** vs incumbent `64.62` (`-0.03`); paired cleanly later inside `AF-WALK-05`/`08` once hip bob and stop deceleration activated.

---

## 4. Validated Reusable Skill Registry

Authoritative machine-readable skill artifacts live in `skill_library/`.

| Skill ID | Category | Artifact Path | Version | Transfer Status | Notes |
|---|---|---|---|---|---|
| `locomotion/walk` | Locomotion | `skill_library/locomotion/walk.json` | **`1.0.0`** | **VALIDATED (`T1..T4` PASS)** | `12.19 -> 95.01` (`AF-WALK-08`), `0.00 px/f` slide, `0.0 px` pen, `1.2 px` stop; Taro `94.46`, speeds `93.84/95.01/92.34`, SceneForge `94.27`, transitions `93.01/93.47` |

*(Remaining 9 foundational curriculum skills tracked in SQLite `curriculum` table and `creatoros/animeforge/schema.py`.)*

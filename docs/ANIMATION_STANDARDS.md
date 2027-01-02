# CreatorOS — Animation Standards (`docs/ANIMATION_STANDARDS.md`)

Objective engineering thresholds, artistic review rubric, and separation of **automated** vs **human** evaluation for AnimeForge / MotionForge outputs.

> Complements [CONTENT_STANDARD.md](CONTENT_STANDARD.md) and [CREATOROS_RESEARCH_CONSTITUTION.md](CREATOROS_RESEARCH_CONSTITUTION.md).

---

## 1. Automated Kinematic Thresholds (Un-Clamped Measurements)

Never clamp or alter measurements to pass a threshold. Report exact raw values alongside pass/fail status.

| Metric | Defect Caught | Baseline Target | Validated Skill Gate |
|---|---|---:|---:|
| `world_stance_slide_mean_px_f` | Foot sliding during stance | Diagnostic | `<= 1.00 px/f` |
| `world_stance_slide_p95_px_f` | Worst-case skate spikes | Diagnostic | `<= 2.20 px/f` |
| `max_ground_penetration_px` | Feet/toes sinking below floor | Diagnostic | `<= 1.00 px` |
| `max_bone_len_err_px` | Character deformation / disconnect | Diagnostic | `<= 0.05 px` |
| `max_knee_vel_deg_f` | Unnatural knee popping / snap | Diagnostic | `<= 22.0 deg/f` |
| `arm_leg_counter_corr` | Lockstep / stiff arm swing | Diagnostic | `<= -0.55` (opposing) |
| `hip_bob_ratio_eff` | Missing vertical weight transfer | Diagnostic | `0.025 .. 0.065` |
| `stop_overshoot_px` | Abrupt foot teleport / stop slip | Diagnostic | `<= 6.0 px` |

*(Metrics are computed separately for translating scenes vs stationary treadmills; never conflate treadmill belt speed with world foot slip.)*

---

## 2. Weighted 100-Point Supervisor Evaluation Rubric (Auto vs Human Separated)

Aligned with `creatorOSTrainin/NewEra` & `process`:

| Criterion | Weight | Evaluator Type |
|---|---:|---|
| Character consistency | `20%` | Human supervisor (primary) + SHA/palette checks |
| Natural movement | `20%` | Automated kinematic critic + Human playback review |
| Story and direction | `15%` | Human supervisor |
| Visual quality | `15%` | Visual contact-sheet inspection + Human playback |
| Voice clarity | `10%` | Whisper sanity + Human listening review |
| Lip synchronization | `10%` | `MBP` closure / silence flap + Human review |
| Sound design | `5%` | `-16..-14 LUFS`, `<= -1.0 dBTP` + Human listening |
| Technical quality | `5%` | `creatoros/qa.py` 11-point FFmpeg QA |

**Critical rule:** Automated kinematic scores (`auto_score`, `0–100`) live strictly in their own column. `human_score` remains `NULL` until Pushp rates the actual video. Never populate `human_score` automatically!

---

## 3. Honesty Rules for Animation Claims

- Camera zoom / background pan over a static illustration **MUST NOT** be described as character animation.
- Procedural limited 2D animation MUST be described accurately as limited/rigged/procedural 2D — never misrepresented as hand-drawn sakuga or generative video diffusion.
- Single-view `3/4` torso rigs MUST explicitly note head/torso turnaround limitations until multi-view cut parts exist.

# CreatorOS — SceneForge Research & Learning Specification (`docs/SCENEFORGE_RESEARCH.md`)

**Programme:** Operation SceneForge (`exp/sceneforge`, branched from `docs/research-constitution @ cc7ed98`; `main` untouched @ `11226bd`)  
**Parent Standard:** `docs/CREATOROS_RESEARCH_CONSTITUTION.md` (`DEC-016` — mandatory two-video rule, 10-question educational standard, 10 completion gates)  
**Hardware / Budget:** Apple M4 MacBook Air (16 GB unified memory), local-first, `eco_4gb`, **₹0**, zero unauthorized large model downloads.

---

## 1. Engineering Objective & Existing Asset Audit

Build **`creatoros/sceneforge/`** as CreatorOS's reusable **environment, lighting, weather, and spatial-continuity subsystem** implementing **`creatoros.core.SceneForgeHook`** (zero circular dependencies, zero heavyweight game engines).

- **Existing verified assets reused (₹0, Apache-2.0):**
  - `experiments/motionforge/assets/bg_rooftop_wide.png` (wide rooftop parallax backdrop)
  - `experiments/motionforge/assets/pose_neutral.png` (Kavi grounded full-body sprite)
  - `experiments/motionforge_v/assets/mira_neutral_clean.png` (zero-halo Mira full-body sprite)
- **Previous gaps solved by SceneForge:**
  - Prior experiments hardcoded background paths, lighting tinting, rain arrays, and ground Y coordinates inside individual runner scripts (`run_mf4.py`, `build_lab_scene.py`, `one_hour_ring.py`).
  - No unified `SceneSpec` JSON library, no reusable time-of-day `LightRig` driving directional shadows + practical lamps + sky gradients together, no automated **spatial continuity validator** across cuts, and no SHA-256 **background layer caching**.

---

## 2. Experiment Learning Specification (Constitution §4 — All 8 Items)

1. **Learning objective:** Explain how reusable multi-plane procedural scenes, unified lighting rigs, single-field weather, and spatial continuity checks allow one animated character to step convincingly between worlds on a laptop without re-generating AI art for every frame.
2. **Prerequisite knowledge:** Basic familiarity with 2D layers (background, midground, character, foreground) — no graphics degree or programming needed.
3. **Core concepts:** Multi-plane parallax depth, directional lighting & contact shadows, unified wind/weather fields, time-of-day color grading, spatial continuity (ground lock + light consistency), and deterministic layer caching.
4. **New terminology (plain English):**
   - **Parallax:** Far things move slower than close things when the camera pans, creating instant 3D depth.
   - **Key Light & Rim Light:** Main light direction (like the sun) that casts shadows, plus a thin colored edge highlight separating characters from dark backdrops.
   - **Contact Shadow:** Dark soft oval right under a character's shoes so they feel planted on the ground instead of floating.
   - **Spatial Continuity:** Keeping ground height, shadow direction, and prop positions consistent from one camera shot to the next.
   - **Layer Cache:** Saving a pre-rendered background layer by content hash so you compute it once and reuse it across every frame.
5. **Practical demonstration:** Live `1080×1920` animated tour across **3 environments** (`rooftop_sunset`, `creatoros_lab`, `city_alley_rain`), live **7-preset lighting sweep**, live **weather toggle** (clear → dust → rain + lightning), and live **continuity check overlay** with Kavi and Mira planted on the exact ground plane.
6. **Expected learning outcome:** After watching Video B, viewers can explain why reusable scene graphs + consistent light/shadow rules beat regenerating full video frames with AI for every shot.
7. **Knowledge-check questions:**
   - Why do distant buildings drift slower than a foreground railing when a camera pans?
   - What instantly happens visually if a character's contact shadow points opposite to the sky's sun?
   - Why should rain slant and scarf drift read from the same wind value?
8. **Further investigation:** Future **DirectorForge** camera blocking over `SceneSpec` bounds, dynamic raymarched 2D normal-map lighting, and optional FLUX.2-generated matte layers cached in `AssetRegistry`.

---

## 3. Mandatory Two-Video Plan (Constitution §2)

- **Video A — Engineering Test / Demonstration (`SF-LAB.mp4` → `RS-0089`, `Non_Publishable/`, `HOLD`):** Live 3-environment parallax tour with Kavi & Mira, 7-preset lighting sweep, unified weather toggle, continuity validator HUD, and live cache-hit benchmark overlay (`30–36s`, `1080×1920`, `30 FPS`, `-14.8 LUFS`).
- **Video B — Educational Explanation (`SF-LAB_edu.mp4` → `RS-0090`, `RS_Main`, `ALLOW_PUBLIC`):** Standalone plain-English narrated video by **Kavi** (`kavi_kokoro_v1` / `am_puck` + VoiceForge Misaki IPA overrides + DP script-forced pill captions) answering all **10 required Constitution questions** with live benchmark bars and fixed warm-colored presenter badge (`45–65s`, `-14.6 LUFS`).

---

## 4. Ten Completion Gates Tracker (Constitution §5)

`IMPLEMENTED` · `AUTOMATED_TESTED` · `ENGINEERING_VIDEO_RENDERED` · `ENGINEERING_VIDEO_QA_PASSED` · `EDUCATIONAL_VIDEO_RENDERED` · `EDUCATIONAL_VIDEO_QA_PASSED` · `LEARNING_MATERIAL_DOCUMENTED` · `METADATA_VALIDATED` · `GOOGLE_DRIVE_SYNCED` · `FINAL_ARCHIVE_VERIFIED` — all tracked honestly in `experiments/sceneforge/RESULTS.md` upon completion.

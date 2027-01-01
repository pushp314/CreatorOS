# Facial Animation Architecture (`docs/FACIAL_ANIMATION_ARCHITECTURE.md`)

**Programme:** MotionForge V (`EXP-41`, `EXP-50`)  
**Principle:** Character-agnostic, declarative JSON configs, pure Python/NumPy/OpenCV, zero heavyweight game engines, zero unauthorized model downloads.

---

## 1. Three-Approach Evaluation (`EXP-41`)

| Criterion | A. Static Sprite Switching | B. Parameterized 2D Deformation + Layered Cel Overlays *(Selected)* | C. Full Dense Morph Mesh |
|---|---|---|---|
| Visual quality | Clean per mood, stiff transitions | Crisp anime linework + continuous smooth blending + micro-edits | Smooth warps, prone to smeared eyes/ink |
| Memory per character | High (15× full sprites) | **Minimal (`~0.12 MB` single head RGBA + JSON)** | Medium (mesh topology + morph targets) |
| Render cost (M4 CPU) | Very low | **Low (`~1–3 ms/head` with jaw/cheek remap)** | Higher (`cv2.remap`/tri rasterization) |
| Expression variety | Fixed discrete set | **Continuous infinite blends + asymmetry** | Continuous |
| Character consistency | Risk of AI drift across 15 edits | **100% locked base artwork** | High unless warp distorts nose/jaw |
| Reusability | Must regenerate per character | **1 JSON anchor file per character (`kavi`, `mira`, …)** | Per-head manual triangulation |

**Decision:** Combine **Approach B (parameterized layered cel overlays for brows, eyelids, pupils, blush, and 9 viseme mouths)** with a **lightweight localized jaw/cheek affine vertical remap** (from Approach C) strictly below the cheekbones — delivering expressive jaw movement without ever smearing anime eyes or hair spikes!

---

## 2. Reusable 14-Controller Facial Interface (`FacialController`)

1. `brow_l_y`, `brow_r_y` (`-1..+1` raise/lower) & `brow_l_tilt`, `brow_r_tilt` (`-25..+25°`)
2. `lid_upper_l`, `lid_upper_r` (`0..1` close/blink/squint) & `lid_lower_l`, `lid_lower_r` (`0..1` happy cheek push)
3. `eye_open_l`, `eye_open_r` (`0.7..1.35` widen/narrow)
4. `pupil_x`, `pupil_y` (`-1..+1` gaze direction inside sclera)
5. `mouth_open` (`0..1`), `mouth_width` (`0.4..1.35`), `mouth_curve` (`-1..+1` frown/smile)
6. `jaw_drop` (`0..1` localized lower-face vertical mesh displacement)
7. `cheek_blush` (`0..1`), `cheek_lift` (`0..1`)
8. `head_yaw_deg`, `head_roll_deg`, `head_pitch_deg` (applied cleanly on composite)

## 3. Pipeline Data Flow (`EXP-50`)

```text
Dialogue Script + Emotion Cues
  -> Audio Generation / Load (Kokoro-82M or Qwen3-TTS, Apache-2.0)
  -> DP Script-to-Whisper Alignment + espeak-ng IPA Phonemes
  -> 9-Viseme Coarticulated Track + Frame-Level Silence Gate (EXP-43)
  -> 6D Emotional State Controller (valence/arousal/confidence/tension/attention/engagement, EXP-44)
  -> 15-Preset Blendshape Expression Mixer (EXP-42)
  -> Deterministic Eye Gaze, Saccade, Blink & Microexpression Engine (EXP-45)
  -> Acting Pattern & Body/Head Gesture Coordinator (EXP-46)
  -> Priority-Resolved PerformanceTimeline (base < reaction < pattern < expr < viseme < blink)
  -> Renderer (Kavi / Mira / any FacialRigConfig) + AV Sync + 4-Track QA
```

## 4. Future Extension Points

- **VoiceForge:** Swap `prepare_mf5_audio.py` provider with upgraded emotion/prosody/multilingual TTS without touching `facial_rig.py`, `expressions.py`, or `acting_engine.py`.
- **SceneForge / DirectorForge:** Feed `PerformanceTimeline` snapshots straight into camera shot cuts (wide, OTS, close-up) inside `InteractiveScene`.
- **StoryForge / LearnForge:** Author dialogue turns & emotion beats declaratively in JSON.
- **SoundForge:** Attach breath/sigh/chuckle audio cues directly to emotional peak events.

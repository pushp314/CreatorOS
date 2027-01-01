# CreatorOS — Character Bible (`docs/CHARACTER_BIBLE.md`)

Reusable character specification for **Kavi**, CreatorOS's Render Sandbox R&D test rig and educational presenter. *(Architecture remains character-agnostic — any future character implements the same declarative rig/view/voice schema.)*

---

## 1. Kavi — Identity & Visual Design

- **Role:** Original protagonist & educational research presenter for **Render Sandbox** / **MotionForge** experiments.
- **Origin / License:** Generated locally using `mflux-community/flux2-klein-4b-mflux-q4` (**Apache-2.0**, `COMMERCIAL_SAFE`).
- **Baseline Source Sprite:** `experiments/motionforge/sprites/pose_neutral.png` (`342×859` RGBA) — 5 baseline poses archived in `experiments/motionforge/assets/` (`pose_neutral.png`, `pose_walk.png`, `pose_run.png`, `pose_jump.png`, `pose_land.png`).
- **Core Proportions (`rig_kavi.json`, unscaled px):**
  - `torso`: `248.0` · `neck`: `28.0` · `head`: `112.0`
  - `upper_arm`: `114.0` · `lower_arm`: `94.0` · `hand`: `66.0`
  - `thigh`: `158.0` · `shin`: `166.0` · `foot`: `86.0` · `ankle_to_sole`: `82.0`
  - Default render scale: `0.90` on `1080×1920` stage (`ground_y_px: 1460`)
- **Verified Color Palette (`experiments/motionforge_ii/parts/parts_meta.json`, RGB):**
  - Teal Jacket: `#1D737D` `(29, 115, 125)`
  - Dark Slate Pants: `#4F5157` `(79, 81, 87)`
  - Skin Tone: `#FEE7D2` `(254, 231, 210)`
  - Shoes: `#1F2A3B` `(31, 42, 59)`
  - Coral Scarf (simulated live via Verlet cloth — strip baked scarf on rig sprites!): `#F49880` `(244, 152, 128)`
- **Visual Rules:**
  - Never redesign Kavi unnecessarily across views/poses.
  - Back limbs (`*_l` in side/3-4 rig) slightly darkened (~9%) for clear depth readability.
  - Keep eyes unobstructed (do not draw black hair physics ribbons across face).
  - Coral scarf attaches **strictly** to evaluated `wb["torso"].end` (neck collar world coordinate), never an approximation.

---

## 2. Multi-View Rig Topology (`EXP-26`, MotionForge III)

- **Shared 17-bone hierarchy:** `root`, `pelvis`, `torso`, `neck`, `head`, `upper_arm_{l,r}`, `lower_arm_{l,r}`, `hand_{l,r}`, `upper_leg_{l,r}`, `lower_leg_{l,r}`, `foot_{l,r}`.
- **Supported views:** `front`, `three_quarter` (existing baseline), `side` (facing right; flip cleanly for left), `rear`.
- **Joint limits (`rig_kavi.json`):** `torso [-35, 48]`, `neck [-25, 25]`, `head [-32, 32]`, `upper_arm [55, 305]`, `lower_arm [-145, -2]`, `thigh [-88, 72]`, `knee [2, 148]`, `ankle [-135, -40]`.
- **Asset preservation:** Store raw generated multi-view sheets, alpha masks, editable anchor JSONs, seeds, exact prompts, and model identifiers under `experiments/motionforge_iii/assets/multiview/`.

---

## 3. Character Voice Profile (`EXP-30`, MotionForge III)

- **Selection Status:** **`[PROPOSED — PENDING FOUNDER LISTENING SIGN-OFF]`** `kokoro / am_puck` (`hexgrad/Kokoro-82M`, Apache-2.0, `6.07s` / `RTF 0.525`, **`WER 0.0714`**) selected over `kokoro / am_michael` (`WER 0.1429`, `"cutting and footsliding"`) and `qwen3_tts / aiden` (`19.09s`, `WER 0.1071`, mispronounced `"Kavi"` as `"Covey"`).
- **Verified `3/4` Head Anchors (`parts/head.png`, `164×170`):** `eye_l: [0.55, 0.515]`, `eye_r: [0.735, 0.515]`, `brow_l: [0.545, 0.438]`, `brow_r: [0.725, 0.445]`, `mouth: [0.655, 0.715]`, `eye_radius_norm: 0.064`, `mouth_width_norm: 0.145` (skin-masked overlay protects dark hair bangs!).
- **Multi-View Turnaround (`EXP-26`):** `front`, `three_quarter`, `side`, `rear` generated locally via `flux2-klein-4b-mflux-q4` `edit` (Apache-2.0, `71.9–73.4s/view`, `4.046 GB` MLX peak); honest hair hue warmth shift (cool blue-black → dark brown) and absent diagonal strap on `side`/`rear` logged in `RESULTS.md`.
- **Personality & Delivery:** Curious, warm, crisp, honest engineer-explainer — simple plain English, calm controlled pacing (`~0.98–1.05×`), zero robotic drone, zero exaggerated radio-hype, zero voice cloning or imitation of real people.
- **Technical Pronunciation Guide (TTS pre-normalization):**
  - `IK` → `"eye kay"` (or spell out `"inverse kinematics"` on first use)
  - `FK` → `"eff kay"` (or `"forward kinematics"`)
  - `LBS` → `"linear blend skinning"`
  - `px/f` → `"pixels per frame"`
  - `LUFS` → `"luffs"` · `dBTP` → `"decibels true peak"`
  - `FPS` → `"frames per second"` · `RSS` → `"megabytes of RAM"` (plain English!)
  - `FLUX.2` → `"Flux two"` · `RS-0031` → `"R S thirty-one"` (or omit ID inside hook, keep in description/title!)
- **Available Expression Set:** `neutral`, `happy`, `fear`, `anger`, `surprise`, `curiosity` (+ blinking, eye gaze direction, eyebrow tilt/raise, head nod/tilt).
- **Mouth Viseme Shapes:** `X` (closed/rest), `A` (wide open), `E` (mid spread), `I` (narrow bright), `O` (rounded), `U` (tight pursed), `M` (closed bilabial), `F` (lower lip tuck).

---

## 4. Mira — Original Secondary Courier (`EXP-35`, MotionForge IV)

- **Role:** Rooftop courier partner to Kavi in multi-character coordination and dialogue scenes (`MF4-D`, `MF4-I`).
- **Origin / License:** Generated locally using `mflux-community/flux2-klein-4b-mflux-q4` (`txt2img`, `seed=4201`, `60.81s`, `2.873 GB` MLX peak, **Apache-2.0**, `COMMERCIAL_SAFE`).
- **Asset:** `experiments/motionforge_iv/assets/mira/mira_neutral.png` (`260×879` RGBA, facing LEFT natively; flip horizontally when facing RIGHT) + `experiments/motionforge_iv/characters/mira/character.json`.
- **Palette:** Mustard-amber utility jacket `#D4A03D` `(212, 160, 61)`, indigo-slate cargo pants `#2E3A59`, short dark auburn ponytail, white scarf `#E9EEF2`, teal-grey sneakers `#2B3B47`.
- **Voice Profile (`[PROPOSED — PENDING FOUNDER LISTENING SIGN-OFF]`):** `kokoro / af_heart` (Apache-2.0, distinct from Kavi's `am_puck`).
- **Current Rig Scope (Honest Caveat):** Single neutral sprite puppet with grounded bob/tilt/breath + edge-trimmed outline + matched mustard-amber articulated forearm reach overlay. Multi-view turnaround (`front`, `side`, `rear`) and 14-part mesh cutting remain queued for MotionForge V.

---

## 5. Excluded Characters (DO NOT Mix With Render Sandbox)

- **Pip** (`WitLap / Pip Check`) — separate brand.
- **Veer & Kaal** (`Ash & Thunder`) — separate dark shonen IP.
- **Hero Ren** (`red-door-001` / `midnight-platform-001`) — legacy storytelling Short character (archived `RS-0006`/`RS-0007`).

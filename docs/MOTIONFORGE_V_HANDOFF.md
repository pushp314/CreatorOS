# MotionForge V Handoff — Facial Acting, Dialogue Cinematography & Multi-View Characters (`docs/MOTIONFORGE_V_HANDOFF.md`)

**Prepared from:** MotionForge IV (`exp/motionforge-iv`, Apple M4 16 GB, `eco_4gb`, ₹0 budget)  
**Target Programme:** MotionForge V — *Operation Expressive Performance & Multi-View Dialogue*

---

## 1. Ready Foundations Verified in MotionForge III–IV

| System | Status | Module | Readiness for MF5 |
|---|---|---|---|
| Declarative character packs | Verified | `experiments/motionforge_iii/character_pack.py` | Ready — extend schema with emotion blend weights & eyebrow/pupil layers |
| Multi-view Kavi (`front`/`3/4`/`side`/`rear`) | Verified (minor hue drift) | `experiments/motionforge_iii/assets/multiview/` | Ready — apply color-matching pass across views |
| 14-part LBS mesh + 240 Hz PBD cloth | Verified (`0.0%` scarf stretch) | `mesh_skin.py`, `secondary_physics.py` | Ready |
| World-lock IK locomotion | Verified (`0.295 px/f`) | `locomotion.py` | Ready |
| 6-expr + 8-viseme skin-masked face rig | Verified prototype | `voice_and_face.py` | Needs richer brows, gaze saccades, asymmetrical smiles, squash cheeks |
| Two distinct cached Apache-2.0 voices | Verified | Kokoro `am_puck` (Kavi) + `af_heart` (Mira) | Ready — also test `am_michael`, `bm_george`, `Qwen3-TTS 0.6B` emotional instruct |
| Script-forced clean subtitle alignment | Verified (MF4 upgrade) | `experiments/motionforge_iv/edu_composer_v4.py` | Ready — upgrade intra-segment timing via forced phoneme/energy alignment |
| Multi-character coordinator & atomic props | Verified | `multi_char.py`, `interaction.py` | Ready — extend to seated poses, props exchange arcs, eye-contact tracking |
| Collision, Rigid Bodies, A\*, XPBD, Weather | Verified | `experiments/motionforge_iv/` | Ready |
| Event-driven stereo audio + ducking | Verified (`<= -1.2 dBTP`) | `event_audio.py` | Ready — add subtle breath/sigh/room-reverb convolution beds |
| JSON `InteractiveScene` graph | Verified | `scene_graph.py` | Ready — add camera shot/cut tracks (wide, over-the-shoulder, close-up) |

---

## 2. Specific Gaps Blocking Cinematic Emotional Dialogue

1. **Mira multi-view & articulated parts:** Mira currently uses a single neutral sprite (`mira_neutral.png`, `260×879`) plus an articulated forearm reach overlay. Generate `front`, `side`, `rear` views and segment into 14 rig parts matching Kavi so two-character dialogue works in over-the-shoulder and close-up cuts.
2. **Neural lip-sync cache (`MuseTalk-1.5-q4`):** Local Hugging Face cache has only empty `refs/` (not usable offline). Keep 2D viseme rig as ₹0 baseline; evaluate whether an approved local download is warranted before MF5.
3. **Intra-segment word timing accuracy:** `edu_composer_v4.py` maps clean script words proportionally across Whisper's segment `[start, end]` bounds. Good for eliminating ASR typos, but a lightweight DP/edit-distance token matcher aligning Whisper tokens directly to script tokens will tighten mouth/caption sync on pauses and em-dashes.
4. **Emotional prosody & micro-expressions:** Add eyebrow arch asymmetry, lower-lid squint on happy/focus, pupil dilation/micro-saccades, head-nod/tilt reaction beats driven by speaker turn-taking, and listener gaze locking onto active speaker!
5. **Shot grammar / Camera cuts:** Extend `InteractiveScene` with declarative camera shot lists (establishing wide, speaker medium close-up, reaction close-up, two-shot, rule-of-thirds framing) plus subtle depth-of-field blur on background layer.

---

## 3. Recommended MotionForge V Scope (Local, ₹0, `eco_4gb`)

- Generate Mira multi-view pack (`front`, `side`, `rear`, `flux2-klein-4b-mflux-q4`, ~220s total, Apache-2.0).
- Implement DP token alignment (`align_script_to_whisper_dp`) replacing proportional intra-segment fallback.
- Build **listener-aware eye gaze + head turn** + **emotion curve keyframes** (`neutral`, `curiosity`, `happy`, `surprise`, `worry`, `determined`, `relief`) with blink suppression during shock/impact beats.
- Build **dialogue shot director** inside `InteractiveScene` (cuts synced cleanly to speaker pauses, J/L audio overlaps).
- Test local `Qwen3-TTS 0.6B` `instruct` emotion styles vs `Kokoro-82M` speed/pitch contours (keeping `<= 8 GB` Eco-Cap).
- Deliver a 45–60s two-character dramatic scene + educational breakdown suite, archived as `RS-0065+` following `PUBLICATION_POLICY.md`.

## 4. Non-Blocking External Dependencies

- Upload Manager Google Sheet (`1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg`) returns `404` to the local `gdrive` account (separate Apps Script account). Drive `Metadata/` + `Videos/` uploads remain verified by exact byte size.
- Live human listening & full-motion playback review remains required before declaring any aesthetic/audio milestone final.

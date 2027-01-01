# CreatorOS — Current State (`docs/CURRENT_STATE.md`)

**Date:** 2027-01-01  
**Active Branch:** `exp/motionforge-v` (isolated from `main`; created from `exp/motionforge-iv` @ `e959c8d`)  
**Stable Branch:** `main` / `origin/main` @ `11226bd6a633e67f19e317520a7b57655b9fb87e` (NOT merged)  
**Highest Allocated RS ID:** **`RS-0086`** (`RS-0001..RS-0069` synced on Drive; `RS-0070..RS-0086` local archived pending shared Drive quota reset; next available: **`RS-0087`**)

---

## 1. Verified Environment & Infrastructure

| Area | Verified State |
|---|---|
| **Git history** | `main`: `11226bd` · `exp/motionforge-ii`: `695c16b` → `96df763` · `exp/motionforge-iii`: `c6c05ae` (`RS-0031..RS-0046`) · `exp/motionforge-iv`: `e959c8d` (`RS-0047..RS-0064`) · `exp/motionforge-v`: MotionForge V commit (`RS-0065..RS-0086`) |
| **Hardware** | Apple M4 (`Mac16,13`), `10` cores (`4P + 6E`), `16 GiB` unified RAM, macOS `27.2.1`, AC power, `183 GiB` free SSD |
| **Python envs** | `.venv-core` (`loguru`, `faster-whisper 1.2.1`, `soundfile`, `PIL`, `numpy`) · `.venv-kokoro` (`kokoro 0.9.4`) · `.venv-qwen-tts` (`qwen_tts 0.1.1`) · `.venv-mflux` (`mlx 0.32.5`, `cv2 5.1.0`, `PIL`, `numpy`, `torch 2.16.0`; NO `loguru`/`soundfile`) |
| **Cached HF Models** | `flux2-klein-4b-mflux-q4` (Apache-2.0), `flux-1-schnell-mflux-q4` (Apache-2.0), `anima-turbo-mflux-q4` (NC), `Kokoro-82M` (Apache-2.0; `af_heart`, `am_michael`, `am_puck`, `bm_george`), `Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0), `Depth-Anything-V2-Small-hf` (Apache-2.0), `faster-whisper-small`/`tiny.en` (MIT), `BiRefNet_lite-ONNX`, `all-MiniLM-L6-v2` |
| **Incomplete cache** | `mlx-community--MuseTalk-1.5-q4` contains only empty `refs/` (NOT usable offline) |
| **Google Drive** | Main `RS` (`32` synced + `9` local-only pending quota): `Videos/` = `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`, `Metadata/` = `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`. `Non_Publishable/` (`37` synced + `8` local-only pending quota; 1 extra exact-size `RS-0067` dup untouched): root `1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4`, `Videos/` = `11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe`, `Metadata/` = `1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle` |
| **Disk footprint** | `output/`: `903M` (untouched) · `trainingdata/`: `54M` (untouched) · `assets/`: `21M` · `Render Sandbox/`: `535M` · `experiments/motionforge_v/`: `275M` (videos gitignored) |

---

## 2. Verified Capabilities

- **MotionForge III (`exp/motionforge-iii` @ `c6c05ae`, `RS-0031..RS-0046`):** Persistent memory + `memory_check.py`, `codev2.gs` `sandbox_publisher.py`, Kavi 4-view turnaround (`EXP-26`), LBS mesh skinning (`EXP-27`), world-lock IK (`0.295 px/f`, `EXP-28`), 240 Hz PBD cloth (`0.0%` stretch, `EXP-29`), Kokoro `am_puck` + 6-expr/8-viseme face rig (`EXP-30`), toggleable anime principles (`EXP-31`).
- **MotionForge IV (`exp/motionforge-iv` @ `e959c8d`, `RS-0047..RS-0064`):**
  - `collision.py` (`EXP-32`): AABB/Circle/Capsule/OBB/ConvexPoly SAT, `SpatialHashGrid` (`22.0×` speedup at 250 bodies, identical contacts), triggers, swept CCD (`TOI=0.583`).
  - `rigid_body.py` (`EXP-33`): 240 Hz Semi-Implicit Euler, sequential impulses, Coulomb friction, sleeping stacks, domino chain.
  - `interaction.py` (`EXP-34`): Single-owner prop locks, atomic `transfer()`, 2-bone arm IK (`0.0 px` coordinated vs `68.77 px` hardcoded drift).
  - `multi_char.py` + `Mira` (`EXP-35`): Original second character **Mira** (Apache-2.0, `kokoro/af_heart`, single neutral sprite + IK arm), `215.0 px` min separation, `0` invalid owners.
  - `navigation.py` (`EXP-36`): 8-connected octile A\*, dynamic replan (`<= 0.914 ms`), safe unreachable `WAIT`, 2-agent steering separation.
  - `env_physics.py` (`EXP-37`): XPBD (`0.786%` 150f / `1.161%` 420f) vs Damped Spring (`446.881%` 150f / `486.118%` 420f), flag/rope/sign/capsule-brushed curtain.
  - `weather.py` (`EXP-38`): Unified `SharedEnvironmentField`, 1,000 NumPy-pooled rain/leaves/dust particles (`0.0114 ms/f`) + puddle ripples.
  - `event_audio.py` (`EXP-39`): Original procedural stereo material SFX (`concrete`, `wood`, `metal`, `door`, `water`, `handoff`) + ducked multi-voice dialogue (`<= -1.3 dBTP`).
  - `scene_graph.py` + `MF4-I` (`EXP-40`): JSON `InteractiveScene` (`scenes/rooftop_delivery.json`), *"The Rooftop Delivery"* (`28.0s`, `am_puck` + `af_heart`).
  - `edu_composer_v4.py`: **Script-forced subtitle display alignment** — **0 Whisper ASR typos** across all 9 educational videos (`RS-0048..RS-0064`).
- **MotionForge V (`exp/motionforge-v`, `RS-0065..RS-0086`):**
  - `clean_mira_and_configs.py`: Fixed `int16` luminance overflow to `int32` + connected-component white-blob removal (`4,057` head / `20,313` body px removed on Mira); exact 0.1-grid anchors (`configs/kavi_face.json`, `configs/mira_face.json`).
  - `facial_rig.py` (`EXP-41`): 14-channel character-agnostic `FacialController` + localized jaw warp — **`0.965 / 2.029 / 3.754 / 7.306 ms/f`** (`1,036.0 / 492.9 / 266.4 / 136.9 FPS` CPU-only for `1 / 2 / 4 / 8` rigs).
  - `expressions.py` (`EXP-42`): 15 presets × continuous `0..1` intensity + cubic/spring `ExpressionMixer` (`1.65–9.14 µs/update`, `max_frame_jump=0.2255` single bench / `0.3666` 15-preset reel).
  - `lip_sync.py` (`EXP-43`): Local `espeak-ng 1.52.0 -q --ipa` → 9 visemes (`X, MBP, FV, TH, LT, EE, AA, OH, OO`), `align_script_to_whisper_dp()` (`0` ASR typos across all `11` edu sheets), **`0.0%` silence flap, `100.0%` `MBP` closure, `9` active visemes** (vs `loop` `81.02%` silence flap / `5` shapes).
  - `emotion_engine.py` (`EXP-44`), `eye_behavior.py` (`EXP-45`), `acting_engine.py` (`EXP-46/50`), `dialogue_perf.py` (`EXP-47/48/49`): 6D smoothed emotion arcs, saccades/asymmetric blinks/eye-leads-head lag, 7-layer priority stack, 10 delayed listening states (`mouth=0.0`), 9 dialogue scenarios + overlap guard.
  - `prepare_mf5_audio.py` (`EXP-47`): Honest Apache-2.0 synthesis comparison (`kokoro/am_puck` `4.52s` pacing-only vs `qwen3_tts/aiden` `12.44s` `instruct` emotion conditioning).
  - Flagship `MF5-K` (*The Explanation*, `RS-0085`/`RS-0086`): `36.27s`, 6 alternating `am_puck`/`af_heart` turns, **`0` overlaps**, **`0` dual-mouth-open frames**, `-15.0 LUFS`, `-2.5 dBTP`, `0.269 GB` RSS, `cool`.
  - Archive/QA: `22/22` rendered & automated QA passed (`RS-0065..RS-0086`); `RS-0065..RS-0069` `SYNCED`, `RS-0070..RS-0086` local archived pending shared Drive quota reset (`403 RATE_LIMIT_EXCEEDED`).

---

## 3. Open Defects & Next Steps (See `docs/VOICEFORGE_HANDOFF.md` & `docs/MOTIONFORGE_VI_HANDOFF.md`)

1. **Drive sync paused at `RS-0069` (shared OAuth quota `project_number:282635748054`, `403 RATE_LIMIT_EXCEEDED`):** Resume `RS-0070..RS-0086` with `PYTHONPATH=. .venv-core/bin/python -m experiments.motionforge_v.archive_mf5 --skip-remote-check`. Extra exact-size `RS-0067` copy (`1LcQCve53jGvKCTjCMwX9EpHbX7GpNv7r`, `4,614,496` B) left untouched for manual UI trash.
2. **Human listening & full-playback QA pending** across `RS-0032..RS-0086`.
3. **Upload Manager Sheet access (`404`):** Local `gdrive` CLI cannot read the Apps Script sheet; Drive files are `SYNCED`, not yet confirmed `PUBLISHED`.
4. **MF5 minor visual/metric caveats:** `MF5-B` reached `max_frame_jump=0.3666` on the fast 15-preset reel midpoint (vs `0.2255` single-transition bench cited in `MF5-B_edu`); `MF5-A_edu` / `MF5-D_edu` card headings clip slightly (`"Without Red"`, `"Nervous at O"`); `MF5-C` raw is `9.475s` (routed cleanly to `Non_Publishable/`).
5. **Prior MF4 polish items:** Mira multi-view/articulated parts; `MF4-I` crate push lag, XPBD flag rounded tube, `MF4-C` torso lean visual rotation.
6. **Legacy metadata warnings (`12`):** Historical `RS-0005`, `RS-0008..0012`, `RS-0017` kept untouched.
7. **MuseTalk cache empty:** Local 2D hybrid rig remains the ₹0 active baseline.

# CreatorOS — Current State (`docs/CURRENT_STATE.md`)

**Date:** 2027-01-01  
**Active Branch:** `exp/motionforge-iv` (isolated from `main`; created from `exp/motionforge-iii` @ `c6c05ae`)  
**Stable Branch:** `main` / `origin/main` @ `11226bd6a633e67f19e317520a7b57655b9fb87e` (NOT merged)  
**Highest Allocated RS ID:** **`RS-0064`** (local & Drive synced; next available: **`RS-0065`**)

---

## 1. Verified Environment & Infrastructure

| Area | Verified State |
|---|---|
| **Git history** | `main`: `11226bd` · `exp/motionforge-ii`: `695c16b` → `96df763` · `exp/motionforge-iii`: `c6c05ae` (`RS-0031..RS-0046`) · `exp/motionforge-iv`: MotionForge IV commit pending (`RS-0047..RS-0064`) |
| **Hardware** | Apple M4 (`Mac16,13`), `10` cores (`4P + 6E`), `16 GiB` unified RAM, macOS `27.2.1`, AC power, `183 GiB` free SSD |
| **Python envs** | `.venv-core` (`loguru`, `faster-whisper 1.2.1`, `soundfile`, `PIL`, `numpy`) · `.venv-kokoro` (`kokoro 0.9.4`) · `.venv-qwen-tts` (`qwen_tts 0.1.1`) · `.venv-mflux` (`mlx 0.32.5`, `cv2 5.1.0`, `PIL`, `numpy`, `torch 2.16.0`; NO `loguru`/`soundfile`) |
| **Cached HF Models** | `flux2-klein-4b-mflux-q4` (Apache-2.0), `flux-1-schnell-mflux-q4` (Apache-2.0), `anima-turbo-mflux-q4` (NC), `Kokoro-82M` (Apache-2.0; `af_heart`, `am_michael`, `am_puck`, `bm_george`), `Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0), `Depth-Anything-V2-Small-hf` (Apache-2.0), `faster-whisper-small`/`tiny.en` (MIT), `BiRefNet_lite-ONNX`, `all-MiniLM-L6-v2` |
| **Incomplete cache** | `mlx-community--MuseTalk-1.5-q4` contains only empty `refs/` (NOT usable offline) |
| **Google Drive** | Main `RS` (`30` videos + `30` JSONs): `Videos/` = `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`, `Metadata/` = `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`. `Non_Publishable/` (`34` videos + `34` JSONs): root `1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4`, `Videos/` = `11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe`, `Metadata/` = `1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle` |
| **Disk footprint** | `output/`: `903M` (untouched) · `trainingdata/`: `54M` (untouched) · `assets/`: `21M` · `Render Sandbox/`: `175M` · `experiments/motionforge_iv/`: `3.9M` |

---

## 2. Verified Capabilities

- **MotionForge III (`exp/motionforge-iii` @ `c6c05ae`, `RS-0031..RS-0046`):** Persistent memory + `memory_check.py`, `codev2.gs` `sandbox_publisher.py`, Kavi 4-view turnaround (`EXP-26`), LBS mesh skinning (`EXP-27`), world-lock IK (`0.295 px/f`, `EXP-28`), 240 Hz PBD cloth (`0.0%` stretch, `EXP-29`), Kokoro `am_puck` + 6-expr/8-viseme face rig (`EXP-30`), toggleable anime principles (`EXP-31`).
- **MotionForge IV (`exp/motionforge-iv`, `RS-0047..RS-0064`):**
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

---

## 3. Open Defects & Next Steps (See `docs/MOTIONFORGE_V_HANDOFF.md`)

1. **Human listening & full-playback QA pending** across `RS-0032..RS-0064`.
2. **Upload Manager Sheet access (`404`):** Local `gdrive` CLI cannot read the Apps Script sheet; Drive files are `SYNCED`, not yet confirmed `PUBLISHED`.
3. **Mira multi-view & articulated parts:** Currently single neutral sprite + IK reach sleeve.
4. **`MF4-I` visual polish:** Crate lagged behind Kavi during push; XPBD flag drawn as rounded coral tube; `MF4-C` torso lean computed numerically but not visually rotated on drawn torso sprite.
5. **Intra-segment word timing:** `edu_composer_v4.py` uses proportional character-length weighting inside Whisper segment spans; upgrade to DP token alignment in MotionForge V.
6. **Legacy metadata warnings (`12`):** Historical `RS-0005`, `RS-0008..0012`, `RS-0017` kept untouched.
7. **MuseTalk cache empty:** Local 2D viseme rig remains active baseline.

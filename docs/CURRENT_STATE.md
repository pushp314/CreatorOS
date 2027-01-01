# CreatorOS — Current State (`docs/CURRENT_STATE.md`)

**Date:** 2027-01-01  
**Active Branch:** `exp/motionforge-iii` (isolated from `main`; created from `exp/motionforge-ii` @ `96df763`)  
**Stable Branch:** `main` / `origin/main` @ `11226bd6a633e67f19e317520a7b57655b9fb87e` (NOT merged)  
**Highest Allocated RS ID:** `RS-0046` (local & Drive synced; next available: **`RS-0047`**)

---

## 1. Verified Phase 0 Ground Truth

| Area | Verified State |
|---|---|
| **Git history** | `main`: `11226bd` · `exp/motionforge-ii`: `93c7da3` (MF2 v1) → `695c16b` (MF2 Corrective) → `96df763` (`sandbox_narrator.py` + tests) |
| **Working tree** | Clean on `exp/motionforge-iii` at branch creation (`GGKEY_FPDCTLD7HBY_frontcover.jpg` deletion already committed in earlier history; `trainingdata/` preserved untouched) |
| **Hardware** | Apple M4 (`Mac16,13`), `10` cores (`4P + 6E`), `16 GiB` unified RAM, macOS `27.2.1`, `184 GiB` free SSD |
| **Python envs** | `.venv-core` (`numpy 2.4.6`, `PIL 13.0.0`, `soundfile 0.14.0`, `loguru`, `faster-whisper 1.2.1`), `.venv-kokoro` (`kokoro 0.9.4`, `torch 2.16.0`), `.venv-qwen-tts` (`qwen_tts 0.1.1`, `torch 2.16.0`, `mps: True`, manual PyTorch / no `flash-attn`), `.venv-mflux` (`mlx 0.32.5`, `cv2 5.1.0`, `numpy 2.4.6`, `PIL 13.0.0`, `torch 2.16.0`, NO `loguru`/`soundfile`) |
| **Cached HF Models** | `flux2-klein-4b-mflux-q4` (Apache-2.0), `flux-1-schnell-mflux-q4` (Apache-2.0), `anima-turbo-mflux-q4` (NC!), `Kokoro-82M` (Apache-2.0; voices `af_heart`, `am_michael`, `am_puck`, `bm_george`), `Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0, full weights verified), `Depth-Anything-V2-Small-hf` (Apache-2.0), `faster-whisper-small`/`tiny.en` (MIT), `BiRefNet_lite-ONNX`, `all-MiniLM-L6-v2` |
| **Incomplete cache** | `mlx-community--MuseTalk-1.5-q4` contains **only** an empty `refs/` directory (NO weights / NO snapshots — NOT usable offline without downloading!) |
| **Existing unit tests** | `.venv-core`: `10/10` PASS (`test_render_sandbox`, `test_sandbox_publisher`, `test_sandbox_narrator` in `0.519s`) · `.venv-mflux`: `test_motionforge_ii` PASS (note: running all tests under `.venv-mflux` errors on `test_sandbox_narrator` due to missing `loguru` in `.venv-mflux`) |
| **Google Drive** | Main `RS` (`13` videos + `13` JSONs): `Videos/` = `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`, `Metadata/` = `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`. `Non_Publishable/` (`17` videos + `17` JSONs): root `1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4`, `Videos/` = `11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe`, `Metadata/` = `1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle` |
| **Disk footprint** | `output/`: `903M` (untouched) · `trainingdata/`: `54M` (untouched) · `experiments/`: `28M` · `Render Sandbox/`: `444K` (local duplicate MP4s cleaned after Drive verification, `280.64 MB` freed earlier) |

---

## 2. Known Defects & Contradictions Found in Phase 0

1. **`sandbox_publisher.py` contract drift vs `codev2.gs`:** `sandbox_publisher.py` still cites `codev1.gs`, restricts `ALLOWED_UPLOAD_POLICIES` to `{"READY", "HOLD"}` (missing `"ALLOW_PUBLIC"`!), and `inspect_highest_experiment_num()` does not yet scan `Non_Publishable/` when calculating the next monotonic RS ID. *(Fixing in Phase 1 on `exp/motionforge-iii`.)*
2. **`tts_client.py` missing `qwen3_tts` worker:** `creatoros/tts_client.py` raises `TTSError("Unsupported local provider in Step 2: qwen3_tts")` even though `Qwen3-TTS-12Hz-0.6B-CustomVoice` is cached and `.venv-qwen-tts` imports cleanly. *(Adding worker in MotionForge III Phase 8 `EXP-30`.)*
3. **Scarf anchor & `t=10.90s` spike (`corrective_engine.py` / `run_corrective.py`):** `collar_xy` was approximated from `stand_hip_h` instead of actual evaluated crouched `wb["torso"].end`, causing the Verlet scarf to spike above Kavi's head during landing crouch (`MF2-F` `t=10.90s`). *(Fixing in Phase 3.)*
4. **MF2-C stance foot sliding (`6.078 px/f`):** `CorrectiveLocomotionRig` computes relative foot target offsets instead of persistent world-space locked stance foot targets during contact, leaving `6.078 px/f` slide. *(Phase 3 + Phase 6 `EXP-28` target `<= 1.216 px/f`.)*
5. **Treadmill vs world-space slide metric inflation:** Stationary-root runs (`MF2-B`, `MF2-E`, `MF2-F`) hold `vx=0`, so raw world-space foot delta reports `~21.5–22.7 px/f` (conflating belt speed with foot slip). *(Separating treadmill vs translating metrics in Phase 3.)*
6. **Single-view `3/4` torso/head sprite:** Used during side-profile runs without side/front/rear view assets. *(Phase 4 `EXP-26`.)*
7. **Audio peak on `MF2-A`:** `true_peak_dbfs = -0.9 dBFS` (0.1 dB above strict `-1.0 dBTP` target). *(Fixing in Phase 3.)*
8. **L/R thigh correlation across blended states:** Overall `-0.36` mixes idle/transitions with walk/run/sprint (reference FK port is `-1.000`). Measure per steady state separately in Phase 3.
9. **Upload Manager Sheet access:** `1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg` returns `404` to the local `gdrive` account (owned/shared on separate Apps Script account). Cannot inspect Upload Queue Sheet directly from CLI.
10. **Legacy JSON metadata vs `codev2.gs`:** `RS-0008`–`RS-0012` carry `"READY"` + `"COMMERCIAL_SAFE_WITH_CONDITIONS"` (fails `codev2.gs` `/^COMMERCIAL_SAFE(?:\s|$)/` regex); `RS-0017` carries `"READY"`. All are either in `Non_Publishable/` or grandfathered; do NOT modify historical entries unless authorized.
11. **Missing dedicated Render Sandbox logo image:** No logo PNG/SVG exists in `assets/`; cyan/amber typographic branding (`#47D8DC` / `#FFBD59` on `#101C25`) is used consistently.

---

## 3. Active Milestone Progress (MotionForge III — Complete!)

- [x] Phase 0 — Ground truth verified, branch `exp/motionforge-iii` created.
- [x] Phase 1 — Persistent project memory (`AGENTS.md`, `PROJECT_MEMORY.md`, 8 `docs/*.md`), `creatoros/memory_check.py`, `sandbox_publisher.py` aligned to `codev2.gs`.
- [x] Phase 2–3 — Regression fixes verified (`0.0%` scarf stretch, `0.0 px` bone error/ground pen, `<= -2.4 dBTP` audio, separated treadmill/world metrics, `tests/test_motionforge_iii.py` 5/5 PASS).
- [x] Phase 4–9 — `EXP-26` (4-view Kavi turnaround), `EXP-27` (4-panel LBS mesh skinning), `EXP-28` (`0.295 px/f` world-lock IK, `-95.1%` vs MF2-C), `EXP-29` (240 Hz PBD cloth/hair/hem + torso capsule), `EXP-30` (3-way TTS benchmark + skin-masked 8-viseme rig), `EXP-31` (toggleable anime principles layer).
- [x] Phase 10–12 — 8 raw benchmarks (`MF3-A`..`MF3-H`) + 8 narrated, subtitled educational twins (`45.0–55.3s`, `-14.6..-14.7 LUFS`, `-2.3..-2.4 dBTP`, 16/16 `11/11` technical QA) + sheets/strips/plots/sidecars/`RESULTS.md`.
- [x] Phase 13–16 — 16/16 archived & Drive-synced (`RS-0031..RS-0046`: 8 raw → `Non_Publishable/`, 8 edu → main `RS` `ALLOW_PUBLIC`), read-only storage audit proposal recorded, ready to commit on `exp/motionforge-iii`.

### Open Polish Items for MotionForge IV
- Script-forced subtitle display text (keep Whisper strictly for timestamps to remove ASR typos like `"Cavie"`, `"QN3TTS"`, `"without her bulge"`).
- Cut `front`/`side`/`rear` Kavi turnaround sprites into multi-view 14-part meshes; reconcile cool blue-black vs warm brown hair hue + diagonal strap.
- Resolve 1 inverted inner-crease triangle at `>90°` LBS knee bend (`MF3-C`).
- Reduce tiny backward hair tuft visibility during `MF3-H` sprint.
- Human listening + full live-playback QA sign-off across `RS-0032..RS-0046`.
- Local `gdrive` account still lacks access to Upload Manager Sheet (`404`).

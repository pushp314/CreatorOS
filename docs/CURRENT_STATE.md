# CreatorOS — Current State (`docs/CURRENT_STATE.md`)

**Date:** 2027-01-02  
**Active Branch:** `exp/continuityforge` (isolated from `main`; created from `exp/stickman-fight @ 682ee53`)  
**Stable Branch:** `main` / `origin/main` @ `11226bd6a633e67f19e317520a7b57655b9fb87e` (NOT merged)  
**Highest Allocated RS ID:** **`RS-0098`** (**`98/98` synced on Drive**; next available: **`RS-0099`**)

---

## 1. Verified Environment & Infrastructure

| Area | Verified State |
|---|---|
| **Git history** | `main`: `11226bd` · `exp/motionforge-ii..v` · `exp/voiceforge`: `41f1cf7` · `docs/research-constitution`: `cc7ed98` · `exp/sceneforge`: `43f1a2c` · `exp/freecanvas`: `5824487` · `exp/animeforge-genesis`: `e5a6fec` · `exp/stickman-fight`: `682ee53` · `exp/continuityforge`: HEAD (`RS-0097..RS-0098`) |
| **Hardware** | Apple M4 (`Mac16,13`), `10` cores (`4P + 6E`), `16 GiB` unified RAM, macOS `27.2.1`, AC power, `177 GiB` free SSD |
| **Python envs** | `.venv-core` (`loguru`, `faster-whisper 1.2.1`, `soundfile`, `PIL`, `numpy`) · `.venv-kokoro` (`kokoro 0.9.4`) · `.venv-qwen-tts` (`qwen_tts 0.1.1`) · `.venv-mflux` (`mlx 0.32.5`, `cv2 5.1.0`, `PIL`, `numpy`, `torch 2.16.0`; NO `loguru`/`soundfile`) |
| **Cached HF Models** | `flux2-klein-4b-mflux-q4` (Apache-2.0), `flux-1-schnell-mflux-q4` (Apache-2.0), `anima-turbo-mflux-q4` (NC), `Kokoro-82M` (Apache-2.0; `af_heart`, `am_michael`, `am_puck`, `bm_george`, **`hf_alpha` HI, `hm_omega` HI**), `Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0), `Depth-Anything-V2-Small-hf` (Apache-2.0), `faster-whisper-small`/`tiny.en` (MIT), `BiRefNet_lite-ONNX`, `all-MiniLM-L6-v2` |
| **Incomplete cache** | `mlx-community--MuseTalk-1.5-q4` (empty `refs/`), `Systran--faster-whisper-small` (`256 MB` `.incomplete` blob — NOT usable offline) |
| **Google Drive** | **`98/98` synced** via `rclone:gdrive-personal` (₹0). Main `RS`: `47` meta / `47` vid (`1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`, `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`). `Non_Publishable/`: `51` meta / `52` vid (incl. 1 untouched exact `RS-0067` dup `1LcQCve53jGvKCTjCMwX9EpHbX7GpNv7r`). |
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
  - Archive/QA: `22/22` rendered, automated QA passed, `11/11` edu publication audit passed (`0` `<`/`>` chars), **`22/22` `SYNCED` on Drive** (`RS-0065..RS-0086`; `memory_check`: `errors=0, warnings=12` legacy only).
- **Operation VoiceForge & CreatorOS Core (`exp/voiceforge`, `RS-0087..RS-0088`):**
  - `creatoros/core/` (6 stdlib-only modules): `CharacterRegistry`, `AssetRegistry` (SHA-256), `EventBus` (10 standard events), `TimelineEngine` (7 tracks), `ResourceManager`, subsystem `Protocol` hooks (`6/6` tests PASS).
  - `creatoros/voiceforge/` (`VF-02..VF-10`, `7/7` tests PASS): versioned `CharacterVoiceProfile`, `PronunciationEngine` (Kokoro Misaki inline IPA vs Qwen plain respelling — **`VF-03` blind WER `0.5625 → 0.3750`**), `PROSODY_PRESETS`, 10-emotion honest matrix, `DialogueDirector` (cancel/recovery/overlap guard), `AudioEnhancer` (raw preserved separately from mastered), cached lang-aware `espeak-ng` 9-viseme bridge (`soundfile` lazy-imported), `multilingual.py`, `VoiceForgeEngine`.
  - Worker upgrades: `tts_worker_kokoro.py` (`HF_HUB_OFFLINE=1`, RSS/phoneme telemetry) + `tts_worker_qwen.py` (warm per-segment `speaker`/`instruct`/`language`, removed crude `np.interp` pitch warp).
  - Benchmarks (`results/vf_benchmarks.json`): `Kokoro` `RTF 0.063–0.157`, `WER 0.0000`, `1.0000` repeat cosine, `0.0 MB` swap delta; `Qwen3-TTS` `RTF 2.559–2.779`, `10/10` native `instruct` emotions `WER 0.000`; German `de_probe.wav` synthesized (`6.16s`).
  - Integrated Demo (*Inside the CreatorOS Laboratory*, `RS-0087`/`RS-0088`, both `SYNCED`): `VF-LAB.mp4` (`58.46s`, `0` overlaps, `0` dual-mouth-open, `-14.9 LUFS` / `-2.3 dBTP`, `0.0%` flap, `100%` `MBP`, `5.13–11.9 ms` lag, `BGRA2RGBA` fixed!) + `VF-LAB_edu.mp4` (`67.0s`, `-14.6 LUFS` / `-2.4 dBTP`, `72.8%` talking frames, live RTF bars, `0` ASR typos).
  - Tests: **`47/47` PASS** (`26/26` `.venv-core` + `21/21` `.venv-mflux` MF2–MF5 regressions).
- **Operation SceneForge (`exp/sceneforge`, `RS-0089..RS-0090`):**
  - `creatoros/sceneforge/` (6 modules implementing `creatoros.core.SceneForgeHook`): `schema.py`, `lighting.py` (7 presets w/ directional contact shadows), `weather.py` (unified `WindField`, pooled particles, lightning), `library.py` (`rooftop_sunset`, `creatoros_lab`, `city_alley_rain`), `continuity.py` (`0.060 ms`, catches `ground_drift` & `light_flip`), `composer.py` (SHA-256 layer cache).
  - Benchmarks (`results/sf_benchmarks.json`): `creatoros_lab` **`25.4 ms/f` (`39.4 FPS`)**, `rooftop_sunset` **`35.4 ms/f` (`28.3 FPS`, `2.41×`)**, `city_alley_rain` **`49.0 ms/f` (`20.4 FPS`, `3.82×`)**; live demo cache **`2,201/19` hits (`99.14%`)**.
  - Two-Video Deliverables (`RS-0089`/`RS-0090`, both `SYNCED`): `SF-LAB.mp4` (`32.0s`, `-15.1 LUFS` / `-7.3 dBTP`, `11/11` QA PASS) + `SF-LAB_edu.mp4` (`68.53s`, `-14.6 LUFS` / `-2.4 dBTP`, 10/10 Constitution questions, warm `BGRA2RGBA` Kavi badge fixed, `11/11` QA PASS).
- **Project FreeCanvas (`exp/freecanvas`, `RS-0091..RS-0092`):**
  - Original vertical supernatural anime short ***THE LAST BELL (Aakhiri Ghanti)*** (`72.00s`, `1080×1920`, `30 FPS`, `51.18 MiB`, `244.35s` render @ `8.84 FPS`, `-14.6 LUFS` / `-2.3 dBTP`, `11/11` auto QA PASS, **`RS-0091`** `Non_Publishable/` `HOLD`).
  - Custom **Luminous Ukiyo-Noir** 2D cel-shaded procedural engine (`anime_art.py`, `render_film.py`): 10 distinct shots, analytical 2-bone IK, 10-node scarf waves, swinging bronze bell, wagasa umbrella-blade, parabolic gravity leap, `pour`/`freeze`/`arrows` pooled rain, 2-frame B&W/white impact flashes, diagonal manga split-screen, sculpted kintsugi fox-mask, cliffhanger shadow eyes, centered title card, clean `thumbnail.jpg`.
  - 3-voice Hinglish cast (`kokoro/af_heart` Rhea, `kokoro/bm_george` + cave echo Bell Echo, `qwen3_tts/ryan` warm `instruct` Dev) + original 48 kHz NumPy DSP score/SFX (`sound_design.py`, FM bronze bell, koto, taiko, rain bed) + English `.srt` & burned-in subs.
  - Separate Kavi-narrated educational breakdown (`FreeCanvas_EDU.mp4`, `59.667s`, `30.87 MiB`, `114.72s` render, `-14.6 LUFS` / `-2.4 dBTP`, `131` DP-aligned words, `11/11` auto QA PASS, **`RS-0092`** `RS_Main` `ALLOW_PUBLIC`).
  - Editable source archive `experiments/freecanvas/FreeCanvas_Source.zip` (`50,077` B, `15` source/config/report files). Honest caveat: phonetic English-trained TTS for Hinglish (no local Hindi weights cached); human listening/full-motion QA pending.
- **Operation AnimeForge Genesis (`exp/animeforge-genesis`, `RS-0093..RS-0094`):**
  - Docs: `docs/{ANIMEFORGE_AUDIT,LEARNING_MEMORY,ANIMATION_STANDARDS,PRODUCTION_RULES}.md` (single `docs/EXPERIMENT_REGISTRY.md` preserved).
  - Subsystems: `creatoros/animeforge/{schema,skill_library,walk_engine,critic}.py` + `creatoros/learnforge/{store,loop}.py` (`trainingdata/animeforge/learnforge.sqlite`, JSONL export, 10 foundational curriculum skills) + `tests/test_animeforge.py` (`4/4` PASS).
  - Bounded walking loop (`AF-WALK-00..10`, `30s`, `360×640 @ 15 FPS` previews): **`12.19 → 95.01/100`** (`AF-WALK-08`), foot slide **`11.89 → 0.00 px/f`**, ground pen **`19.8 → 0.0 px`**, knee vel **`50.6 → 12.6°/f`**, stop jump **`103.0 → 1.2 px`**, defects **`6 → 0`**; rejected `AF-WALK-03/06/09/10` cleanly.
  - Skill transfer (`T1..T4` **`all_passed=True`**): promoted **`skill_library/locomotion/walk.json` v1.0.0** (`T1` Taro `+18%` legs `94.46`, `T2` speeds `93.84/95.01/92.34` w/ mild `knee_pop_snap` at `240 px/s`, `T3` SceneForge `city_alley_rain` `94.27`, `T4` `idle→walk→stop` Kavi `93.01` / Taro `93.47`).
  - Deliverables: `AF-GENESIS-RAW.mp4` (`42.0s`, `-16.9 LUFS`, `RS-0093` `NP`/`HOLD`), standalone `AF-SCENE-SIGNAL.mp4` (`14.0s`, `-14.4 LUFS`, `11/11` QA PASS), `AF-GENESIS_edu.mp4` (`99.433s`, 10/10 questions, `-14.6 LUFS`, `-2.4 dBTP`, `RS-0094` `RS_Main`/`ALLOW_PUBLIC`). Not neural network training; human QA pending.
- **FLUX.2 Stickman Fight (`exp/stickman-fight`, `RS-0095..RS-0096`):**
  - Hybrid local `mflux-community/flux2-klein-4b-mflux-q4` (`arena_bg.png` + `keyframe_clash.png`, `3.18 GB` peak MLX, `1m28s`, Apache-2.0, zero downloads) + procedural 2-bone IK stickman fight (`Kaze vs Kira`, `15.0s`, `17.82s` render, hit-stops, B&W impact frames, smear crescents, dust skids, `-15.6 LUFS` / `-1.4 dBTP`, `11/11` auto QA PASS, **`RS-0095`** `NP`/`HOLD`).
  - Separate 10-question Kavi EDU breakdown (`STICKMAN-FIGHT_edu.mp4`, `92.233s`, `-14.6 LUFS` / `-2.2 dBTP`, `11/11` auto QA PASS, **`RS-0096`** `RS_Main`/`ALLOW_PUBLIC`). Human playback/listening QA pending.
- **Operation ContinuityForge I (`exp/continuityforge`, `RS-0097..RS-0098`):**
  - Live HF REST audit (`docs/CONTINUITYFORGE_RESEARCH.md`): `FastMetal-1.3B-QAD` is **`13.40 GB`** (fp16 UMT5 `11.36 GB`) and **T2V-only on MLX** (`HOLD` awaiting founder approval); `FastMetal-5B-QAD` `19.52 GB` (gated); `14B` excluded; `LTX-2.3` `59.69 GB` (`other` license); `Wan2.1 14B` `30–100+ GB` (OOM on 16 GB Air). Zero large downloads executed.
  - Reusable modules (`experiments/continuityforge/`): `inspector.py`, `frames.py`, `scenes.py`, `adapters.py`, `color_match.py`, `normalize.py`, `voice_continuity.py`, `assembler.py`; unit tests **`4/4` PASS** (`tests/test_continuityforge.py`).
  - Native Hindi TTS (`Kokoro-82M` `hm_omega`, `hf_alpha`, `1.05 MB` total, `Apache-2.0`): `20.75s` mastered at `-14.7 LUFS` / `-2.18 dBTP`, `0` voice drift across 3 clips (minor `espeak-ng inc/hi` artifact noted).
  - Benchmark `CF-BENCH-001` (`eco_4gb`, ₹0): `FLUX.2 Edit` continuation `123.27s`; Reinhard LAB reduced seam ΔE **`38.62 → 7.17`** (`-81.4%`), luma Δ **`46.52 → 8.63`**, SSIM **`0.3396 → 0.5094`**, PSNR **`9.58 → 19.19 dB`**, hist corr **`0.042 → 0.3137`**; vertical `16:9 → 9:16` reframe error fixed **`420.0 → 0.0 px`** (`Y >= 65` skin floor + vertical Sobel); stitched `9.03s` episode `QA=True` (`-16.2 LUFS`, `-2.3 dBTP`).
  - Honest defects: global LAB cannot restore Kira's red hue after cool indigo edit prompt; `extract_character_ref` returned full frame on dark stickman arena; local non-RS `ash-and-thunder-001/final.mp4` `-0.7 dBTP` (hot) and `0` external Gemini `.mp4` clips supplied.
  - Deliverables (`98/98` `SYNCED`): **`RS-0097`** `CF-RAW.mp4` (`26.5s`, `-15.3 LUFS`, `NP`/`HOLD`) & **`RS-0098`** `CF_edu.mp4` (`96.6s`, `-14.6 LUFS`, `RS_Main`/`ALLOW_PUBLIC`, 10/10 Qs). Human QA pending.

---

## 3. Open Defects & Next Steps (See `docs/VOICEFORGE_HANDOFF.md` & `docs/MOTIONFORGE_VI_HANDOFF.md`)

1. **Duplicate `RS-0067` on Drive (untouched):** `1LcQCve53jGvKCTjCMwX9EpHbX7GpNv7r` is byte-for-byte identical (SHA-256/MD5/size) to canonical `1vCgfwY3AzOMI05OOx4IlOth1iFUIkAcC` — pending founder manual UI trash.
2. **Human listening & full-playback QA pending** across `RS-0032..RS-0086` (checklist prepared for `MF5-K`, `MF5-K_edu`, `MF5-C_edu`, `MF5-E_edu`, `MF5-I_edu`).
3. **Upload Manager Sheet:** `RS-0001..0009, 0013` are `UPLOADED_PUBLIC`; `RS-0010..0012` hit `invalidDescription` (`->` arrow); `RS-0017` hit `uploadLimitExceeded` (10/day cap); all `RS-0019..0086` `ALLOW_PUBLIC` entries are clean and queued for `codev2.gs`. `SYNCED` ≠ `PUBLISHED`.
4. **MF5 minor visual/metric caveats:** `MF5-B` reached `max_frame_jump=0.3666` on the fast 15-preset reel midpoint (vs `0.2255` single-transition bench cited in `MF5-B_edu`); `MF5-A_edu` / `MF5-D_edu` card headings clip slightly (`"Without Red"`, `"Nervous at O"`); `MF5-C` raw is `9.475s` (routed cleanly to `Non_Publishable/`).
5. **Prior MF4 polish items:** Mira multi-view/articulated parts; `MF4-I` crate push lag, XPBD flag rounded tube, `MF4-C` torso lean visual rotation.
6. **Legacy metadata warnings (`12`):** Historical `RS-0005`, `RS-0008..0012`, `RS-0017` kept untouched.
7. **MuseTalk cache empty:** Local 2D hybrid rig remains the ₹0 active baseline.

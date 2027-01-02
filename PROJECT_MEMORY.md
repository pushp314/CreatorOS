# CreatorOS — Persistent Project Memory (`PROJECT_MEMORY.md`)

**Repository:** `https://github.com/pushp314/creatoros`  
**Copyright:** Pushp (MIT License for CreatorOS source code; models/assets retain upstream licenses)  
**Last Updated:** 2027-01-02 (`exp/continuityforge`, branched from `exp/stickman-fight @ 682ee53`; `main` untouched @ `11226bd`)  
**Canonical Research Standard:** **`docs/CREATOROS_RESEARCH_CONSTITUTION.md`** (*mandatory for ALL current & future CreatorOS programmes — loaded via `AGENTS.md`*)

> **Fact-Status Legend:**  
> - **[VERIFIED]** Confirmed directly from repository source, logs, tool outputs, or primary docs.  
> - **[PERMANENT]** Explicit founder requirement recovered from `Memo.md` and conversation history.  
> - **[PROPOSED / UNCONFIRMED]** Inferred engineering preference awaiting explicit founder confirmation.

---

## 1. Mission & Long-Term Vision

- **[PERMANENT]** Build **CreatorOS**, an open-source, self-hosted, local-first AI-assisted video production and animation system capable of producing high-quality vertical short-form videos (`1080×1920`, `30 FPS`) without recurring subscriptions or paid APIs.
- **[PERMANENT]** **Open-source-first philosophy:** Reuse and adapt mature open-source software (e.g., MoneyPrinterTurbo MIT patterns, FFmpeg, Kokoro-82M, Qwen3-TTS, faster-whisper, mflux/MLX) rather than reinventing core infrastructure.
- **[PERMANENT]** **Render Sandbox** (`https://www.youtube.com/@rendersandbox`, channel ID `UCH8nXynqz5PSXkJ3hi_JsUg`) is CreatorOS's **public experimental research archive and educational engineering laboratory** — documenting experiments, benchmarks, comparisons, prototypes, and honest failures. Views, monetization, and virality are *not* Render Sandbox's primary goal.
- **[PERMANENT]** Separate research channels from dedicated entertainment/education brands:
  - **WitLap / Pip Check** (interactive cognitive challenges, Instagram Reels & YouTube Shorts) — **excluded** from Render Sandbox.
  - **Ash & Thunder** (original Indian myth-inspired dark shonen anime IP) — **excluded** from Render Sandbox.
  - **Still Frame Alibi** — **excluded** from Render Sandbox.

---

## 2. Permanent Founder Requirements

### A. Budget, Hardware & Local-First Execution
- **[PERMANENT]** Target **zero recurring expenditure (₹0)**: no paid APIs, no subscriptions, no rented/remote GPUs, no paid credits, no NVIDIA-only dependencies.
- **[PERMANENT]** Develop and run locally on **Apple MacBook Air M4 (16 GB unified memory, fanless, 4P + 6E cores)** using isolated Python 3.11 environments and existing cached Hugging Face models.
- **[PERMANENT]** **No unauthorized large model downloads** — inspect and reuse cached models first; ask before downloading large checkpoints.
- **[PERMANENT]** **Respect the Eco-Cap resource governor** (`creatoros/resource_guard.py`): start with `eco_4gb`, escalate only within authorized profiles (`balanced_6gb`, `fast_8gb`), cap CPU threads, use background QoS/E-cores (`taskpolicy -b nice -n 20`), and honor thermal/battery safety limits so the fanless Mac stays cool and responsive.
- **[PERMANENT]** Stream frames directly to FFmpeg where practical and use `h264_videotoolbox` when verified (`SSIM 0.9893`, `1.18×` faster than `libx264` in `RS-0017`).

### B. Licensing & Content Integrity
- **[PERMANENT]** Separate **code license**, **model weights license**, and **generated output usage rights** before publishing anything. Never assume open weights = unrestricted commercial/public use.
- **[PERMANENT]** Distinguish **commercial-safe** (`Apache-2.0`, `MIT`, `SIL OFL 1.1`) from **non-commercial-only** (`anima-turbo`, `anima-aesthetic` CircleStone NC + NVIDIA Open Model) and **conditional** (`LTX-Video-0.9.5` Open RAIL-M requiring machine-generated disclosure).
- **[PERMANENT]** Never store passwords, API keys, OAuth tokens, refresh tokens, or private user-home paths in memory docs, commits, or public descriptions.
- **[PERMANENT]** **No unauthorized voice cloning** or imitation of identifiable real people.
- **[PERMANENT]** **Research honesty:** Never fabricate benchmark values, clamp metrics to pass, conceal failures, or claim artistic smoothness from contact sheets alone. Always distinguish measured telemetry from subjective assessment.

### C. Mandatory Two-Video Standard, Animation, Storytelling & Audio Quality
- **[PERMANENT]** **Canonical Directive (`docs/CREATOROS_RESEARCH_CONSTITUTION.md`):** Every meaningful CreatorOS research experiment or milestone across ALL Forges must follow `BUILD → TEST → EXPLAIN → LEARN → IMPROVE → ARCHIVE`, define an 8-item **learning specification** before coding, pass **10 independent completion gates**, and produce **two separate videos** linked via `parent_experiment_id`:
  - **Video A — Engineering Test / Demonstration (`raw_benchmark`)** showing the real working implementation, comparisons, measurements, and informative failures.
  - **Video B — Educational Explanation (`educational`)** answering all **10 required questions** in plain, beginner-friendly English with Kavi (default presenter) or Mira narration, independently understandable without Video A.
- **[PERMANENT]** **Never silently drop permanent standards:** Future prompts/plans automatically include items `A`–`L` from the constitution and flag any conflict instead of discarding permanent rules.
- **[PERMANENT]** **Meaningful procedural motion > static sprite sliding:** Continuous frame-by-frame skeletal calculation (FK/IK, alternating legs, opposing arms, knee bends, pelvis bob, ground locking, physics) is mandatory for character locomotion; camera pans/blur/VFX must never mask poor animation.
- **[PERMANENT]** **Character consistency:** Maintain consistent identity, proportions, clothing, palette, and voice for recurring characters (specifically **Kavi** for MotionForge/Render Sandbox).
- **[PERMANENT]** **Clean, natural voiceovers & educational explanations:** Every new Render Sandbox publishable video should clearly explain *what we tested, with what tools, what we got, and honest limitations* in simple, natural English (`creatoros/sandbox_narrator.py` / Kavi presenter). Avoid robotic or overly dramatic reads.
- **[PERMANENT]** **Lip synchronization:** Synchronize mouth motion with actual speech when a character is visibly speaking; if accuracy is limited, document honestly and prefer narrator-over-demonstration presentation.
- **[PERMANENT]** **Audio mix targets:** Integrated loudness around `-16 to -14 LUFS`, true peak `<= -1.0 dBTP`, low background music clearly ducked beneath narration, zero clipping, single clean voice (no colliding overlapping voices).
- **[PERMANENT]** **Cinematic presentation without clutter:** Clean `1080×1920`, `30 FPS`, readable mobile subtitles, high-contrast cyan/amber Render Sandbox visual identity, strong visual hierarchy, no unnecessary watermarks or distracting transitions.

### D. Render Sandbox Archive, Drive & Publication
- **[PERMANENT]** Standard naming: `RS-NNNN | Experiment Name | Result` (YouTube title, `<= 100 chars`) and `RS-NNNN - Experiment Name - Result.mp4` (local/Drive file).
- **[PERMANENT]** **Exactly two metadata tags** per archived experiment (`["CreatorOS", "<primary technique/model>"]`).
- **[PERMANENT]** Preserve **both successful and failed** experiments as research evidence (with `parent_experiment_id` linking iterations, never overwriting IDs, SHA-256 duplicate protection).
- **[PERMANENT]** Route short (`< 10s`), redundant/near-duplicate, failed, or non-publishable raw clips to Google Drive **`Non_Publishable/`** while keeping main `Videos/` + `Metadata/` strictly publishable.
- **[PERMANENT]** Respect `codev2.gs` publication contract (`upload_policy: "ALLOW_PUBLIC"`, `license_status` matching `/^COMMERCIAL_SAFE(?:\s|$)/`, `flags: []`). Never bypass `POLICY_HOLD`, never edit Apps Script or triggers without explicit authorization, and **never upload directly to YouTube** (Apps Script handles discovery, Upload Manager queueing, 1 upload/run cap, cooldowns, and public posting).
- **[PERMANENT]** Upload metadata (`Metadata/RS-NNNN.json`) **before** video (`Videos/RS-NNNN - ...mp4`).

### E. Engineering Hygiene, Disk Safety & Git
- **[PERMANENT]** Isolate R&D work on feature/experiment branches (`exp/*`). **Do not merge into `main`** without explicit founder approval.
- **[PERMANENT]** Write automated unit/regression tests and verify outputs visually (frames/contact sheets/high-frequency strips) before claiming completion.
- **[PERMANENT]** **Safe disk management:** Do not delete original character artwork, `trainingdata/`, unique source files, unarchived research, unverified backups, or `output/` directories without explicit approval. Always verify Drive integrity before proposing local duplicate removal.
- **[PERMANENT]** Update persistent project memory files at every major milestone.

---

## 3. Recovered Preferences (Proposed / Unconfirmed)

- **[PROPOSED / UNCONFIRMED]** Whether Render Sandbox educational videos should adopt Kokoro `am_puck` vs `am_michael` vs Qwen3-TTS `aiden` as Kavi's permanent signature voice (being benchmarked & chosen provisionally in MotionForge III `EXP-30`, awaiting founder listening review).
- **[PROPOSED / UNCONFIRMED]** Whether the Render Sandbox channel wants a subtle corner SVG/PNG logo badge designed and frozen (no dedicated RS logo image file was found in `assets/` during Phase 0; cyan `#47D8DC` / amber `#FFBD59` typography palette is verified from `rig_kavi.json` and `MotionForge.html`).
- **[PROPOSED / UNCONFIRMED]** Exact cleanup timing for the `~903 MB` `output/` directory (deferred — audit proposal only until founder authorizes).
- **[PROPOSED / UNCONFIRMED]** Whether `RS-0008`–`RS-0012` should ever be re-migrated from `Non_Publishable/` to main `RS` (they are `2.0–4.1s` failed/partial LTX clips; keeping them in `Non_Publishable/` matches the `>= 10s` publishable rule).

---

## 4. Historical Evolution & Known Dead-Ends

1. **M0–M1 (2026-12-27–28):** Mac M4 assessment, isolated venvs (`.venv-core`, `.venv-kokoro`, `.venv-qwen-tts`, `.venv-mflux`), `ffmpeg-full 9.1_1`, Kokoro-82M `7.8× RT` vs Qwen3-TTS 0.6B `1.3× RT` benchmarked.
2. **Levels 1–2 (2026-12-28):** Programmatic horror/storytelling (`midnight-mirror-001/002`), `story_cut.py` (`last-signal-001`), `cartoon_engine.py` (`sleep-kiosk-001`), `flux2-klein-4b` character consistency (`red-door-001`), `depth_parallax.py`, `cutout.py` (`midnight-platform-001`), `sfx_engine.py`, Eco-Cap `resource_guard.py`, `maritime_ui.py` Studio.
3. **LTX-Video-0.9.5 (RS-0008–RS-0012):** Short 2–4s AI video tests; poor anime combat motion quality and short durations. License verified (`Open RAIL-M`, 2025-03-05, requires machine-generated disclosure). Parked in `Non_Publishable/`.
4. **MotionForge I (RS-0014–RS-0016):** FLUX.2 Kavi 5 poses + Depth-Anything segmentation + Farnebäck optical flow. **Dead-end:** Farnebäck produced severe double-exposure ghosting (`58.48s`, `0.893 GB` RSS) and static poses slid instead of walking.
5. **MotionForge v2 (RS-0017):** Replaced optical flow with 2-frame anime smear; verified `h264_videotoolbox` `1.18×` faster (`SSIM 0.9893`, `11/11` QA). Still limited to static pose transitions.
6. **MotionForge II v1 (RS-0018–RS-0023, commit `93c7da3`):** 14 cut RGBA parts, 17-bone FK/IK rig, Analytical 2-Bone IK (`0.64 µs` vs FABRIK `4.65 µs` vs CCD `14.43 µs`), fixed-dt `1/120s` physics, 8-state FSM, `0.431 px/f` grounded foot slide (`27.1×` vs FK), `0.24 GB` RSS.
7. **MotionForge II Corrective (RS-0024–RS-0030, commit `695c16b`):** Exact `MotionForge.html` FK port + 9-state dark-grid suite (`sprint` added) + 1:1 skeleton-vs-Kavi side-by-side (`RS-0029`) + rooftop (`RS-0030`). Identified remaining defects (scarf collar bug at `t=10.90s`, `MF2-C` `6.078 px/f` foot slide, single-view 3/4 torso, `MF2-A` `-0.9 dBTP`, treadmill slide metric bug).
8. **Drive Curation & Narrator (commit `96df763`):** Moved 17 short/duplicate/raw clips to `Non_Publishable/` on Drive; added `creatoros/sandbox_narrator.py` (Kokoro-82M experiment voiceover helper).
9. **MotionForge III (RS-0031–RS-0046, commit `c6c05ae`):** Persistent memory + `memory_check.py`, `codev2.gs` `sandbox_publisher.py`, Kavi 4-view turnaround, LBS mesh, world-lock IK (`0.295 px/f`), 240 Hz PBD cloth, Kokoro `am_puck` + 6-expr/8-viseme face rig, anime principles.
10. **MotionForge IV (RS-0047–RS-0064, commit `e959c8d`):** SAT collision + `SpatialHashGrid` (`22.0×`) + CCD, 240 Hz rigid bodies, prop handoff IK (`0.0 px`), **Mira** (`af_heart`), A\* pathfinding, XPBD vs spring (`0.786%` vs `446.881%`), 1,000-particle wind field, stereo material SFX, *"The Rooftop Delivery"*, script-forced captions (`0` ASR typos).
11. **MotionForge V (RS-0065–RS-0086, commit `8111650`):** Character-agnostic 14-ch hybrid facial rig (`0.965 ms/f` 1 head / `7.306 ms/f` 8 heads CPU), zero-halo Mira (`int32` fix), 15 expressions × 3 intensities, local `espeak-ng 1.52.0` IPA 9-viseme lip sync (`0.0%` silence flap, `100.0%` `MBP`), DP script-to-Whisper alignment, 6D emotion engine, eye saccades/blinks, 7-layer acting stack, Kokoro vs Qwen3-TTS `instruct` comparison, 10 silent listening states, 9 multi-char scenarios, *"The Explanation"* (`MF5-K`, `0` overlaps).
12. **Personal Drive Transport (₹0, 2027-01-01):** Configured `rclone:gdrive-personal` using founder's own free Google Cloud OAuth app (`~/.config/rclone/rclone.conf`, `chmod 600`, zero secrets in git) to bypass the `gdrive` plugin's shared `12,000 req/min` project quota. All **`88/88`** RS entries synced (`42` main, `46` NP + 1 untouched `RS-0067` dup).
13. **Operation VoiceForge & CreatorOS Core (RS-0087–RS-0088, `exp/voiceforge` @ `41f1cf7`):** Stdlib-only `creatoros/core/` + `creatoros/voiceforge/` (`VF-02..VF-10`), Misaki IPA (`WER 0.5625 → 0.3750`), warm per-segment Qwen3-TTS (`10/10` moods `WER 0.000`), `VF-LAB` + `VF-LAB_edu`.
14. **Operation SceneForge (RS-0089–RS-0090, `exp/sceneforge` @ `43f1a2c`):** First full Forge executed under `CREATOROS_RESEARCH_CONSTITUTION.md` (`DEC-016`): `creatoros/sceneforge/` (`schema`, `lighting`, `weather`, `library`, `continuity`, `composer`) implementing `SceneForgeHook`, 3 reusable envs, 7 lighting presets w/ directional contact shadows, unified wind/weather, SHA-256 layer cache (**`2,201/19` hits = `99.1%`**, `1.37–3.82×` speedup), continuity validator (`0.060 ms`), `SF-LAB.mp4` (`32.0s`) + `SF-LAB_edu.mp4` (`68.53s`, 10 questions, warm Kavi badge fixed).
15. **Project FreeCanvas (RS-0091–RS-0092, `exp/freecanvas` @ `5824487`):** Autonomous 10-shot vertical anime short ***THE LAST BELL (Aakhiri Ghanti)*** (`72.00s`, `1080×1920`, `30 FPS`, `-14.6 LUFS`, `-2.3 dBTP`, `11/11` QA PASS) built with a custom Luminous Ukiyo-Noir procedural engine, 3 cached Apache-2.0 voices (Kokoro `af_heart`/`bm_george` + Qwen3-TTS `ryan` warm `instruct`), original 48 kHz NumPy DSP score/SFX, English `.srt`, `thumbnail.jpg`, `FreeCanvas_Source.zip`, and separate `59.667s` Kavi-narrated breakdown (`FreeCanvas_EDU.mp4`).
16. **Operation AnimeForge Genesis (RS-0093–RS-0094, `exp/animeforge-genesis` @ `e5a6fec`):** Closed-loop non-neural animation learning engine (`creatoros/animeforge/`, `creatoros/learnforge/`, SQLite DB, `skill_library/locomotion/walk.json` v1.0.0) improving walking **`12.19 → 95.01/100`** (`0.00 px/f` slide, `0.0 px` pen, `12.6°/f` knee vel, `1.2 px` stop jump, `0` defects), rejecting `AF-WALK-03/06/09/10`, passing all 4 transfer tests (`Taro` `94.46`, speeds, `SceneForge` `94.27`, transitions `93.01/93.47`), plus `14.0s` original scene (`AF-SCENE-SIGNAL.mp4`), `42.0s` Video A (`RS-0093`), and `99.433s` 10-question Video B (`RS-0094`).
17. **FLUX.2 Stickman Fight (RS-0095–RS-0096, `exp/stickman-fight`):** Hybrid local `flux2-klein-4b-mflux-q4` (`arena_bg.png` + `keyframe_clash.png`, `3.18 GB` peak MLX, Apache-2.0) + 6-beat procedural 2-bone IK stickman fight (`Kaze vs Kira`, `15.0s`, `17.82s` render, `-15.6 LUFS`, `-1.4 dBTP`, `11/11` QA PASS) + separate 10-question Kavi EDU breakdown (`92.233s`, `-14.6 LUFS`, `11/11` QA PASS).
18. **Operation ContinuityForge I (RS-0097–RS-0098, `exp/continuityforge`):** Verified live HF video model sizes/licenses (`FastMetal-1.3B-QAD` `13.40 GB`, T2V-only, `HOLD` for founder approval; zero large downloads), built reusable `experiments/continuityforge/` modules (`4/4` tests PASS), unlocked native Apache-2.0 Hindi TTS (`Kokoro-82M` `hm_omega`/`hf_alpha`, `1.05 MB` total, `0` drift), proved Reinhard LAB (`ΔE 38.62 → 7.17`, `SSIM 0.3396 → 0.5094`) & saliency reframing (`420.0 → 0.0 px` after `Y >= 65` fix), and synced `CF-RAW.mp4` (`RS-0097`, `NP`/`HOLD`) + `CF_edu.mp4` (`RS-0098`, `RS_Main`/`ALLOW_PUBLIC`). **`98/98` RS entries synced on Drive.**

---

## 5. Active Research Roadmap

- **Completed:** MotionForge I–V (`RS-0014..RS-0086`), **VoiceForge & Core** (`RS-0087..RS-0088`), **SceneForge** (`RS-0089..RS-0090`), **Project FreeCanvas** (`RS-0091..RS-0092`), **AnimeForge Genesis** (`RS-0093..RS-0094`), **FLUX.2 Stickman Fight** (`RS-0095..RS-0096`), **ContinuityForge I** (`RS-0097..RS-0098`), all Drive-synced.
- **Next (awaiting founder decision/assignment — do NOT start automatically):** optional `FastMetal-1.3B-QAD` (`13.40 GB`, T2V-only) download approval, external Gemini reference MP4 clips for *Ash & Thunder* continuation, **StoryForge**, **DirectorForge**, **SoundForge**, **RenderForge**, or **MotionForge VI**.

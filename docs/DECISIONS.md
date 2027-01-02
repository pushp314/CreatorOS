# CreatorOS — Architectural & Engineering Decisions (`docs/DECISIONS.md`)

Log of significant decisions, rationale, and explicitly superseded choices. Never silently delete prior decisions — mark superseded ones clearly.

---

## DEC-001 — Open-Source-First Modular Orchestration (2026-12-27)
- **Status:** Active (`Memo.md` + Architecture Revision)
- **Decision:** Reuse selected patterns from MoneyPrinterTurbo (MIT: SHA-256 stage caching, lazy `faster-whisper`, BT.709 color tags) inside CreatorOS's own orchestration layer rather than forking MoneyPrinterTurbo wholesale.
- **Rationale:** Keeps dependencies isolated, avoids bloat/unverified assets/paid sponsor integrations, and gives full control over local Apple Silicon execution.

## DEC-002 — Isolated Python 3.11 Environments (2026-12-28)
- **Status:** Active
- **Decision:** Separate `.venv-core`, `.venv-kokoro`, `.venv-qwen-tts`, and `.venv-mflux` rather than one monolith venv.
- **Rationale:** Prevents `transformers`/`huggingface-hub` conflicts (`qwen-tts` pins `transformers==4.57.3`, `kokoro` uses `5.27.1`, `mflux` uses `5.24.1`) and guarantees 100% RAM reclamation on worker subprocess exit.

## DEC-003 — Eco-Cap Resource Governor (2026-12-28)
- **Status:** Active
- **Decision:** Wrap heavy compute/encode/ML subprocesses in `creatoros/resource_guard.py` (`eco_4gb` default for R&D, `balanced_6gb`, `fast_8gb`).
- **Rationale:** Fanless 16 GB MacBook Air M4 cannot hard-cap Metal shader %, so fixed MLX memory caps + `taskpolicy -b nice -n 20` + thread caps + duty-cycle cooling keep the machine cool and swap-free.

## DEC-004 — Render Sandbox Naming, Two-Tag Limit & Brand Exclusion (2026-12-31)
- **Status:** Active
- **Decision:** Archive experiments under `RS-NNNN - Experiment Name - Result.mp4` with exactly two tags (`["CreatorOS", "<tag2>"]`), excluding `WitLap`, `Pip Check`, `Ash & Thunder`, and `Still Frame Alibi`.
- **Rationale:** Clean separation of R&D portfolio from entertainment IP; avoids keyword spam and preserves failed experiments.

## DEC-005 — `h264_videotoolbox` Hardware Encoding (2026-12-31)
- **Status:** Active (verified by `RS-0017`)
- **Decision:** Prefer `h264_videotoolbox` (`-allow_sw 0`, BT.709 tags, `yuv420p`) with `libx264` fallback.
- **Rationale:** `1.18×` faster (`44.42s` vs `52.32s`) at `SSIM 0.9893` / `PSNR 36.27 dB` with lower CPU heat on M4.

## DEC-006 — Replace Optical-Flow Morphing With Skeletal Kinematics (2026-12-31 → 2027-01-01)
- **Status:** Active (`RS-0016` → `RS-0018`..`RS-0030`)
- **Decision:** Abandon Farnebäck optical-flow interpolation between static poses; use hierarchical FK/IK skeletal rigs + analytical 2-bone IK + fixed-dt `1/120s` physics.
- **Rationale:** Optical flow produced severe double-exposure ghosting (`58.48s`, `0.893 GB` RSS). Analytical 2-bone IK solves in `0.64 µs` (`7.27×` faster than FABRIK, `22.5×` faster than CCD) and runs at `~0.24 GB` RSS.
- **Supersedes:** MotionForge I Approach C (`RS-0016`).

## DEC-007 — `codev2.gs` Exact Publication Contract & `Non_Publishable/` Split (2027-01-01)
- **Status:** Active (replaces `codev1.gs` contract where different)
- **Decision:** All new publishable Render Sandbox JSONs use `upload_policy: "ALLOW_PUBLIC"` and `license_status: "COMMERCIAL_SAFE (...)"` with `flags: []`. Short (`< 10s`), redundant, or failed clips live in Google Drive `Non_Publishable/` (`1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4`) — never deleted.
- **Supersedes:** `codev1.gs` `"READY"` policy value for newly created experiments (historical `RS-0001..RS-0017` kept untouched unless explicitly requested).

## DEC-008 — Mandatory Narration & Educational Twin Videos for Render Sandbox (2027-01-01)
- **Status:** Active (MotionForge III)
- **Decision:** Maintain two separate variants per major experiment where appropriate: (A) raw technical benchmark (`10–20s`) and (B) narrated educational research video (`30–60s`) presented by Kavi answering the 7 core research questions with synced `.srt`/burned subtitles. Never overwrite raw benchmarks with educational edits.
- **Rationale:** Makes Render Sandbox understandable to non-specialists while preserving raw reproducible research evidence.

## DEC-009 — Pure NumPy/OpenCV Deformable Mesh Skinning vs Heavy Engines (2027-01-01)
- **Status:** Active (MotionForge III `EXP-27`)
- **Decision:** Implement lightweight 2D triangulated Linear Blend Skinning (LBS) using NumPy + OpenCV affine triangle rasterization (`cv2.warpAffine`) and zero new paid/proprietary runtimes (reject Spine commercial license; defer Pymunk rigid-body collisions until needed).
- **Rationale:** Zero new downloads, deterministic, MIT-clean, works in existing `.venv-mflux` on M4 CPU in milliseconds per frame.

## DEC-010 — Reject Incomplete `MuseTalk-1.5-q4` Cache & Document Honest Lip-Sync (2027-01-01)
- **Status:** Active (MotionForge III `EXP-30`)
- **Decision:** Phase 0 verified `~/.cache/huggingface/hub/models--mlx-community--MuseTalk-1.5-q4` contains only an empty `refs/` folder (no weights). Do not download large weights without approval. Build a local phoneme/acoustic-band viseme lip-sync rig (`closed`, `A/I`, `E`, `O`, `U`, `F/V`, `M/B/P`, `L/T`) driven by `faster-whisper` word alignment + RMS/spectral energy, evaluate honestly, and use clean narrator-over-demonstration framing where close-up mouth fidelity is imperfect.
- **Rationale:** Zero unauthorized downloads, verifiable timing alignment, honest reporting.

## DEC-011 — Persistent Project Memory & `memory_check.py` (2027-01-01)
- **Status:** Active (MotionForge III Phase 1)
- **Decision:** Establish `AGENTS.md`, `PROJECT_MEMORY.md`, 8 `docs/*.md` files, and `creatoros/memory_check.py` (automated compliance check backed by `tests/test_project_memory.py`).
- **Rationale:** Prevents cross-session context drift, undocumented contract mismatches, and forgotten founder constraints.

## DEC-012 — Select `kokoro / am_puck` (Provisional) for Kavi & Route Raw Twins to `Non_Publishable/` (2027-01-01)
- **Status:** Active (pending founder listening sign-off for permanent voice lock)
- **Decision:** Pick `kokoro/am_puck` (Apache-2.0, `6.07s` / `RTF 0.525`, `WER 0.0714`) over `kokoro/am_michael` (`WER 0.1429`) and `qwen3_tts/aiden` (`19.09s`, `WER 0.1071`, mispronounced `"Kavi"` as `"Covey"`). Route all 8 raw MotionForge III technical benchmarks to Drive `Non_Publishable/` (`HOLD`) and all 8 narrated educational twins to main `RS` (`ALLOW_PUBLIC`), linked via `parent_experiment_id`.
- **Rationale:** Maximizes intelligibility and speed on M4 while keeping the public Render Sandbox feed cleanly narrated without deleting raw research evidence.

## DEC-013 — Pure Python/NumPy Interactive World Stack, Mira Partner & Script-Forced Subtitles (2027-01-01)
- **Status:** Active (MotionForge IV `exp/motionforge-iv`, `RS-0047..RS-0064`)
- **Decision:** Implement collision (`SpatialHashGrid` + SAT + CCD), rigid bodies (`240 Hz` impulse solver), atomic object ownership + 2-bone arm IK, multi-character coordination (adding original **Mira**, Apache-2.0, `kokoro/af_heart`), A\* grid navigation, XPBD environmental cloth/ropes, pooled NumPy weather under one `SharedEnvironmentField`, event-driven stereo procedural audio, and JSON `InteractiveScene` graphs purely in Python/NumPy/OpenCV (no heavyweight game engine). Switch educational subtitles to **script-forced display alignment** (`edu_composer_v4.py`), keeping `faster-whisper tiny.en` solely for segment speech bounds.
- **Rationale:** Zero new paid deps or large model downloads; runs cool at `0.25–0.39 GB` RSS raw (`1.30–2.42 GB` edu) on Apple M4; eliminates Whisper ASR caption typos (`"Cavie"`, `"QN3TTS"`) completely while preserving honest licensing and Drive routing.

## DEC-014 — Character-Agnostic Hybrid 2D Facial Rig, `espeak-ng` IPA Lip Sync & DP Captions (2027-01-01)
- **Status:** Active (MotionForge V `exp/motionforge-v`, `RS-0065..RS-0086`)
- **Decision:** Combine parameterized layered cel overlays (brows, eyelids, pupils, blush, 9 viseme mouths) with localized lower-face jaw warp (`0.965 ms/f` 1 head, `7.306 ms/f` 8 heads CPU-only), `espeak-ng -q --ipa` phoneme-to-viseme mapping + RMS silence gating + anticipatory coarticulation (`0.0%` silence flap, `100.0%` `MBP` closure), continuous 6D emotion variables, delayed 10-state listener mouth locking, 7-layer priority timeline, connected-component `int32` halo cleanup for Mira, and DP token-to-script Whisper caption alignment.
- **Rationale:** Zero unauthorized downloads (MuseTalk cache empty), 100% locked base artwork identity, distinct Kavi (`am_puck`) & Mira (`af_heart`) voices, honest Kokoro vs `Qwen3-TTS 0.6B` `instruct` benchmark without fake pitch shifting.

## DEC-015 — CreatorOS Core Foundation, VoiceForge Misaki IPA & Warm Qwen3-TTS Worker (2027-01-02)
- **Status:** Active (Operation VoiceForge `exp/voiceforge`, `RS-0087..RS-0088`)
- **Decision:** Establish stdlib-only `creatoros/core/` (`CharacterRegistry`, `AssetRegistry`, `EventBus`, `TimelineEngine`, `ResourceManager`, subsystem `Protocol` hooks) with zero circular dependencies, and build `creatoros/voiceforge/` (`VF-02..VF-10`) wrapping existing isolated TTS workers. Use **Kokoro-82M Misaki inline phoneme overrides** (`[Kavi](/kˈɑvi/)`, `[Mira](/mˈiɹə/)`, `[LUFS](/lˈʌfs/)`, `[CreatorOS](/kɹiˈATɚ ˌOˌɛs/)`) to fix pronunciation natively without downloads, upgrade `tts_worker_qwen.py` to support **per-segment `speaker`/`instruct`/`language` in one warm load** (removing crude `np.interp` pitch warping), lazy-import `soundfile` for `.venv-mflux` hygiene, and retain `rclone:gdrive-personal` (₹0 private OAuth quota) for Render Sandbox syncing.
- **Rationale:** Blind Whisper `VF-03` WER dropped `0.5625 → 0.3750` (`"Cavian-Mira"` → `"Kavi and Mira"`); `Kokoro-82M` hit `RTF 0.063–0.157`, `WER 0.0000` on standard script & all 5 sentences, `1.0000` repeat-run spectral cosine, `0.0 MB` swap delta; `Qwen3-TTS-0.6B` synthesized all 10 native `instruct` emotions in one warm load at `WER 0.000` (`RTF 2.56–2.78`). `faster-whisper-small` was caught incomplete on disk (`256 MB` `.incomplete`) and skipped offline (zero unauthorized downloads).

## DEC-016 — Permanent CreatorOS Research Constitution (2027-01-02)
- **Status:** Active (`docs/research-constitution`; mandatory permanent founder directive)
- **Decision:** Codify `docs/CREATOROS_RESEARCH_CONSTITUTION.md` as the single canonical permanent rulebook governing every CreatorOS Forge and future experiment, wired into `AGENTS.md` start-of-assignment loading. Enforces the 10-step `BUILD → TEST → EXPLAIN → LEARN → IMPROVE → ARCHIVE` lifecycle, mandatory separate **Two-Video Rule** (Video A Engineering Test + Video B Educational Explanation), **10-question** educational structure (extending `DEC-008`/prior 7-question baseline cleanly), mandatory character voiceover & 8-item learning specification, **10 independent completion gates**, existing `codev2.gs`-compatible schema (zero invented breaking keys), 10-step safe Drive sync (`SYNCED` ≠ `PUBLISHED`), strict automation protection, licensing checks, future prompt template (`A`–`L`), and 3 reusable checklists.
- **Supersedes:** Extends the 7-question baseline in `docs/CONTENT_STANDARD.md` to the full 10-question structure while keeping all prior `DEC-001..DEC-015` protections intact.
- **Rationale:** Removes reliance on conversation memory alone so every future agent automatically honors the founder's permanent engineering, learning, archival, and safety standards.

## DEC-017 — SceneForge Reusable Environments, Unified Lighting/Weather & Continuity Validator (2027-01-02)
- **Status:** Active (Operation SceneForge `exp/sceneforge`, `RS-0089..RS-0090`)
- **Decision:** Build `creatoros/sceneforge/` (`schema.py`, `lighting.py`, `weather.py`, `library.py`, `continuity.py`, `composer.py`) implementing `creatoros.core.SceneForgeHook` using pure Python/NumPy/OpenCV/Pillow (zero new paid/large models). Cache static sky/image/procedural layers by `SceneSpec.content_hash(lighting_id)`, drive directional contact shadows & practical lamp glows from one `LightRig`, drive weather particles from one `WindField`, and run automated spatial continuity checks (`ground_drift`, `light_flip`, `prop_overlap`, `cam_out_of_bounds`). Fix the cool-tint presenter badge in educational videos by loading Kavi with `cv2.COLOR_BGRA2RGBA` + MF5 `render_face_on_head`.
- **Rationale:** First full end-to-end Forge executed strictly under the Research Constitution (`DEC-016`): 8-item learning spec, Video A (`SF-LAB.mp4`) + Video B (`SF-LAB_edu.mp4`, all 10 questions), `2,201` hits / `19` misses (`99.1%` cache hit rate), `1.37–3.82×` CPU speedup (`20.4–39.4 FPS` warm), and `0.060 ms` continuity validation.

## DEC-018 — Project FreeCanvas: Luminous Ukiyo-Noir Procedural Filmmaking (2027-01-02)
- **Status:** Active (Project FreeCanvas `exp/freecanvas`, `RS-0091..RS-0092`)
- **Decision:** Execute autonomous vertical anime short filmmaking (*THE LAST BELL / Aakhiri Ghanti*, `72.00s`) using a custom **Luminous Ukiyo-Noir** 2D cel-shaded procedural engine (`anime_art.py` + `render_film.py`) piped to Apple `h264_videotoolbox`, combined with 3 distinct cached Apache-2.0 voices (`Kokoro-82M` `af_heart` & `bm_george` w/ echo reverb + warm `Qwen3-TTS-0.6B` `ryan` per-line `instruct`), original 48 kHz NumPy DSP score/SFX, and a separate `59.667s` Kavi-narrated breakdown (`FreeCanvas_EDU.mp4`). Probe exact audio duration with `ffprobe` before streaming `-shortest` frames to avoid trailing `BrokenPipeError`.
- **Rationale:** Deliberately favors sharp, consistent procedural silhouettes, lighting, and multi-shot cinematography over smeared video diffusion or static slideshows at ₹0 on Apple M4 (`eco_4gb`). Keeps `RS_Main` educational (`RS-0092`, `ALLOW_PUBLIC`) while preserving the raw short film in `Non_Publishable/` (`RS-0091`, `HOLD`). Honestly documents phonetic Hinglish TTS limitations (no local Hindi weights cached offline) and marks human playback/listening QA as pending.

## DEC-019 — AnimeForge Genesis: Closed-Loop Skill Learning & SQLite LearnForge (2027-01-02)
- **Status:** Active (Operation AnimeForge Genesis `exp/animeforge-genesis`, `RS-0093..RS-0094`)
- **Decision:** Add lightweight, zero-dependency closed-loop animation learning (`creatoros/animeforge/{schema,skill_library,walk_engine,critic}.py`, `creatoros/learnforge/{store,loop}.py`, `trainingdata/animeforge/learnforge.sqlite`, `skill_library/locomotion/walk.json`) on top of existing CreatorOS Core, MotionForge II–V, SceneForge, and VoiceForge subsystems. Keep `docs/EXPERIMENT_REGISTRY.md` as the sole authoritative registry (no duplicate copy), integrate `docs/{ANIMEFORGE_AUDIT,LEARNING_MEMORY,ANIMATION_STANDARDS,PRODUCTION_RULES}.md`, exclude *Ash & Thunder* / *WitLap* from Render Sandbox, keep `human_score` strictly `NULL` until supervisor input, and require unseen multi-rig/speed/scene/transition transfer checks before promoting any skill.
- **Rationale:** Proves reproducible, non-neural animation improvement (`12.19 → 95.01/100`, `11.89 → 0.00 px/f` slide, `19.8 → 0.0 px` pen, `103.0 → 1.2 px` stop jump, `0` defects), catches and rejects regressions (`AF-WALK-03/06/09/10`), fixes the hardcoded `build_kavi_skeleton()` limitation so skills transfer cleanly to distinct rigs (`Taro` `94.46`), and prepares clean SQLite preference data for future lightweight ML on Apple M4.

## DEC-020 — Hybrid FLUX.2 Keyframes + 2-Bone IK Stickman Combat (2027-01-02)
- **Status:** Active (`exp/stickman-fight`, `RS-0095..RS-0096`)
- **Decision:** With no local video diffusion weights cached offline (`LTX-Video-0.9.5` ran on Kaggle only and failed/partial on combat) and founder selecting the recommended ₹0 zero-download path, generate arena and ultimate-clash keyframes locally with `flux2-klein-4b-mflux-q4` (`Apache-2.0`, `3.18 GB` peak MLX) and animate crisp 6-beat combat with `solve_two_bone_ik`, hit-stops, B&W manga impact frames, smear crescents, dust skids, and original NumPy SFX (`17.82s` render). Archive raw (`RS-0095`, `NP`/`HOLD`) and separate 10-question Kavi EDU (`RS-0096`, `RS_Main`/`ALLOW_PUBLIC`).
- **Rationale:** Delivers cleaner action silhouettes, zero limb morphing, and exact impact timing on `16 GB` M4 without downloading multi-GB video models or fabricating video-diffusion claims.

## DEC-021 — ContinuityForge I: Hybrid Multi-Model Continuity & Zero-Download Model Gate (2027-01-02)
- **Status:** Active (`exp/continuityforge`, `RS-0097..RS-0098`)
- **Decision:** Keep large video diffusion downloads strictly gated (`FastMetal-1.3B-QAD` = `13.40 GB`, T2V-only on MLX; `5B` = `19.52 GB` gated; `14B` excluded; `LTX-2.3` = `59.69 GB` non-MIT/Apache; `Wan2.1 14B` OOM on 16 GB Air) and build a modular local continuity layer (`experiments/continuityforge/`) combining manual imports for external quota-limited providers, cached `FLUX.2 Klein 4B Edit` continuation keyframes, `ProceduralParallaxAdapter`, Reinhard LAB color matching, saliency-guided `16:9 → 9:16` reframing (`Y >= 65` skin floor + vertical Sobel), EBU R128 normalization, and locked `Kokoro-82M` native Hindi voices (`hm_omega`, `hf_alpha`, `1.05 MB` total, Apache-2.0). Strictly exclude *Ash & Thunder* from Render Sandbox `RS_Main`.
- **Rationale:** Enables real ₹0 multi-source episode assembly immediately (`ΔE 38.62 → 7.17`, `reframe error 420.0 → 0.0 px`, `0` voice drift), while honestly flagging that global LAB cannot undo per-character hue drift from strong lighting edit prompts and asking founder approval before any `13.40 GB` download.

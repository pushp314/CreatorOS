# CreatorOS — Permanent Research Constitution (`docs/CREATOROS_RESEARCH_CONSTITUTION.md`)

**Status:** **MANDATORY PERMANENT FOUNDER DIRECTIVE** (Effective `2027-01-02`, recorded as `DEC-016`)  
**Scope:** Applies to **ALL** current and future CreatorOS programmes, experiments, benchmarks, features, and milestones:  
`CreatorOS Core` · `VoiceForge` · `MotionForge` · `SceneForge` · `StoryForge` · `SoundForge` · `RenderForge` · `LearnForge` · `DirectorForge` · *all future unnamed programmes*.

> This file is the **canonical permanent standard** for how CreatorOS executes research, creates educational content, runs QA, archives artifacts, and protects existing publishing automation. It is **not** optional guidance and must be loaded before starting every new task via `AGENTS.md`.

---

## 1. Core Philosophy & 10-Step Research Lifecycle

CreatorOS is simultaneously: (1) an engineering research laboratory, (2) an animation and production engine, (3) an educational content creation system, and (4) a reusable library of verified technical capabilities.

```text
BUILD  →  TEST  →  EXPLAIN  →  LEARN  →  IMPROVE  →  ARCHIVE
```

**Every future experiment follows this 10-step lifecycle:**
1. Read permanent memory (`AGENTS.md`, this constitution, `PROJECT_MEMORY.md`, `CURRENT_STATE.md`, `ACTIVE_RESEARCH_CHECKPOINT.md`) and experiment requirements.
2. Define **both** engineering objectives **and** learning objectives.
3. Implement the experiment on an isolated branch (`exp/*`).
4. Run automated tests and collect real measured benchmarks.
5. Produce **Video A — Engineering Test / Demonstration**.
6. Produce **Video B — Educational Explanation** with character narration.
7. Visually inspect both videos and run independent QA tracks.
8. Generate validated metadata and verify all licenses & attributions.
9. Synchronize to Google Drive with duplicate protection (`SYNCED` ≠ `PUBLISHED`).
10. Update project memory, experiment registry, decisions, and checkpoint (`Archive complete`).

---

## 2. Mandatory Two-Video Rule (Never Merge Into One Video)

Every meaningful research experiment or independently testable engineering milestone **must produce two separate videos**:

- **Video A — Engineering Test / Demonstration (`variant_type: "raw_benchmark"`):**
  - Proves whether the implementation actually works.
  - Shows original problem, live implementation, actual output, before/after comparison, technical visualization/animation/simulation, intermediate states, real measurements, informative failure cases, and final result.
  - Never substitute a static slideshow for a working animated/interactive demonstration.
- **Video B — Educational Explanation (`variant_type: "educational"`):**
  - Teaches a curious beginner or technical viewer what was investigated and learned — **independently understandable** without watching Video A first.
  - Answers all **10 required questions:**
    1. **WHAT** did we build or investigate?
    2. **WHY** was this necessary?
    3. **WHAT** problem were we solving?
    4. **HOW** does the underlying technology work?
    5. **HOW** did we implement it?
    6. **WHAT** tests did we perform?
    7. **WHAT** were the actual results?
    8. **WHAT** did not work?
    9. **WHAT** did we learn?
    10. **WHAT** comes next?
- **Sharing vs separation:** Video A and Video B may reuse rendered assets, characters, audio samples, charts, and environments, **but their narratives, objectives, and metadata records must stay separate** (linked via `parent_experiment_id` and shared `experiment_group`).

### Forge-by-Forge Application

| Programme | Video A — Engineering Test | Video B — Educational Explanation |
|---|---|---|
| **VoiceForge** | Actual speech comparison, waveforms, emotion & sync | How TTS, IPA, voice identity & alignment work |
| **MotionForge** | Real character movement, rigs, faces & collisions | How kinematics, physics & facial rigs work |
| **SceneForge** | Lighting, weather, layout & environment reuse test | How procedural scenes & lighting continuity work |
| **StoryForge** | Storyboard, beats & continuity generation test | How narrative structure & continuity work |
| **SoundForge** | Procedural SFX generation, ducking & mixing test | How sound design & EBU R128 mastering work |
| **RenderForge** | Rendering time, memory & visual output comparison | How rendering & Apple Silicon optimization work |
| **DirectorForge** | Camera framing, motion & shot pacing test | How cinematography & shot direction work |
| **LearnForge** | Visualization engine & diagram generation test | Plain-English explanation of the learning concept |

---

## 3. Character Voiceover & Narration Standard

- **Default presenter:** **Kavi** (`kavi_kokoro_v1` / `am_puck`, Apache-2.0); **Mira** (`mira_kokoro_v1` / `af_heart`, Apache-2.0) or another original character may join when helpful.
- Use authorized **local** models first (no paid APIs/credits, no unauthorized voice cloning or real-person imitation).
- Apply `creatoros.voiceforge.pronunciation.PronunciationEngine` (verified Misaki IPA overrides on Kokoro) so technical terms and character names sound right without distorting subtitles.
- Audio requirements: natural pace & pauses, intelligible English, zero robotic chopping, zero excessive pitch manipulation, zero clipping/distortion, BGM ducked quietly below speech (`-16.0 to -14.0 LUFS`, `<= -1.0 dBTP`), accurate synchronized subtitles.
- **Standard narration structure:**
  `OPENING HOOK → INTRODUCE THE PROBLEM → EXPLAIN THE CONCEPT → SHOW THE IMPLEMENTATION → DEMONSTRATE THE RESULT → EXPLAIN LIMITATIONS → SUMMARIZE WHAT WE LEARNED → NEXT RESEARCH DIRECTION`

---

## 4. Experiment Learning Specification (Required Before Implementation)

Before coding any new experiment, define:
1. Learning objective
2. Prerequisite knowledge
3. Core concepts
4. New terminology (plain-English definitions)
5. Practical visual demonstration
6. Expected learning outcome (at least one concrete concept learned)
7. Knowledge-check questions
8. Further investigation

Avoid turning short explanations into bloated lectures — teach the essential concept crisply with diagrams, side-by-sides, real benchmark charts, highlighted architecture, examples, common mistakes, and honest limitations.

---

## 5. Ten Independent Experiment Completion Gates

Never collapse completion into one `"done"` flag, never mark a failed gate passed, and never claim subjective audio/visual quality passed without real inspection/listening:

1. `IMPLEMENTED`
2. `AUTOMATED_TESTED`
3. `ENGINEERING_VIDEO_RENDERED`
4. `ENGINEERING_VIDEO_QA_PASSED`
5. `EDUCATIONAL_VIDEO_RENDERED`
6. `EDUCATIONAL_VIDEO_QA_PASSED`
7. `LEARNING_MATERIAL_DOCUMENTED`
8. `METADATA_VALIDATED`
9. `GOOGLE_DRIVE_SYNCED`
10. `FINAL_ARCHIVE_VERIFIED`

*(Engineering completion and publication eligibility are tracked independently — failed/partial outputs are preserved as research evidence.)*

---

## 6. Archive, Metadata & Google Drive Synchronization

### Existing Render Sandbox Schema (No Breaking Keys)
Use the existing schema supported by `creatoros/render_sandbox.py`, `creatoros/sandbox_publisher.py`, and `codev2.gs`:
- `experiment_id` (`RS-NNNN`), `youtube_title` (`<= 100` chars), `youtube_description` (zero `<` or `>` characters!), `result`
- **Exactly 2 tags:** `["CreatorOS", "<primary technique/model>"]`
- Relationships: `parent_experiment_id`, `experiment_group`, `variant_type` (`"raw_benchmark"` or `"educational"`)
- Provenance & QA: `model_and_version`, `rendering_method`, `git_commit`, `resource_governor_profile`, `render_duration_s`, `video_duration_s`, `peak_memory_gb`, `sha256`, `file_size_bytes`, `qa_results`, `visual_assessment`, `known_failures`
- Educational fields: `narration_script_path`, `subtitle_srt_path`, `voice_profile`
- Publication gates: `license_status` (`COMMERCIAL_SAFE (...)`), `upload_policy` (`"ALLOW_PUBLIC"` or `"HOLD"`), `flags` (`[]` for eligible items)
- Place `experiment_objective`, learning objective, benchmark references, and reproduction commands cleanly in the sidecar description/`RESULTS.md` without inventing incompatible Apps Script keys.

### Google Drive Sync Protocol (10 Steps)
Use `rclone:gdrive-personal` (personal free OAuth quota, ₹0) or authorized `gdrive` tooling — **Metadata JSON first, MP4 video second**:
1. Check whether the remote file already exists.
2. Verify the metadata JSON record locally.
3. Calculate SHA-256 locally.
4. Upload without creating duplicates (skip exact size matches).
5. Verify remote file ID.
6. Verify remote file size.
7. Verify remote checksum (MD5/SHA-256 via `rclone lsjson --hash`) where supported.
8. Verify metadata JSON synchronization.
9. Write a local transfer receipt (`Render Sandbox/Reports/RS-NNNN_transfer.json`).
10. Update the archive registry & `docs/EXPERIMENT_REGISTRY.md`.

**Quota / network failure handling:** Never blindly retry uploads. Preserve all local files + metadata, mark sync state `PENDING`, continue unrelated engineering work, and resume safely later without duplicates.

### Strict Publishing Automation Protection
- **NEVER** delete, recreate, or alter Apps Script (`codev2.gs`) triggers, schedules, upload limits, channel IDs, authorization, duplicate checks, or licensing gates without explicit founder authorization.
- **NEVER** upload directly to YouTube.
- **`SYNCED` ≠ `PUBLISHED`.** Publication runs independently through `codev2.gs` and the Upload Manager sheet.

---

## 7. Licensing, Resource Constraints & Directory Layout

- **Licensing:** Verify separately — model license, weight license, generated-output terms, voice license, music license, SFX license, font license, character ownership, and required attribution. Non-monetization ≠ permission. Never clear `HOLD` without verified evidence.
- **Hardware & budget:** Apple M4 MacBook Air (16 GB unified memory), local-first, `eco_4gb` default, **₹0 spending**, no remote GPUs, no unauthorized large model downloads. Reuse cached models and shared assets.
- **Standard experiment directory layout** *(adapt to existing `experiments/<programme>/` conventions — zero duplicate competing trees)*:
  ```text
  experiments/<programme>/
    configs/   benchmarks/   results/   videos/ (raw + _edu)
    audio/     subtitles/    metadata/  qa/   reports/   RESULTS.md
  ```
  Preserve original sources and failed outputs; avoid copying large media unnecessarily.

---

## 8. Permanent Memory, Conflict Rule & Future Prompt Template

- **Mandatory start-of-assignment load order:**
  1. `AGENTS.md`
  2. `docs/CREATOROS_RESEARCH_CONSTITUTION.md` *(this file)*
  3. `PROJECT_MEMORY.md`
  4. `docs/CURRENT_STATE.md`
  5. `docs/ACTIVE_RESEARCH_CHECKPOINT.md`
  6. Applicable Forge-specific docs (`HARDWARE_PROFILE.md`, `CHARACTER_BIBLE.md`, `CONTENT_STANDARD.md`, `PUBLICATION_POLICY.md`, `EXPERIMENT_REGISTRY.md`, `LESSONS_LEARNED.md`)
- **Conflict rule:** If a new prompt omits or conflicts with any permanent rule here, **explicitly surface the conflict** — never silently discard permanent requirements.
- **When founder adds a durable requirement:** Update this constitution + `PROJECT_MEMORY.md` + `docs/DECISIONS.md` with date and rationale, preserving superseded text clearly.

### Future Assignment Prompt Checklist (`A`–`L`)
Automatically include in every new CreatorOS research prompt or plan:
- **A.** Engineering implementation requirements
- **B.** Learning objectives (8-item learning spec)
- **C.** Engineering test video requirements (Video A)
- **D.** Educational explanation video requirements (Video B, 10 questions)
- **E.** Character voiceover, pronunciation & narration requirements
- **F.** Automated testing, visual inspection & 4-track + human QA
- **G.** Persistent memory & checkpoint updates
- **H.** Google Drive synchronization (duplicate-safe, receipts)
- **I.** Metadata validation (`codev2.gs` schema, 2 tags, no `<`/`>`)
- **J.** Existing publication automation protection
- **K.** Licensing verification (code/weights/outputs/audio/fonts)
- **L.** Reproducibility, exact paths, commit SHAs & final reporting

---

## 9. Reusable Checklists

### Checklist 1 — Experiment Completion (10 Gates)
- [ ] `IMPLEMENTED` — isolated branch (`exp/*`), reusable modular code
- [ ] `AUTOMATED_TESTED` — unit + regression tests pass
- [ ] `ENGINEERING_VIDEO_RENDERED` — Video A generated (`raw_benchmark`)
- [ ] `ENGINEERING_VIDEO_QA_PASSED` — Tech QA + frame inspection (+ honest notes)
- [ ] `EDUCATIONAL_VIDEO_RENDERED` — Video B generated (`educational`, narrated)
- [ ] `EDUCATIONAL_VIDEO_QA_PASSED` — Tech + Edu + Audio QA (+ human listening status noted)
- [ ] `LEARNING_MATERIAL_DOCUMENTED` — 8-item spec + script + `.srt` + `RESULTS.md`
- [ ] `METADATA_VALIDATED` — `RS-NNNN.json`, 2 tags, `license_status`, policy, no `<`/`>`
- [ ] `GOOGLE_DRIVE_SYNCED` — Metadata first, MP4 second, size/hash verified, receipt saved
- [ ] `FINAL_ARCHIVE_VERIFIED` — `EXPERIMENT_REGISTRY.md` + `memory_check` pass (`errors=0`)

### Checklist 2 — Two-Video Production
- [ ] Video A & Video B saved as **separate** MP4s and **separate** `RS-NNNN` records linked via `parent_experiment_id`
- [ ] Video A demonstrates actual running system (not a static slide deck)
- [ ] Video B stands alone without requiring Video A first
- [ ] Video B answers all 10 required questions in plain, beginner-friendly English
- [ ] Kavi/Mira voices use local Apache-2.0 models + `PronunciationEngine` overrides
- [ ] Loudness `-16.0 to -14.0 LUFS`, true peak `<= -1.0 dBTP`, BGM ducked below speech
- [ ] Synced, readable mobile pill subtitles inside safe zones (zero ASR typos)
- [ ] Both contact sheets visually inspected; human listening review explicitly tracked (`PASS` or `PENDING`)

### Checklist 3 — Archive, Metadata & Drive Synchronization
- [ ] Checked highest `RS-NNNN` across **both** Main `RS` and `Non_Publishable/` before allocating
- [ ] Verified SHA-256 locally and confirmed no existing remote duplicate
- [ ] Verified model/weight/output/voice/music/SFX/font/asset licenses & attributions
- [ ] Raw/short/failed/partial clips routed to `Non_Publishable/` (`HOLD`); eligible edu videos to Main `RS` (`ALLOW_PUBLIC`, `flags: []`)
- [ ] Uploaded `Metadata/RS-NNNN.json` **before** matching MP4
- [ ] Verified remote Drive file ID, byte size, and MD5/SHA-256 checksum
- [ ] Saved `Render Sandbox/Reports/RS-NNNN_transfer.json` receipt
- [ ] Zero changes made to `codev2.gs`, triggers, schedules, upload caps, or channel IDs
- [ ] Reported `SYNCED` separately from `PUBLISHED`

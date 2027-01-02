# CreatorOS — Production & Learning Loop Rules (`docs/PRODUCTION_RULES.md`)

Permanent operational guardrails governing AnimeForge, LearnForge, Render Sandbox, and future Forge production runs.

> Canonical constitution: [CREATOROS_RESEARCH_CONSTITUTION.md](CREATOROS_RESEARCH_CONSTITUTION.md) · Single experiment registry: [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md).

---

## 1. Resource, Thermal & Budget Guardrails

1. **₹0 spend:** No paid APIs, remote GPUs, credits, or unapproved large model downloads (`HF_HUB_OFFLINE=1`).
2. **Apple M4 (16 GB unified memory):** Default `eco_4gb` (`taskpolicy -b nice -n 20`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`).
3. **One heavy job at a time:** Never run parallel VideoToolbox renders or concurrent MLX/TTS/Whisper processes.
4. **Preview-first rendering:**
   - Inside bounded learning iterations: render **low-resolution fast previews** (`360×640 @ 15 FPS` or compact skeletal clips).
   - Render **`1080×1920 @ 30 FPS`** high-res **only** for baseline, selected winner, transfer showcase, and final Video A / Video B.
5. **Bounded iterations — zero indefinite loops:**
   - Max `10` controlled iterations per skill cycle (`AF-WALK-01..10`).
   - Stop early on **plateau** (`patience=2`, `min_delta=0.5`), **time budget** (`180s` loop cap), **memory cap** (`2048 MB` RSS), or when human supervision is required.

---

## 2. Scientific Integrity & Promotion Rules

1. **Controlled single-factor changes:** Modify deliberate measurable parameters per iteration; do not randomize everything blindly.
2. **Zero fabrication:** Never clamp scores, invent benchmarks, or claim subjective quality passed without inspection.
3. **Never promote solely because newer:** A candidate is retained **only** if `auto_score > best_score`, `max_bone_len_err_px <= 0.05`, and `max_ground_penetration_px <= 1.0`. Worse candidates are recorded and marked `REJECTED` (preserving negative evidence).
4. **Transfer verification required:** Before saving a skill as `VALIDATED_SKILL` in `skill_library/`, test it unchanged on:
   - A different character rig/proportions,
   - Multiple walking speeds,
   - A different scene environment,
   - An `idle → walk → stop` transition.
5. **Exact terminology:** Never call parameter tuning, skill library curation, or code edits "neural model training".

---

## 3. Mandatory Archival, Branding & Publishing Rules

1. **Two-Video Rule:** Every major experiment batch outputs separate **Video A** (Engineering Test, `raw_benchmark` → `Non_Publishable/`, `HOLD`) and **Video B** (Educational Explanation, Kavi `am_puck`, **10 questions**, `educational` → `RS_Main`, `ALLOW_PUBLIC`, exactly 2 tags `["CreatorOS", "<technique>"]`, zero `<`/`>`).
2. **Brand hygiene:** Keep *WitLap/Pip* and *Ash & Thunder* (`Veer`/`Kaal`) strictly **excluded** from Render Sandbox.
3. **Automation safety:** Never edit `codev2.gs`, triggers, schedules, upload limits, or channel IDs. Never upload directly to YouTube. Sync `Metadata/` **first**, `Videos/` **second**, verify remote size & MD5 via `rclone:gdrive-personal`, write receipts, and report `SYNCED` ≠ `PUBLISHED`.
4. **Branch & privacy hygiene:** Develop on isolated `exp/*` branches; never merge to `main` without explicit founder approval; never commit secrets or local user-home absolute paths in memory docs or public metadata.

# CreatorOS — Repository Agent Instructions (`AGENTS.md`)

This file governs every AI coding, research, animation, audio, QA, and archival agent working in `https://github.com/pushp314/creatoros`.

## Mandatory Start-of-Assignment Protocol

Before designing, modifying code, running benchmarks, or generating videos, ALWAYS read:

1. `AGENTS.md` (this file)
2. **`docs/CREATOROS_RESEARCH_CONSTITUTION.md`** (**MANDATORY** permanent founder directive: two-video rule, 10-question educational standard, voiceover/learning spec, 10 completion gates, Drive sync & automation protection)
3. `PROJECT_MEMORY.md` (permanent founder requirements, mission, constraints, preferences)
4. `docs/CURRENT_STATE.md` (current branch, latest commit, verified capabilities, open defects)
5. `docs/ACTIVE_RESEARCH_CHECKPOINT.md` (resumable milestone state)
6. Task-relevant standards:
   - `docs/HARDWARE_PROFILE.md` (Apple M4 16 GB limits, Eco-Cap, Python venvs, cached models)
   - `docs/CHARACTER_BIBLE.md` (Kavi specs, palette, multi-view rigs, voice profile, expression rules)
   - `docs/CONTENT_STANDARD.md` (educational video structure, audio targets, branding, accuracy)
   - `docs/PUBLICATION_POLICY.md` (`codev2.gs` exact contract, Drive IDs, `Non_Publishable/`, holds)
   - `docs/EXPERIMENT_REGISTRY.md` & `docs/LESSONS_LEARNED.md` (avoid repeating failed work!)
7. Explicitly check for conflicts between new task instructions and permanent founder requirements (including the constitution). Do not silently overwrite permanent requirements.

## Mandatory End-of-Assignment Protocol

Before finishing any milestone or assignment, update:

1. `docs/CURRENT_STATE.md` (branch, HEAD commit, newly completed modules, unresolved defects)
2. `docs/DECISIONS.md` (architectural/research decisions and rationale, noting superseded rules)
3. `docs/EXPERIMENT_REGISTRY.md` (new `RS-NNNN` rows, linked raw/educational pairs, Drive IDs)
4. `docs/LESSONS_LEARNED.md` (new failures, root causes, fixes, honest limitations)
5. Run automated compliance: `.venv-core/bin/python -m creatoros.memory_check`

## Non-Negotiable Safety & Operating Rules

- **Zero unauthorized spending:** ₹0 budget. No paid APIs, no rented/remote GPUs, no paid credits, no NVIDIA-only dependencies.
- **No unauthorized large model downloads:** Use existing cached Hugging Face models first.
- **Local-first & Eco-Cap:** Target Apple M4 MacBook Air (16 GB unified memory). Start with `eco_4gb`; escalate only within authorized Eco-Cap profiles (`balanced_6gb`, `fast_8gb`).
- **Git branch isolation:** Never merge experimental branches (`exp/*`) into `main` without explicit founder approval.
- **No direct YouTube uploads / no Apps Script bypass:** Sync validated files to Google Drive (`Metadata/` first, `Videos/` second). Leave YouTube upload, cooldowns, caps, and queue scheduling strictly to the existing Apps Script (`codev2.gs`). Never edit `codev2.gs` without explicit authorization.
- **No destructive deletion without approval:** Never delete original character artwork, `trainingdata/`, unique source files, unarchived research, unverified backups, or `output/` directories.
- **Truthfulness & evidence:** Never fabricate metrics, clamp measurements to pass, hide failures, or claim smooth motion from contact sheets alone. Separate measured telemetry from subjective visual assessments and mark inferred preferences as `proposed` or `unconfirmed`.
- **No secrets or private paths:** Never write passwords, API keys, OAuth tokens, refresh tokens, or local user-home absolute paths into project memory, public metadata, or YouTube descriptions.
- **Separate concerns in QA:** Always report Technical QA, Animation QA, Audio QA, and Educational QA independently.
- **Keep Render Sandbox clean:** Exclude unrelated brands (`WitLap`/`Pip Check`, `Ash & Thunder`, `Still Frame Alibi`). Preserve failed experiments for research; route `< 10s`, redundant, or failed clips to `Non_Publishable/`.

## Verification Commands

```bash
# Memory & Render Sandbox compliance validator (stdlib + .venv-core)
.venv-core/bin/python -m creatoros.memory_check

# Core / Archive / Narrator / Publisher unit tests
.venv-core/bin/python -m unittest tests/test_render_sandbox.py tests/test_sandbox_publisher.py tests/test_sandbox_narrator.py tests/test_project_memory.py

# MotionForge II & III animation/physics/mesh tests (needs OpenCV)
.venv-mflux/bin/python -m unittest tests/test_motionforge_ii.py
```

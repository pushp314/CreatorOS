# CreatorOS — Render Sandbox Archive Protocol

The **Render Sandbox** is a local, offline, zero-cost archive for experimental CreatorOS renders (both successes and failures, comparisons, benchmarks, and prototypes).

## Directory Layout
Default path: `<repo>/Render Sandbox/` (override via `CREATOROS_SANDBOX_DIR` env var or `--archive-dir`).

```text
Render Sandbox/
├── Videos/              # RS-XXXX - Experiment Name - Result.mp4
├── Metadata/            # RS-XXXX.json (full sidecar metadata)
├── Reports/             # migration_report.md & migration_report.json
├── archive_index.json   # Atomic index + monotonic next_id_num
└── archive_index.csv    # Spreadsheet-friendly catalog
```

## Rules Enforced Automatically by `creatoros/render_sandbox.py`
1. **Unique monotonic IDs (`RS-0001`, `RS-0002`, …)** locked via `fcntl.flock`; never reused or overwritten.
2. **SHA-256 duplicate protection** before copying; original project assets are never moved or deleted.
3. **Standard naming:**
   - YouTube title (`≤ 100 chars`): `RS-0001 | Experiment Name | Result`
   - Local file: `RS-0001 - Experiment Name - Result.mp4`
   - Allowed results: `Passed`, `Failed`, `Partial`, `Prototype`, `Comparison`, `Benchmark`, `Inconclusive`.
4. **Exactly two tags:** `CreatorOS` + primary model, technique, or experiment category.
5. **Exclusions & safety:**
   - Automatically excludes **WitLap/Pip** and **Ash & Thunder** dedicated brand content.
   - Flags corrupted containers, third-party unverified files, non-commercial, and unclear-license outputs as `HOLD`.
   - Never auto-uploads or publishes anything without explicit approval.
6. **Unavailable measurements** (`peak_memory_gb`, `render_duration_s`, etc.) are stored strictly as `null`.

## CLI Usage
```bash
# Run initial migration of existing CreatorOS outputs
.venv-core/bin/python -m creatoros.render_sandbox --migrate

# Print current archive summary
.venv-core/bin/python -m creatoros.render_sandbox --status

# Use a custom location
CREATOROS_SANDBOX_DIR="/path/to/Render Sandbox" .venv-core/bin/python -m creatoros.render_sandbox --status
```

## Pipeline & Studio Integration
- `creatoros.pipeline.run_project(..., archive_to_sandbox=True)` (default `False`) archives eligible CLI renders cleanly after QA.
- Local Studio (`http://127.0.0.1:7860`) adds an optional **"Archive to Render Sandbox"** checkbox plus:
  - `GET /api/sandbox`
  - `POST /api/sandbox/archive/{project_name}`

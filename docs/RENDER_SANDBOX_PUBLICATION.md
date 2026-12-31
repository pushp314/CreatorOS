# Render Sandbox — Automated Publication Protocol (`sandbox_publisher.py`)

This adapter (`creatoros/sandbox_publisher.py`) delivers validated CreatorOS R&D experiments to the existing Google Drive archive consumed by `codev1.gs` (Google Apps Script). It **never** calls YouTube APIs, **never** touches Apps Script triggers, and **never** stores or reads OAuth tokens.

## Verified Destinations (Cross-Checked Live Against `codev1.gs`)

| Resource | Verified ID / Value | Note |
|---|---|---|
| Drive Parent (`Render Sandbox`) | `1pCM0cB8GeD6gcdmR_F96fUX0Q9zrczcF` | Owner: `kamalabai181@gmail.com`; writer: `pusprajsharma314@gmail.com` |
| Drive `Videos/` | `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-` | Note **`b`** (not `h`); prompt typo `...xhw-` returns 404 |
| Drive `Metadata/` | `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl` | Matches prompt and `Videos/` parent |
| Upload Manager Sheet | `1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg` | Per `codev1.gs` (note `Ll` and `M7`); not shared with local `gdrive` account |
| YouTube Channel (Apps Script only) | `Render Sandbox` (`UCH8nXynqz5PSXkJ3hi_JsUg`) | Verified solely inside `codev1.gs` |

## Important `codev1.gs` Contract Findings

1. **`upload_policy` values:** `generateMetadata()` reads `meta.upload_policy` (uppercased):
   - `"HOLD"` → sets Queue status `POLICY_HOLD`, `approved=false`, `visibility="private"`.
   - `"READY"` (any non-`HOLD` value) → sets Queue status `METADATA_READY`, `approved=false`, `visibility="private"`.
2. **Existing Apps Script gate:** `uploadApprovedVideos()` currently restricts uploads to `allowedIds = {RS-0001..RS-0007, RS-0013}` and checks `status === "POLICY_HOLD" || status === "READY"` (while `generateMetadata()` writes `"METADATA_READY"`). Update `codev1.gs` manually only with explicit authorization when ready to admit `RS-0014+`.
3. **Mandatory hold:** `RS-0008` through `RS-0012` remain `HOLD` pending Lightricks custom-license review.
4. **Excluded brands:** `witlap`, `pip-check`, `ash-and-thunder`, and `still-frame-alibi`.

## Lifecycle States

- `GENERATED` — rendered locally.
- `VALIDATED` — schema, FFprobe, SHA-256, QA (`11/11`), licensing (`COMMERCIAL_SAFE*`, `flags=[]`), `<=45 MB`, secret-leak scan, and visual review passed.
- `HELD` — failed any publication gate (kept locally or synced only with explicit `--allow-hold-sync`).
- `SYNCED` — **both** `Metadata/RS-XXXX.json` (uploaded first) and `Videos/RS-XXXX - ...mp4` (uploaded second) verified on Google Drive with matching byte sizes.
- `QUEUED` — discovered in the Upload Manager Sheet by `discoverNewExperiments()`.
- `PUBLISHED` — confirmed public YouTube video ID written back by Apps Script.

`SYNCED` does **not** mean `QUEUED` or `PUBLISHED`.

## CLI Usage

```bash
# Inspect highest RS-NNNN across local archive AND Google Drive
.venv-core/bin/python -m creatoros.sandbox_publisher --inspect-ids

# Validate one local experiment against all publication & codev1.gs rules
.venv-core/bin/python -m creatoros.sandbox_publisher --validate RS-0017

# Dry-run Google Drive delivery (no mutating commands executed)
.venv-core/bin/python -m creatoros.sandbox_publisher --sync RS-0017 --dry-run

# Transfer verified metadata JSON first, then MP4 video, with size verification
.venv-core/bin/python -m creatoros.sandbox_publisher --sync RS-0017
```

Structured logs append to `Render Sandbox/Reports/publish_log.jsonl`, and each completed transfer writes `Render Sandbox/Reports/RS-XXXX_transfer.json`.

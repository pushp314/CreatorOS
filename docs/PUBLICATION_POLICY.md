# CreatorOS — Render Sandbox Publication Policy (`docs/PUBLICATION_POLICY.md`)

**Active Apps Script Contract:** `codev2.gs` *(do NOT edit `codev2.gs` or triggers without separate founder authorization)*  
**YouTube Channel (Apps Script ONLY):** `Render Sandbox` (`UCH8nXynqz5PSXkJ3hi_JsUg`)  
**Repository:** `https://github.com/pushp314/creatoros`

---

## 1. Verified Live Google Drive Destinations

| Resource | Verified ID | Role / Note |
|---|---|---|
| Drive Parent (`Render Sandbox`) | `1pCM0cB8GeD6gcdmR_F96fUX0Q9zrczcF` | Owner `kamalabai181@gmail.com`; writer `pusprajsharma314@gmail.com` |
| Main `Videos/` (publishable) | **`1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`** | Note **`b`**, NOT `h` (typo `...xhw-` returns `404`) |
| Main `Metadata/` (publishable) | **`1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`** | Upload JSON **before** matching MP4 |
| `Non_Publishable/` root | `1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4` | Holds short/failed/redundant/raw-only clips (zero deletions) |
| `Non_Publishable/Videos/` | `11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe` | Non-publishable MP4 archive |
| `Non_Publishable/Metadata/` | `1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle` | Non-publishable JSON sidecars |
| Upload Manager Sheet | `1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg` | Used by Apps Script; returns `404` to local `gdrive` account |

**Always check the highest `RS-NNNN` across BOTH main AND `Non_Publishable/` folders** before allocating a new identifier!

---

## 2. Exact `codev2.gs` Eligibility Contract

From `codev2.gs` lines 409–416:

```javascript
function publicationEligible_(meta, archiveId) {
  const legacy = new Set(["RS-0001","RS-0002","RS-0003","RS-0004","RS-0005","RS-0006","RS-0007","RS-0013"]);
  const policy = String(meta.upload_policy || "").trim().toUpperCase();
  return meta.experiment_id === archiveId &&
    /^COMMERCIAL_SAFE(?:\s|$)/.test(String(meta.license_status || "")) &&
    Array.isArray(meta.flags) && meta.flags.length === 0 &&
    (policy === "ALLOW_PUBLIC" || (policy === "HOLD" && legacy.has(archiveId)));
}
```

### Mandatory Rules for Every New Publishable Video (`RS-0031+`)
1. `experiment_id` matches filename prefix `RS-NNNN` and `RS-NNNN.json`.
2. **`upload_policy`: `"ALLOW_PUBLIC"`** *(exact value — `"READY"` is legacy `codev1.gs` and fails `codev2.gs`!)*. Use `"HOLD"` for held/unverified/non-publishable items.
3. **`license_status`: `"COMMERCIAL_SAFE (...)"`** *(space immediately after `COMMERCIAL_SAFE`! `"COMMERCIAL_SAFE_WITH_CONDITIONS"` fails regex)*.
4. **`flags`: `[]`** (empty list — no unresolved corruption, privacy, secret, or licensing flags).
5. **Exactly 2 tags:** `["CreatorOS", "<primary technique/model>"]`.
6. **File size:** `<= 45 MB` (`SAFE_APPS_SCRIPT_MAX_BYTES`).
7. **Title:** `RS-NNNN | Readable Experiment Name | Result` (`<= 100 chars`), understandable without decoding internal shorthand.
8. **Description:** Must include `https://github.com/pushp314/creatoros`, tagline `Render Sandbox — Build. Render. Break. Repeat.`, objective, method, result, known limitations, attribution/AI disclosure where applicable, and **zero secrets or private user-home paths**.
9. **Routing:** Duration `>= 10.0s`, narrated/educational standard met, all mandatory QA checks passed → main `RS` folders. Otherwise (`< 10s`, redundant raw clip, failed technical/educational QA, or policy hold) → **`Non_Publishable/`**.

---

## 3. Lifecycle States (Never Conflate!)

`GENERATED` → `VALIDATED` → `SYNCED` (Drive verified: `Metadata/` first, `Videos/` second) → `QUEUED` (Apps Script `discoverNewExperiments()`) → `PUBLISHED` (Apps Script `uploadApprovedVideos()` writes 11-char `youtube_video_id`).  
Failed/unclear items are `HELD` (`POLICY_HOLD`).

## 4. Prohibited Actions

- Never upload directly to YouTube from local CLI/Python.
- Never reset upload attempt counters or bypass the 1-upload-per-execution cap, cooldowns, or policy holds.
- Never edit `codev2.gs` without explicit authorization.
- Never route `WitLap`, `Pip Check`, `Ash & Thunder`, or `Still Frame Alibi` content into Render Sandbox.
- Never rely on non-monetization alone as proof of licensing compliance.

## 5. Known Legacy Mismatches (Preserved, Not Modified)

- `RS-0008`–`RS-0012` (`LTX-Video-0.9.5`, Open RAIL-M 2025-03-05): carry `upload_policy: "READY"` and `COMMERCIAL_SAFE_WITH_CONDITIONS` (from `codev1.gs` era). Currently stored safely in `Non_Publishable/` because they are `2.0–4.1s` failed/partial tests.
- `RS-0017` (`VideoToolbox` benchmark): carries `upload_policy: "READY"` (kept in main `RS` since `12s`, `11/11` QA, `COMMERCIAL_SAFE`). Flagged for founder decision on updating to `"ALLOW_PUBLIC"` if desired.

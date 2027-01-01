# CreatorOS — Render Sandbox Experiment Registry (`docs/EXPERIMENT_REGISTRY.md`)

**Source of truth:** `Render Sandbox/archive_index.json` + `Render Sandbox/Reports/drive_curation_report.json`  
**Last Verified:** 2027-01-01 (`RS-0001` through `RS-0030`; next expected ID: **`RS-0031`** — re-verify Drive before allocating!)  
**Drive Location Legend:** `RS` = main publishable (`Videos/` `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-`, `Metadata/` `1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl`) · `NP` = `Non_Publishable/` (`Videos/` `11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe`, `Metadata/` `1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle`)

| RS ID | Drive | Result | Policy | License Prefix | Dur (s) | Render (s) | Peak RSS (GB) | Tags (exact 2) | Commit | Tech QA |
|---|---|---|---|---|---:|---:|---:|---|---|---|
| `RS-0001` | RS | Prototype | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 47.9 | 59.631 | null | `CreatorOS, Kokoro TTS` | `a4c8364` | True |
| `RS-0002` | RS | Passed | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 47.9 | null | null | `CreatorOS, Lip Sync` | `a4c8364` | True |
| `RS-0003` | RS | Prototype | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 29.9 | 28.68 | null | `CreatorOS, FLUX1 Schnell` | `a4c8364` | True |
| `RS-0004` | RS | Prototype | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 24.667 | 59.69 | null | `CreatorOS, Cartoon Engine` | `a4c8364` | True |
| `RS-0005` | NP | Comparison | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 3.5 | null | null | `CreatorOS, Depth Parallax` | `7dcb164` | null |
| `RS-0006` | RS | Passed | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 31.7 | 45.07 | null | `CreatorOS, FLUX2` | `12a4e4e` | True |
| `RS-0007` | RS | Passed | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 26.567 | 228.38 | null | `CreatorOS, Cutout Compositing` | `3de0002` | True |
| `RS-0008` | NP | Failed | `READY` *(v1)* | `COMMERCIAL_SAFE_WITH_CONDITIONS` | 2.042 | null | null | `CreatorOS, LTX Video` | `1f00859` | False |
| `RS-0009` | NP | Failed | `READY` *(v1)* | `COMMERCIAL_SAFE_WITH_CONDITIONS` | 2.042 | null | null | `CreatorOS, LTX Video` | `1f00859` | False |
| `RS-0010` | NP | Partial | `READY` *(v1)* | `COMMERCIAL_SAFE_WITH_CONDITIONS` | 2.033 | null | null | `CreatorOS, Anime FX` | `1f00859` | True |
| `RS-0011` | NP | Partial | `READY` *(v1)* | `COMMERCIAL_SAFE_WITH_CONDITIONS` | 2.033 | null | null | `CreatorOS, Anime FX` | `1f00859` | True |
| `RS-0012` | NP | Failed | `READY` *(v1)* | `COMMERCIAL_SAFE_WITH_CONDITIONS` | 4.1 | null | null | `CreatorOS, LTX Video` | `1f00859` | True |
| `RS-0013` | RS | Prototype | `HOLD` *(legacy)* | `COMMERCIAL_SAFE` | 50.833 | null | null | `CreatorOS, Eco Cap` | `1f00859` | True |
| `RS-0014` | NP | Comparison | `HOLD` | `COMMERCIAL_SAFE` | 12.0 | 17.87 | 0.460 | `CreatorOS, Camera Motion` | `1f00859` | False |
| `RS-0015` | NP | Comparison | `HOLD` | `COMMERCIAL_SAFE` | 12.0 | 19.26 | 0.475 | `CreatorOS, FLUX2` | `1f00859` | False |
| `RS-0016` | NP | Prototype | `HOLD` | `COMMERCIAL_SAFE` | 12.0 | 58.48 | 0.893 | `CreatorOS, Procedural Animation` | `1f00859` | False |
| `RS-0017` | RS | Benchmark | `READY` *(v1)* | `COMMERCIAL_SAFE` | 12.0 | 46.06 | 0.734 | `CreatorOS, VideoToolbox` | `1f00859` | True |
| `RS-0018` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 29.63 | 0.243 | `CreatorOS, Skeletal Rig` | `11226bd` | True |
| `RS-0019` | RS | Comparison | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 43.20 | 0.248 | `CreatorOS, Inverse Kinematics` | `11226bd` | True |
| `RS-0020` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 27.82 | 0.243 | `CreatorOS, Procedural Physics` | `11226bd` | True |
| `RS-0021` | RS | Comparison | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 40.82 | 0.250 | `CreatorOS, Verlet Physics` | `11226bd` | True |
| `RS-0022` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 34.21 | 0.237 | `CreatorOS, State Machine` | `11226bd` | True |
| `RS-0023` | NP | Passed | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 12.0 | 27.31 | 0.237 | `CreatorOS, Procedural Animation` | `11226bd` | True |
| `RS-0024` | RS | Comparison | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 29.55 | 0.234 | `CreatorOS, Forward Kinematics` | `93c7da3` | True |
| `RS-0025` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 33.82 | 0.250 | `CreatorOS, Skeletal Rig` | `93c7da3` | True |
| `RS-0026` | NP | Comparison | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 39.63 | 0.237 | `CreatorOS, Inverse Kinematics` | `93c7da3` | True |
| `RS-0027` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 42.79 | 0.249 | `CreatorOS, Procedural Physics` | `93c7da3` | True |
| `RS-0028` | NP | Prototype | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 45.45 | 0.251 | `CreatorOS, Character Rigging` | `93c7da3` | True |
| `RS-0029` | RS | Passed | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 56.66 | 0.251 | `CreatorOS, Motion Transfer` | `93c7da3` | True |
| `RS-0030` | RS | Passed | `ALLOW_PUBLIC` | `COMMERCIAL_SAFE` | 15.0 | 37.57 | 0.252 | `CreatorOS, Procedural Animation` | `93c7da3` | True |

**Summary:** `13` videos in main `RS` · `17` videos in `Non_Publishable/` · `30` total archived (`0` deleted).

## MotionForge III Completed Archive (`RS-0031`–`RS-0046`, 2027-01-01)

| RS ID | Group | Variant | Drive | Policy | Dur (s) | Render (s) | Peak RSS (GB) | Parent | Tech QA |
|---|---|---|---|---|---:|---:|---:|---|---|
| `RS-0031` | `MF3-A` | raw | NP | `HOLD` | 15.0 | 101.23 | 0.250 | null | True |
| `RS-0032` | `MF3-A` | edu | RS | `ALLOW_PUBLIC` | 45.0 | 101.64 | 1.382 | `RS-0031` | True |
| `RS-0033` | `MF3-B` | raw | NP | `HOLD` | 14.0 | 58.50 | 0.246 | null | True |
| `RS-0034` | `MF3-B` | edu | RS | `ALLOW_PUBLIC` | 50.9 | 124.34 | 1.303 | `RS-0033` | True |
| `RS-0035` | `MF3-C` | raw | NP | `HOLD` | 14.0 | 79.62 | 0.242 | null | True |
| `RS-0036` | `MF3-C` | edu | RS | `ALLOW_PUBLIC` | 53.4 | 131.51 | 1.305 | `RS-0035` | True |
| `RS-0037` | `MF3-D` | raw | NP | `HOLD` | 15.0 | 151.15 | 0.254 | null | True |
| `RS-0038` | `MF3-D` | edu | RS | `ALLOW_PUBLIC` | 55.2 | 123.22 | 1.385 | `RS-0037` | True |
| `RS-0039` | `MF3-E` | raw | NP | `HOLD` | 15.0 | 103.43 | 0.250 | null | True |
| `RS-0040` | `MF3-E` | edu | RS | `ALLOW_PUBLIC` | 48.0 | 118.41 | 1.382 | `RS-0039` | True |
| `RS-0041` | `MF3-F` | raw | NP | `HOLD` | 15.0 | 49.78 | 0.249 | null | True |
| `RS-0042` | `MF3-F` | edu | RS | `ALLOW_PUBLIC` | 51.1 | 129.03 | 1.379 | `RS-0041` | True |
| `RS-0043` | `MF3-G` | raw | NP | `HOLD` | 15.0 | 199.48 | 0.254 | null | True |
| `RS-0044` | `MF3-G` | edu | RS | `ALLOW_PUBLIC` | 48.7 | 117.94 | 1.383 | `RS-0043` | True |
| `RS-0045` | `MF3-H` | raw | NP | `HOLD` | 18.0 | 137.53 | 0.246 | null | True |
| `RS-0046` | `MF3-H` | edu | RS | `ALLOW_PUBLIC` | 55.3 | 135.91 | 1.625 | `RS-0045` | True |

**Updated Totals (MF3):** `21` videos in main `RS` · `25` videos in `Non_Publishable/` · `46` total archived (`RS-0001..RS-0046`).

## MotionForge IV Completed Archive (`RS-0047`–`RS-0064`, 2027-01-01)

| RS ID | Group | Variant | Drive | Policy | Dur (s) | Render (s) | Peak RSS (GB) | Parent | Tech QA |
|---|---|---|---|---|---:|---:|---:|---|---|
| `RS-0047` | `MF4-A` | raw | NP | `HOLD` | 14.0 | 32.95 | 0.253 | null | True |
| `RS-0048` | `MF4-A` | edu | RS | `ALLOW_PUBLIC` | 53.1 | 174.98 | 1.300 | `RS-0047` | True |
| `RS-0049` | `MF4-B` | raw | NP | `HOLD` | 15.0 | 63.88 | 0.256 | null | True |
| `RS-0050` | `MF4-B` | edu | RS | `ALLOW_PUBLIC` | 46.5 | 116.15 | 1.381 | `RS-0049` | True |
| `RS-0051` | `MF4-C` | raw | NP | `HOLD` | 14.0 | 236.91 | 0.261 | null | True |
| `RS-0052` | `MF4-C` | edu | RS | `ALLOW_PUBLIC` | 44.3 | 118.78 | 1.301 | `RS-0051` | True |
| `RS-0053` | `MF4-D` | raw | NP | `HOLD` | 15.0 | 130.15 | 0.260 | null | True |
| `RS-0054` | `MF4-D` | edu | RS | `ALLOW_PUBLIC` | 48.8 | 172.10 | 1.382 | `RS-0053` | True |
| `RS-0055` | `MF4-E` | raw | NP | `HOLD` | 14.0 | 33.41 | 0.250 | null | True |
| `RS-0056` | `MF4-E` | edu | RS | `ALLOW_PUBLIC` | 46.3 | 166.73 | 1.301 | `RS-0055` | True |
| `RS-0057` | `MF4-F` | raw | NP | `HOLD` | 14.0 | 41.57 | 0.250 | null | True |
| `RS-0058` | `MF4-F` | edu | RS | `ALLOW_PUBLIC` | 49.2 | 175.25 | 1.303 | `RS-0057` | True |
| `RS-0059` | `MF4-G` | raw | NP | `HOLD` | 14.0 | 116.46 | 0.303 | null | True |
| `RS-0060` | `MF4-G` | edu | RS | `ALLOW_PUBLIC` | 46.5 | 170.37 | 1.302 | `RS-0059` | True |
| `RS-0061` | `MF4-H` | raw | NP | `HOLD` | 14.0 | 35.91 | 0.259 | null | True |
| `RS-0062` | `MF4-H` | edu | RS | `ALLOW_PUBLIC` | 48.3 | 171.45 | 1.302 | `RS-0061` | True |
| `RS-0063` | `MF4-I` | raw | NP | `HOLD` | 28.0 | 253.40 | 0.388 | null | True |
| `RS-0064` | `MF4-I` | edu | RS | `ALLOW_PUBLIC` | 51.7 | 191.25 | 2.415 | `RS-0063` | True |

**Current Totals:** `30` videos in main `RS` · `34` videos in `Non_Publishable/` · **`64` total archived (`RS-0001..RS-0064`, next expected: `RS-0065`).**

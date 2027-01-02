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

**Updated Totals (MF4):** `30` videos in main `RS` · `34` videos in `Non_Publishable/` · `64` total archived (`RS-0001..RS-0064`).

## MotionForge V Archive (`RS-0065`–`RS-0086`, 2027-01-01)

| RS ID | Group | Variant | Drive | Policy | Dur (s) | Render (s) | Peak RSS (GB) | Parent | Tech QA |
|---|---|---|---|---|---:|---:|---:|---|---|
| `RS-0065` | `MF5-A` | raw | NP (`SYNCED`) | `HOLD` | 14.0 | 55.29 | 0.245 | null | True |
| `RS-0066` | `MF5-A` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 44.8 | 149.47 | 1.296 | `RS-0065` | True |
| `RS-0067` | `MF5-B` | raw | NP (`SYNCED`, 1 dup) | `HOLD` | 16.0 | 52.14 | 0.240 | null | True |
| `RS-0068` | `MF5-B` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 48.6 | 156.38 | 1.449 | `RS-0067` | True |
| `RS-0069` | `MF5-C` | raw | NP (`SYNCED`) | `HOLD` | 9.5 | 41.18 | 0.213 | null | True |
| `RS-0070` | `MF5-C` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 47.9 | 149.35 | 1.219 | `RS-0069` | True |
| `RS-0071` | `MF5-D` | raw | NP (`SYNCED`) | `HOLD` | 15.0 | 41.67 | 0.239 | null | True |
| `RS-0072` | `MF5-D` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 46.7 | 146.48 | 1.376 | `RS-0071` | True |
| `RS-0073` | `MF5-E` | raw | NP (`SYNCED`) | `HOLD` | 14.0 | 37.72 | 0.237 | null | True |
| `RS-0074` | `MF5-E` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 44.8 | 140.35 | 1.296 | `RS-0073` | True |
| `RS-0075` | `MF5-F` | raw | NP (`SYNCED`) | `HOLD` | 14.0 | 36.85 | 0.233 | null | True |
| `RS-0076` | `MF5-F` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 42.9 | 127.60 | 1.297 | `RS-0075` | True |
| `RS-0077` | `MF5-G` | raw | NP (`SYNCED`) | `HOLD` | 13.6 | 47.52 | 0.226 | null | True |
| `RS-0078` | `MF5-G` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 50.3 | 160.93 | 1.264 | `RS-0077` | True |
| `RS-0079` | `MF5-H` | raw | NP (`SYNCED`) | `HOLD` | 15.0 | 117.84 | 0.245 | null | True |
| `RS-0080` | `MF5-H` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 42.7 | 159.86 | 1.382 | `RS-0079` | True |
| `RS-0081` | `MF5-I` | raw | NP (`SYNCED`) | `HOLD` | 16.0 | 45.97 | 0.241 | null | True |
| `RS-0082` | `MF5-I` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 43.3 | 159.19 | 1.457 | `RS-0081` | True |
| `RS-0083` | `MF5-J` | raw | NP (`SYNCED`) | `HOLD` | 14.0 | 67.27 | 0.241 | null | True |
| `RS-0084` | `MF5-J` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 47.0 | 143.56 | 0.961 | `RS-0083` | True |
| `RS-0085` | `MF5-K` | raw | NP (`SYNCED`) | `HOLD` | 36.3 | 150.14 | 0.269 | null | True |
| `RS-0086` | `MF5-K` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 51.0 | 161.02 | 1.451 | `RS-0085` | True |
| `RS-0087` | `VF-LAB` | raw | NP (`SYNCED`) | `HOLD` | 58.5 | 186.54 | *(see JSON)* | null | True |
| `RS-0088` | `VF-LAB` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 67.0 | *(see JSON)* | *(see JSON)* | `RS-0087` | True |
| `RS-0089` | `SF-LAB` | raw | NP (`SYNCED`) | `HOLD` | 32.0 | 202.86 | null | null | True |
| `RS-0090` | `SF-LAB` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 68.5 | 142.68 | null | `RS-0089` | True |
| `RS-0091` | `FREECANVAS` | raw | NP (`SYNCED`) | `HOLD` | 72.0 | 244.35 | null | null | True |
| `RS-0092` | `FREECANVAS` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 59.7 | 114.72 | null | `RS-0091` | True |
| `RS-0093` | `AF-GENESIS` | raw | NP (`SYNCED`) | `HOLD` | 42.0 | 322.01 | null | null | True |
| `RS-0094` | `AF-GENESIS` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 99.4 | 232.82 | null | `RS-0093` | True |
| `RS-0095` | `STICKMAN-FIGHT` | raw | NP (`SYNCED`) | `HOLD` | 15.0 | 17.82 | 3.18 | null | True |
| `RS-0096` | `STICKMAN-FIGHT` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 92.2 | 203.88 | null | `RS-0095` | True |
| `RS-0097` | `CONTINUITYFORGE-I` | raw | NP (`SYNCED`) | `HOLD` | 26.5 | 14.80 | null | null | True |
| `RS-0098` | `CONTINUITYFORGE-I` | edu | RS (`SYNCED`) | `ALLOW_PUBLIC` | 96.6 | 44.70 | null | `RS-0097` | True |

**Current Totals:** `98` local archived (`RS-0001..RS-0098`, next expected: **`RS-0099`**) · **`98/98` synced on Drive** (`47` main `RS`, `51` `Non_Publishable/` + 1 untouched exact `RS-0067` dup). Transport for `RS-0070..RS-0098`: `rclone:gdrive-personal`. Internal AnimeForge iteration ledger (`AF-WALK-00..10`): `trainingdata/animeforge/learnforge.sqlite` & `experiments_export.jsonl`.

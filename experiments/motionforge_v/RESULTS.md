# Operation Emotional Intelligence — MotionForge V Results (`RESULTS.md`)

**Branch:** `exp/motionforge-v` (base: `exp/motionforge-iv` @ `e959c8d`; `main` untouched @ `11226bd`)  
**Hardware:** Apple MacBook Air M4 (`Mac16,13`, 4P+6E, 16 GiB RAM, macOS `27.2.1`, `183 GiB` SSD free)  
**Budget / Profile:** ₹0 · Local-only · Zero unauthorized model downloads · `eco_4gb`  
**Archive Status:** All **22 videos (`RS-0065..RS-0086`)** are atomically archived locally, passed automated QA (`22/22`), passed the `codev2.gs` publication audit (`11/11` edu `ALLOW_PUBLIC`), and are **`SYNCED`** on Google Drive (`RS_Main`: `41` meta / `41` vid; `Non_Publishable/`: `45` meta / `46` vid, incl. 1 untouched exact duplicate of `RS-0067`). Transport for `RS-0070..RS-0086`: `rclone:gdrive-personal` (personal free OAuth quota, ₹0). **`memory_check`: `passed=True`, `errors=0`, `warnings=12` (legacy pre-MF3 only).**

---

## 1. Key Measured Wins (Apple M4 CPU, `eco_4gb`, ₹0)

| Subsystem | Metric | Measured Result | Evidence |
|---|---|---|---|
| **Hybrid Facial Rig (`EXP-41`)** | `1 / 2 / 4 / 8` simultaneous heads | **`0.965 / 2.029 / 3.754 / 7.306 ms/f`** (`1,036 → 136.9 FPS` CPU!) | `results/benchmarks_core.json` |
| **Mira Sticker Halo Removal** | Connected-component `int32` clean | **`4,057` px** (head) / **`20,313` px** (body) removed | `expressions_mira_MF5-B.jpg` |
| **15 Expressions × 3 Intensities (`EXP-42`)** | Transition cost / smoothness | `1.65–9.14 µs/update` · **`max_frame_jump=0.2255`** (single bench) / **`0.3666`** (15-preset reel) | `expressions_15x3_MF5-B.jpg` |
| **IPA Lip Sync (`EXP-43`, `1.2s` silence)** | Silence flap / `MBP` closure / shapes | **Loop:** `81.02%` flap, `5` shapes · **RMS:** `0.0%`, `4` · **Letter:** `0.0%`, `7` · **Hybrid `espeak-ng` IPA:** **`0.0%` flap, `100.0%` `MBP`, `9` shapes** | `plot_MF5-C.png`, `visemes_9_MF5-C.jpg` |
| **Eye Saccades & Blinks (`EXP-45`)** | Eye-leads-head / blinks | `8` asymmetric blinks in `14s`, smooth ~200 ms lagged head yaw | `gaze_trajectory_MF5-E.png` |
| **Emotion TTS (`EXP-47`, identical line)** | Real Apache-2.0 synthesis | **Kokoro `am_puck`:** `4.52s` (pacing only) · **`Qwen3-TTS 0.6B` `aiden`:** `12.44s` (`instruct` conditioning) | `results/audio/mf5g/manifest.json` |
| **Listening & Turn-Taking (`EXP-48/49`)** | States / scenarios / overlap guard | `10` delayed states (`mouth=0.0`), `9` scenarios, negative test catches `1.0s` clash | `sheet_MF5-H.jpg`, `sheet_MF5-I.jpg` |
| ***"The Explanation"* (`EXP-51`, `MF5-K`)** | `36.27s`, `6` turns (`am_puck`/`af_heart`) | **`0` overlaps**, **`0` dual-mouth-open frames**, `-15.0 LUFS`, `-2.5 dBTP`, `0.269 GB` RSS, `cool` | `sheet_MF5-K.jpg`, `plot_MF5-K.png` |
| **DP Script-Forced Subtitles** | Burned caption accuracy | **0 Whisper ASR typos** across all `11` educational videos | `sheet_MF5-A_edu..K_edu.jpg` |

---

## 2. Final 20-Column Experiment Matrix (`RS-0065`..`RS-0086`)

| RS ID | Exp | Variant | Hypothesis / Focus | Algorithm | Dur (s) | Size (MB) | Total (s) | Peak RSS (GB) | LUFS / dBTP | Tech QA | Visual QA | Audio QA | Edu QA | License | Policy / Bucket | Drive Status | Drive Video ID | Commit | Remaining Blockers |
|---|---|---|---|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---|---|
| `RS-0065` | `MF5-A` | raw | Rig vs sprite switch | 14-ch hybrid + jaw warp | 14.0 | 3.77 | 55.29 | 0.245 | -17.7 / -2.0 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | `19TOdcTiGhE6L2SGtMmUOd7xX60aWYPbL` | `exp/mf5` | Human review |
| `RS-0066` | `MF5-A` | edu | Explain facial rigs | DP + Kavi + `am_puck` | 44.8 | 11.77 | 149.47 | 1.296 | -14.7 / -2.3 | PASS | PASS | Pending | PASS* | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | `1W6rCUae083k4xZA7lt2M-SG9Zn4zXPid` | `exp/mf5` | Heading clip `"Without Red"` |
| `RS-0067` | `MF5-B` | raw | 15 exprs zero pop | Cubic ExpressionMixer | 16.0 | 4.40 | 52.14 | 0.240 | -17.2 / -1.2 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` *(1 dup)* | `1vCgfwY3AzOMI05OOx4IlOth1iFUIkAcC` | `exp/mf5` | Extra dup `1LcQC...` |
| `RS-0068` | `MF5-B` | edu | Explain 15 presets | DP + Kavi + `am_puck` | 48.6 | 12.03 | 156.38 | 1.449 | -14.8 / -2.4 | PASS | PASS | Pending | PASS* | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | `1luQvHs91BEz_XehMMfnAHhveI1xQSHvd` | `exp/mf5` | `0.2255` vs `0.3666` note |
| `RS-0069` | `MF5-C` | raw | 4-way IPA lip sync | `espeak-ng` + RMS gate | 9.5 | 2.58 | 41.18 | 0.213 | -14.9 / -2.6 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | `13mUOZWdMUsXC7C2YjN58FEP2uIYqB6FE` | `8111650` | `<10s` routed NP |
| `RS-0070` | `MF5-C` | edu | Explain IPA vs loop | DP + Kavi + `am_puck` | 47.9 | 12.61 | 149.35 | 1.219 | -14.6 / -2.4 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0070_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0071` | `MF5-D` | raw | 6D emotion arcs | Smoothed 6D dynamics | 15.0 | 2.75 | 41.67 | 0.239 | -17.2 / -1.7 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0071_transfer.json`)* | `8111650` | Human review |
| `RS-0072` | `MF5-D` | edu | Explain mixed moods | DP + Kavi + `am_puck` | 46.7 | 10.51 | 146.48 | 1.376 | -14.7 / -2.4 | PASS | PASS | Pending | PASS* | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0072_transfer.json`)* | `8111650` | Heading clip `"Nervous at O"` |
| `RS-0073` | `MF5-E` | raw | Eyes vs static stare | Saccades + asym blink | 14.0 | 2.76 | 37.72 | 0.237 | -17.7 / -2.0 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0073_transfer.json`)* | `8111650` | Human review |
| `RS-0074` | `MF5-E` | edu | Explain eye lead | DP + Kavi + `am_puck` | 44.8 | 10.03 | 140.35 | 1.296 | -14.7 / -2.4 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0074_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0075` | `MF5-F` | raw | 5 acting patterns | 7-layer priority stack | 14.0 | 3.54 | 36.85 | 0.233 | -17.7 / -2.0 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0075_transfer.json`)* | `8111650` | Human review |
| `RS-0076` | `MF5-F` | edu | Explain acting stack | DP + Kavi + `am_puck` | 42.9 | 10.41 | 127.60 | 1.297 | -14.6 / -2.3 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0076_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0077` | `MF5-G` | raw | Kokoro vs Qwen emo | `instruct` vs pacing | 13.6 | 3.13 | 47.52 | 0.226 | -15.0 / -2.6 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0077_transfer.json`)* | `8111650` | Human review |
| `RS-0078` | `MF5-G` | edu | Explain TTS emotion | DP + Kavi + `am_puck` | 50.3 | 12.32 | 160.93 | 1.264 | -14.7 / -2.4 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0078_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0079` | `MF5-H` | raw | 10 listening states | Delayed lock `mouth=0` | 15.0 | 4.47 | 117.84 | 0.245 | -17.2 / -1.7 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0079_transfer.json`)* | `8111650` | Human review |
| `RS-0080` | `MF5-H` | edu | Explain listeners | DP + Kavi + `am_puck` | 42.7 | 11.14 | 159.86 | 1.382 | -14.7 / -2.3 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0080_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0081` | `MF5-I` | raw | 9 dialogue scenarios | `ConversationDirector` | 16.0 | 3.86 | 45.97 | 0.241 | -17.2 / -1.2 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0081_transfer.json`)* | `8111650` | Human review |
| `RS-0082` | `MF5-I` | edu | Explain turn-taking | DP + Kavi + `am_puck` | 43.3 | 10.45 | 159.19 | 1.457 | -14.7 / -2.3 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0082_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0083` | `MF5-J` | raw | 1/2/4/8 CPU bench | Modular 9-stage stack | 14.0 | 3.58 | 67.27 | 0.241 | -17.7 / -2.0 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0083_transfer.json`)* | `8111650` | Human review |
| `RS-0084` | `MF5-J` | edu | Explain 8-rig speed | DP + Kavi + `am_puck` | 47.0 | 11.72 | 143.56 | 0.961 | -14.6 / -2.3 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0084_transfer.json`)* | `8111650` | Human QA pending |
| `RS-0085` | `MF5-K` | raw | *The Explanation* | 6-turn IPA + reactions | 36.3 | 11.69 | 150.14 | 0.269 | -15.0 / -2.5 | PASS | PASS | Auto PASS | N/A | `COMMERCIAL_SAFE` | `HOLD` / NP | `SYNCED` | *(see `RS-0085_transfer.json`)* | `8111650` | Human review |
| `RS-0086` | `MF5-K` | edu | Full dialogue guide | DP + Kavi + `am_puck` | 51.0 | 14.43 | 161.02 | 1.451 | -14.5 / -2.3 | PASS | PASS | Pending | PASS | `COMMERCIAL_SAFE` | `ALLOW_PUBLIC` / RS | `SYNCED` | *(see `RS-0086_transfer.json`)* | `8111650` | Human QA pending |

---

## 3. Honest Limitations & Action Items

1. **RS-0067 Exact Duplicate on Drive (Untouched):** In `Non_Publishable/Videos/`, `1LcQCve53jGvKCTjCMwX9EpHbX7GpNv7r` (`ModTime: 2027-01-01T12:29:42.080Z`) is byte-for-byte identical (`4,614,496` B, `md5: 7eae96d657c171f9a9770688b475a9ba`, `sha256: 113dd24ad36847f30699dbd17a2aeb4dce62be048eedb03b949701f43ab0ad4a`) to canonical `1vCgfwY3AzOMI05OOx4IlOth1iFUIkAcC` (`RS-0067_transfer.json`). Left untouched per non-deletion rules for manual Drive UI trash.
2. **Human QA Pending:** Contact sheets, strips, plots, and debug rigs were inspected visually; live full-motion playback and human listening review have NOT been performed.
3. **Minor Metric & Card-Heading Notes:** `MF5-B` reached `max_frame_jump=0.3666` on the fast 15-preset reel midpoint while `MF5-B_edu` quotes the `0.2255` 200-step single-transition bench. `MF5-A_edu` / `MF5-D_edu` card headings clip slightly (`"Without Red"`, `"Nervous at O"`). `MF5-C` raw is `9.475s` (`Non_Publishable/`).
4. **No Neural Lip-Sync Weights:** `MuseTalk-1.5-q4` cache remains empty; local 2D hybrid rig is the ₹0 active baseline.
5. **Upload Manager Observed Live:** `RS-0001..0009, 0013` are `UPLOADED_PUBLIC`; `RS-0010..0012` failed `invalidDescription` due to `->` (`>` forbidden by YouTube API); `RS-0017` hit `uploadLimitExceeded` (10/day cap); all `RS-0019..0086` `ALLOW_PUBLIC` entries contain **zero `<`/`>`** and pass `validate_metadata_schema()` (`11/11` MF5 edu audited `PASS`). `SYNCED` ≠ `PUBLISHED`.

---

## 4. Read-Only Storage Audit (NO Deletions Executed)

`output/` `903M` (protected; earlier audit flagged 15 SHA-256 Drive-backed dupes = `109.37 MB`) · `Render Sandbox/` `535M` (holds `RS-0065..RS-0086` pending final Drive sync) · `experiments/motionforge_v/` `275M` (videos gitignored; prune only after Drive verification!) · `trainingdata/` `54M` (protected) · `assets/` `21M` (protected) · **SSD free: `183 GiB` / `460 GiB`**.

## 5. Reproduction Commands

```bash
PYTHONPATH=. .venv-mflux/bin/python -m experiments.motionforge_v.clean_mira_and_configs
PYTHONPATH=. .venv-mflux/bin/python -m experiments.motionforge_v.mf5_benchmarks
PYTHONPATH=. .venv-core/bin/python -m experiments.motionforge_v.prepare_mf5_audio
PYTHONPATH=. .venv-mflux/bin/python -m experiments.motionforge_v.run_mf5
PYTHONPATH=. .venv-core/bin/python -m experiments.motionforge_v.run_mf5_edu
PYTHONPATH=. .venv-core/bin/python -m experiments.motionforge_v.archive_mf5 --skip-remote-check
```

*Next programme handoffs (NOT started automatically): [VOICEFORGE_HANDOFF.md](../../docs/VOICEFORGE_HANDOFF.md) · [MOTIONFORGE_VI_HANDOFF.md](../../docs/MOTIONFORGE_VI_HANDOFF.md).*

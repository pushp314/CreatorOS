# Operation MotionForge III — Results, QA & Independent Review Package (`RESULTS.md`)

**Branch:** `exp/motionforge-iii` (isolated from `main`; branched from `exp/motionforge-ii` @ `96df763`)  
**Hardware:** Apple MacBook Air M4 (`Mac16,13`, fanless, 4P + 6E cores, 16 GiB unified memory, macOS `27.2.1`)  
**Profile / Cost:** `eco_4gb`, **₹0** total expenditure, zero paid APIs, zero remote GPUs, zero unauthorized model downloads  
**Licensing:** `COMMERCIAL_SAFE` (`Apache-2.0` FLUX.2 Klein 4B + Kokoro-82M + Depth-Anything-V2-Small + Qwen3-TTS-0.6B benchmark; `MIT` faster-whisper; `SIL OFL 1.1` DM Sans; original CreatorOS code/audio)  
**Playback Caveat:** Visual inspection used 8-tile contact sheets, 8-frame high-frequency motion strips (`1.0s` window), zoomed sprite previews, and telemetry plots. Contact sheets and strips **do not** substitute for full live playback + human listening review by the founder.

---

## 1. Regression Comparison: MotionForge II → MotionForge III

| Metric / Defect | MotionForge II (`RS-0024..RS-0030`) | MotionForge III (`RS-0031..RS-0046`) | Outcome |
|---|---:|---:|---|
| Scarf collar anchor | Approximated from `stand_hip_h` (spiked above head at `t=10.90s`) | Bound to evaluated `wb["torso"].end` + substep lerp + PBD lock | **`0.0%` max seg stretch** (`MF3-A`, `MF3-E`, `MF3-H`) |
| Translating stance foot slide (`walk`→`run`) | **`6.078 px/f`** (`MF2-C` IK) / `14.911 px/f` (FK) | **`0.295 px/f`** (`MF3-D` world-lock IK) vs `11.839 px/f` (FK) | **`-95.1%` vs MF2-C** (`40.1×` vs FK; target `<= 1.216 px/f` crushed!) |
| Treadmill vs world-space metric | Conflated (`~22 px/f` reported on stationary root) | Explicitly separated (`world_stance_slide` vs `treadmill_belt_err`) | Fixed & regression-tested |
| Bone-length / joint disconnect | `0.0 px` | **`0.0 px`** | Maintained |
| Ground penetration | `0.0 px` | **`0.0 px`** | Maintained |
| Audio true peak | `-0.9 dBFS` on `MF2-A` (above `-1.0 dBTP`) | **`-2.3` to `-7.5 dBTP`** across all 16 videos | **16/16 pass strict `<= -1.0 dBTP`** |
| Integrated loudness (Edu) | N/A (SFX-only raw demos) | **`-14.6` to `-14.7 LUFS`** | Centered in `-16..-14 LUFS` |
| Steady gait alternation (Foot-X corr) | Blended thigh `-0.36` | Walk **`-0.814`**, Run **`-0.882`**, Sprint **`-0.923`** | Clean opposite-phase cycles |
| Multi-view character assets | Single `3/4` view only | **`front`, `3/4`, `side`, `rear`** (`EXP-26`, Apache-2.0) | Hair hue warmth drift noted honestly |
| Limb deformation | Overlapping caps only | Rigid vs Overlap vs **LBS** vs **Bulge LBS** (`EXP-27`) | `0` inv tris ≤80°, `1` crease tri at `93.7°` |

---

## 2. Sub-Experiment Benchmarks

### `EXP-26` — Multi-View Kavi Turnaround (`flux2-klein-4b-mflux-q4` `edit`, `eco_4gb`)
- Sheet: [multiview_turnaround_EXP26.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge_iii/results/multiview_turnaround_EXP26.jpg) · Manifest: `assets/multiview/multiview_manifest.json`
- `front`: `72.37s`, `4.046 GB` MLX, `1.085 GB` RSS, `swap Δ +1024.9 MB`, `329×863`, `HSV corr 0.200`
- `side`: `71.89s`, `4.046 GB` MLX, `1.257 GB` RSS, `swap Δ +56.6 MB`, `268×858`, `HSV corr 0.516`
- `rear`: `73.35s`, `4.046 GB` MLX, `1.206 GB` RSS, `swap Δ +859.8 MB`, `319×857`, `HSV corr 0.319`
- **Honest visual finding:** Jacket (`#1D737D`), coral scarf (`#F49880`), cargo pants, shoes, and proportions match strongly across all 4 views; hair shifted subtly warmer dark brown vs cool blue-black in `3/4`, and the diagonal brown strap dropped on `side`/`rear`.

### `EXP-30` — Local Apache-2.0 Voice Benchmark (Offline, Same Technical Script)
- Data: [voice_benchmark.json](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge_iii/results/voice_benchmark/voice_benchmark.json)
- **`kokoro / am_puck`** *(Selected)*: `11.55s` audio in `6.065s` (`RTF 0.525`), **`WER 0.0714`** (nailed `"Kavi"`, `"inverse kinematics"`, `"pixels per frame"`)
- `kokoro / am_michael`: `12.80s` in `4.988s` (`RTF 0.390`), `WER 0.1429` (`"cutting and footsliding"`)
- `qwen3_tts / aiden`: `12.23s` in `19.091s` (`RTF 1.561`), `WER 0.1071` (mispronounced `"Kavi"` as `"Covey"`)
- **Honest lip-sync finding:** `~/.cache/huggingface/hub/models--mlx-community--MuseTalk-1.5-q4` holds only an empty `refs/` dir (no weights). Zero unauthorized downloads were run; built an 8-viseme (`X,A,E,I,O,U,M,F`) word-aligned cel-shaded 2D rig with skin-masked blinks and 6 expressions instead.

---

## 3. Final 15-Column Experiment Matrix (`RS-0031`..`RS-0046`)

| Exp | Archive ID | Hypothesis | Implemented Approach | Actual Outcome | Tech QA | Anim QA | Audio QA | Edu QA | Render (s) | Peak RSS | Policy / Bucket | Drive Video ID | Commit | Remaining Blockers |
|---|---|---|---|---|---|---|---|:---:|---:|---:|---|---|---|---|
| **MF3-A** (raw) | `RS-0031` | Exact torso-end anchor stops crouch scarf spike | 240 Hz PBD + lerped `wb["torso"].end` + `alimiter=0.74` | `0.0%` stretch, `0.759 px/f` slide, `-2.4 dBTP` | 11/11 PASS | PASS (sheet) | PASS (SFX) | N/A (raw) | `101.23` | `0.250 GB` | `HOLD` / `Non_Pub` | `1y-mN0YBKPFv1C6H0UooN54DejD-b2i-P` | `exp/mf3` | Human playback pending |
| **MF3-A** (edu) | `RS-0032` | Clear breakdown teaches anchor binding | Kokoro `am_puck` + SRT + Kavi badge + raw viewport | `45.0s`, `-14.7/-2.4`, `110` words | 11/11 PASS | PASS (sheet) | PASS* | PASS (7/7 Q) | `101.64` | `1.382 GB` | `ALLOW_PUBLIC` / `RS` | `14bAuPmcBTRUkb3iyRwKHnGgMeeCekLq-` | `exp/mf3` | Apps Script queue; human listen |
| **MF3-B** (raw) | `RS-0033` | FLUX.2 Edit yields 4 consistent views | Sequential q4 `edit` + Depth-Anything alpha | All 4 views clean; hair warmth drift | 11/11 PASS | PARTIAL (hair hue) | PASS (SFX) | N/A (raw) | `58.50` | `0.246 GB` | `HOLD` / `Non_Pub` | `1K42IyiI1JsSNVae8Ynp1E93n4QPLlqAQ` | `exp/mf3` | Strap absent side/rear |
| **MF3-B** (edu) | `RS-0034` | Turnaround sheet explains view consistency | Same template + `MF3-B` + `72s`/`4.05GB` bars | `50.9s`, `-14.6/-2.4`, `116` words | 11/11 PASS | PASS (sheet) | PASS* | PASS* (ASR typos) | `124.34` | `1.303 GB` | `ALLOW_PUBLIC` / `RS` | `13HRSMrEhEehOblxwfmJP5uVkXn3DcoEq` | `exp/mf3` | Whisper `"3 -quarter"` caption |
| **MF3-C** (raw) | `RS-0035` | LBS bends knees smoother than rigid cutouts | 4-panel Rigid / Overlap / LBS / Convex Bulge | Rigid cracks; LBS `0` inv ≤80°, `1` at `93.7°` | 11/11 PASS | PASS (honest `inv=1`) | PASS (SFX) | N/A (raw) | `79.62` | `0.242 GB` | `HOLD` / `Non_Pub` | `17Qu2VVMAJ3qM5UW8FN-l2CSqFVxZb9Ny` | `exp/mf3` | Extreme crease fold >90° |
| **MF3-C** (edu) | `RS-0036` | 4-panel explains skinning visually | Same template + `MF3-C` + `inv` bars | `53.4s`, `-14.7/-2.4`, `126` words | 11/11 PASS | PASS (sheet) | PASS* | PASS* (ASR typo) | `131.51` | `1.305 GB` | `ALLOW_PUBLIC` / `RS` | `17y6mA4XSKknaCERLYEMjEylNbtCanJka` | `exp/mf3` | Whisper `"without her bulge"` |
| **MF3-D** (raw) | `RS-0037` | Persistent world X lock cuts slide ≥80% | Latch on heel-strike + pelvis reach drop | **`0.295 px/f`** vs `11.839` FK (**`-95.1%` vs MF2-C**) | 11/11 PASS | PASS (sheet) | PASS (SFX) | N/A (raw) | `151.15` | `0.254 GB` | `HOLD` / `Non_Pub` | `12xpxdNEigNJGfg7L0FTBA3QwHYcgMQSI` | `exp/mf3` | Human playback pending |
| **MF3-D** (edu) | `RS-0038` | Split demo teaches "running on ice" fix | Same template + `11.839→6.08→0.295` bars | `55.2s`, `-14.7/-2.4`, `126` words | 11/11 PASS | PASS (sheet) | PASS* | PASS* (ASR typo) | `123.22` | `1.385 GB` | `ALLOW_PUBLIC` / `RS` | `1-rj7oLfC_PQrlP-1AtOGwA7tx1o3RYKs` | `exp/mf3` | Whisper `"start -stop"` |
| **MF3-E** (raw) | `RS-0039` | 240 Hz PBD + capsule stays stable in wind | Scarf + hair + hems + chest capsule + gusts | `0.0%` stretch; stop slide `1.313 px/f` | 11/11 PASS | PASS (sheet) | PASS (SFX) | N/A (raw) | `103.43` | `0.250 GB` | `HOLD` / `Non_Pub` | `1yFYCmt0wpy845nWILfk40Fe0R_SJRxyY` | `exp/mf3` | Abrupt stop `> 1.216 px/f` |
| **MF3-E** (edu) | `RS-0040` | Visualizes wind/capsule stability | Same template + `0.0%` stretch bars | `48.0s`, `-14.6/-2.4`, `120` words | 11/11 PASS | PASS (sheet) | PASS* | PASS (7/7 Q) | `118.41` | `1.382 GB` | `ALLOW_PUBLIC` / `RS` | `1t9XTVgVqC8T7LjIx_nUWoXiaNc04tWKx` | `exp/mf3` | Apps Script queue |
| **MF3-F** (raw) | `RS-0041` | Whisper visemes + 6 exprs animate Kavi | Skin-masked brows/blinks + 8-viseme mouth | Clean hair bangs; distinct `A/E/I/O/U/M/F` | 11/11 PASS | PASS (close-up) | PASS (voice) | N/A (raw) | `49.78` | `0.249 GB` | `HOLD` / `Non_Pub` | `1poscmtxg6L5zxd50KR5tCqnvylyT5dOK` | `exp/mf3` | No neural lip-sync weights |
| **MF3-F** (edu) | `RS-0042` | Explains voice & honest lip-sync limits | Same template + Kokoro vs Qwen3 speed bars | `51.1s`, `-14.7/-2.4`, `117` words | 11/11 PASS | PASS (sheet) | PASS* | PASS* (ASR typos) | `129.03` | `1.379 GB` | `ALLOW_PUBLIC` / `RS` | `1UXMdnwprzGTaVGfwp7EMaYSm_TXIHGaQ` | `exp/mf3` | Whisper `"QN3TTS"` / `"vice"` |
| **MF3-G** (raw) | `RS-0043` | Layered anime principles punch up math | 1:1 split: `1.0x` math vs `1.24x` + flash/smear | Same physics; visibly punchier right panel | 11/11 PASS | PASS (strip) | PASS (SFX) | N/A (raw) | `199.48` | `0.254 GB` | `HOLD` / `Non_Pub` | `1M194t8C-dY43FFPw2epWyzMR-XGA1Lan` | `exp/mf3` | Procedural smear arcs only |
| **MF3-G** (edu) | `RS-0044` | Shows why pure math looks stiff | Same template + `1.0x vs 1.24x` bars | `48.7s`, `-14.6/-2.3`, `101` words | 11/11 PASS | PASS (sheet) | PASS* | PASS (7/7 Q) | `117.94` | `1.383 GB` | `ALLOW_PUBLIC` / `RS` | `1P0tKxpcWO7N0m1YHvRMV-J7A6KTGRY6f` | `exp/mf3` | Apps Script queue |
| **MF3-H** (raw) | `RS-0045` | Integrated systems drive rooftop story | All modules + apex obstacle (`x=1804,h=296`) | Clean stride strip, `0.0%` stretch, `2.093 px/f` | 11/11 PASS | PASS (tiny tuft) | PASS (voice) | N/A (raw) | `137.53` | `0.246 GB` | `HOLD` / `Non_Pub` | `1c0oJWnu7iil1vp2ug1xZyePtL3LgDeF3` | `exp/mf3` | Tiny dark hair tuft in sprint |
| **MF3-H** (edu) | `RS-0046` | Full rooftop breakdown for viewers | Same template + `0.25GB` / `0.295` / `$0` bars | `55.3s`, `-14.6/-2.4`, `119` words | 11/11 PASS | PASS (sheet) | PASS* | PASS* (ASR typos) | `135.91` | `1.625 GB` | `ALLOW_PUBLIC` / `RS` | `1Cugi96BcUBGVPZVufl3xZTWmzYfR1oSC` | `exp/mf3` | Whisper `"Cavie"` / `"Vising"` |

*\*`PASS*`: automated loudness, true-peak, AV sync, and Whisper timing passed; human listening check pending. Note Drive CLI did not return `md5Checksum` (`md5: null`); all 16 remote videos passed exact byte-size verification (`Metadata/` uploaded first, `Videos/` second). All 16 are `SYNCED` (NOT `QUEUED`/`PUBLISHED` — Apps Script `codev2.gs` owns YouTube upload).*

---

## 4. Storage Audit & Cleanup Proposal (Phase 15 — NO Deletions Executed!)

| Location | Size | Status | Proposal |
|---|---:|---|---|
| `output/` | `903M` | Untouched | **Contains 15 exact SHA-256 Drive-backed MP4 dupes (`109.37 MB`)** — await founder approval before moving/removing those 15 only; preserve WitLap (`~211M`), Ash & Thunder (`~77M`), and unarchived audio/stills. |
| `trainingdata/` | `54M` | Untouched | **Keep permanently** (reference simulation + videos). |
| `experiments/` | `33M` + MF3 MP4s | Tracked code/sheets | Keep code, rigs, sheets, strips, plots, SRTs. Proposal: after verifying Drive download recovery, local `experiments/motionforge_iii/videos/*.mp4` can optionally be pruned later (~`185 MB`) if SSD drops low (`184 GiB` currently free). |
| `Render Sandbox/` | `444K` (+ MF3 local copies) | Verified on Drive | Local MP4 copies in `Render Sandbox/Videos/` may be pruned only after founder approval + optional full download hash check. |
| `.venv-*` | `3.7G` total | Active | Keep all 4 isolated venvs. |
| `~/.cache/huggingface/hub/` | `~19.7G` | Active | Do NOT delete `flux2-klein-4b`, `Kokoro-82M`, `Qwen3-TTS`, `faster-whisper`, or `Depth-Anything-V2`. Optional: `anima-turbo` (`2.9G`, NC only) & empty `MuseTalk` stub (`4K`) if unneeded. |

---

## 5. Independent Review Evidence & MotionForge IV Roadmap

- **All evidence under `experiments/motionforge_iii/results/`:** `sheet_MF3-*.jpg`, `strip_MF3-*.jpg`, `plot_MF3-*.png`, `multiview_turnaround_EXP26.jpg`, `voice_benchmark/voice_benchmark.json`, `benchmarks.json`, `edu_benchmarks.json`.
- **All educational sidecars under `experiments/motionforge_iii/edu/MF3-*/`:** `script.txt`, `storyboard.json`, `explanation.md`, `subtitles.srt`, `subtitles.ass`, `audio_config.json`, `licenses.json`.
- **Drive sync summary:** `Render Sandbox/Reports/mf3_drive_sync_summary.json` (16/16 receipts).
- **Recommended MotionForge IV assignment:**
  1. **Script-forced subtitle display alignment** (keep original script text for burned captions/SRT, using Whisper *only* for timestamps — eliminates `"Cavie"` / `"QN3TTS"` / `"without her bulge"` / `"3 -quarter"` typos!).
  2. **Multi-view runtime rig switching** (cut `front`, `side`, `rear` Kavi views into 14-part meshes so `side` runs automatically use the true side profile torso & head + fix hair-tuft blending!).
  3. **Outer/inner crease constraint for >90° LBS bends** (eliminates the single `inv=1` triangle at `93.7°`!).
  4. **Pymunk rigid-body impacts (`EXP-09`/`EXP-12`) + Studio timeline/rig editor** (live scrub, selective shot re-renders, DAG caching).
  5. **Independent human listening + full-playback QA sign-off** across `RS-0032`..`RS-0046`.

# Operation MotionForge IV — Results & Final Experiment Matrix (`RESULTS.md`)

**Branch:** `exp/motionforge-iv` (base: `exp/motionforge-iii` @ `c6c05ae`; `main` untouched @ `11226bd`)  
**Hardware:** Apple M4 MacBook Air (`Mac16,13`, 4P+6E, 16 GiB RAM, macOS `27.2.1`, AC power, `183 GiB` SSD free)  
**Budget & Profile:** ₹0 · Local-only · Zero unauthorized model downloads · `eco_4gb`  
**Archive & Drive Status:** **`SYNCED`** (`RS-0047..RS-0064`, `9` raw → `Non_Publishable/` `HOLD`, `9` edu → main `RS` `ALLOW_PUBLIC`, `Metadata/` first → `Videos/` second, exact byte-size matched; **`md5: null` from `gdrive` CLI**). **NOT yet YouTube-`PUBLISHED`** (awaiting Apps Script `codev2.gs` trigger on separate account; Upload Manager Sheet returns `404` to local `gdrive` CLI).

---

## 1. Original Second Character (`Mira`, Apache-2.0)

- **Model:** `mflux-community/flux2-klein-4b-mflux-q4` (`txt2img`, `seed=4201`, `eco_4gb`) + `Depth-Anything-V2-Small-hf` (Apache-2.0)
- **Measured Generation:** `60.81s` · `2.873 GB` peak MLX · `1.064 GB` peak RSS · `0.0 MB` swap Δ · `cool`
- **Asset:** `experiments/motionforge_iv/assets/mira/mira_neutral.png` (`260×879` RGBA, SHA-256 `00f4060a1467be753f9613216ad8a9a60d47b5c159696a63891db07a4049177b`)
- **Voice:** `kokoro / af_heart` (Apache-2.0, cached locally; Kavi uses `kokoro / am_puck`)
- **Honest Rig Caveat:** Mira currently uses a **single neutral sprite puppet** with grounded breathing/bob/tilt, edge-trimmed ink outline, and a matched mustard-amber articulated forearm reach overlay — **not** a 14-part multi-view turnaround mesh like Kavi.

---

## 2. Measured M4 Scalability Benchmarks (`results/scalability.json`)

| Subsystem | Scale | Measured Result | Notes |
|---|---:|---|---|
| **Collision (`EXP-32`)** | `10` bodies | `45 → 1` checks (`0.008 → 0.006 ms`, `1.35×`) | `contacts_match: true` |
| **Collision (`EXP-32`)** | `50` bodies | `1,225 → 7` checks (`0.176 → 0.027 ms`, `6.60×`) | `contacts_match: true` |
| **Collision (`EXP-32`)** | `100` bodies | `4,950 → 27` checks (`0.713 → 0.058 ms`, `12.25×`) | `contacts_match: true` |
| **Collision (`EXP-32`)** | `250` bodies | `31,125 → 220` checks (`4.568 → 0.208 ms`, **`22.0×`**) | `40` contacts, identical |
| **Characters (`EXP-35`)** | `1 / 2 / 4 / 8` rigs | `3.536 / 7.201 / 14.405 / 29.151 ms/f` | `min_sep_px: 160.0` |
| **Weather Pool (`EXP-38`)** | `100 / 500 / 1000` ptc | `0.0091 / 0.0099 / 0.0114 ms/f` | Vectorized NumPy pool |
| **Constraints (`EXP-37`, 150f)** | XPBD vs Damped Spring | **`0.786%`** vs **`446.881%`** max stretch | `568×` tighter in 150f bench |
| **Constraints (`MF4-F`, 420f video)** | XPBD vs Damped Spring | **`1.161%`** vs **`486.118%`** max stretch | `418.7×` tighter in 14s render |

*(Note: `MF4-F_edu` narration cites the `150`-frame `scalability.json` values `446.881%` vs `0.786%`; the embedded `420`-frame `MF4-F` video reached `486.118%` vs `1.161%`.)*

---

## 3. Final 19-Column Experiment Matrix (`RS-0047`..`RS-0064`)

| RS ID | Group | Variant | Drive | Policy | Parent | Dur (s) | Size (MB) | Total (s) | Peak RSS (GB) | Swap Δ (MB) | Thermal | LUFS | True Peak (dBTP) | Tech QA | Anim QA (visual) | Audio QA (auto) | Edu QA (captions) | Drive Video ID |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|---|---|
| `RS-0047` | `MF4-A` | raw | NP | `HOLD` | null | 14.0 | 2.69 | 32.95 | 0.253 | 0.0 | cool | -18.0 | -1.9 | PASS | PASS (CCD `TOI=0.583`) | Auto PASS | N/A (raw) | `1I_mTrUWsMeRL_tM985pIQL0HEAI9EkIy` |
| `RS-0048` | `MF4-A` | edu | RS | `ALLOW_PUBLIC` | `RS-0047` | 53.1 | 12.45 | 174.98 | 1.300 | 0.0 | cool | -14.6 | -2.4 | PASS | PASS (`talk=73.0%`) | Pending human | PASS (0 ASR typos) | `19m3LFf_wem36ifshevEHd2ZEq3RvNPNH` |
| `RS-0049` | `MF4-B` | raw | NP | `HOLD` | null | 15.0 | 3.56 | 63.88 | 0.256 | 0.0 | cool | -17.8 | -2.1 | PASS | PASS (stack `SLP`/dominoes) | Auto PASS | N/A (raw) | `1ydW_bWrO5KYROV3MrA-Zw3omMP1sV5jt` |
| `RS-0050` | `MF4-B` | edu | RS | `ALLOW_PUBLIC` | `RS-0049` | 46.5 | 11.11 | 116.15 | 1.381 | 0.0 | cool | -14.7 | -2.3 | PASS | PASS (`talk=72.6%`) | Pending human | PASS (0 ASR typos) | `1Vlj1Jcy8CVJmT6Dl37BKuuQJzCtBWkUc` |
| `RS-0051` | `MF4-C` | raw | NP | `HOLD` | null | 14.0 | 7.13 | 236.91 | 0.261 | -8.0 | cool | -22.8 | -2.2 | PASS | PASS (`0.0` vs `68.77 px`) | Auto PASS | N/A (raw) | `1mqjDfdgL0eZT9S9qyfYLVvrtNWAQBEGU` |
| `RS-0052` | `MF4-C` | edu | RS | `ALLOW_PUBLIC` | `RS-0051` | 44.3 | 13.77 | 118.78 | 1.301 | 0.0 | cool | -14.6 | -2.4 | PASS | PASS (`talk=73.6%`) | Pending human | PASS (0 ASR typos) | `1TxjbsC9UtVDlU1FRh2KDb0_lZsdBSsvW` |
| `RS-0053` | `MF4-D` | raw | NP | `HOLD` | null | 15.0 | 6.58 | 130.15 | 0.260 | 0.0 | cool | -16.6 | -1.3 | PASS | PASS (`sep=215 px`, `0` err) | Auto PASS | N/A (raw) | `1DQsWszMNg7V6D3t85i3uk_GewhVKPyA1` |
| `RS-0054` | `MF4-D` | edu | RS | `ALLOW_PUBLIC` | `RS-0053` | 48.8 | 15.24 | 172.10 | 1.382 | 0.0 | cool | -14.6 | -2.4 | PASS | PASS (`talk=71.8%`) | Pending human | PASS (0 ASR typos) | `1ZMVJsTRAC9UPaDsuoK0w4CzrC0UGRATR` |
| `RS-0055` | `MF4-E` | raw | NP | `HOLD` | null | 14.0 | 2.12 | 33.41 | 0.250 | 0.0 | cool | -27.0 | -2.7 | PASS | PASS (`replan<=0.914 ms`) | Auto PASS | N/A (raw) | `1ZP0-f3j0KbhFyT41U5pYmPzbt9Go_19q` |
| `RS-0056` | `MF4-E` | edu | RS | `ALLOW_PUBLIC` | `RS-0055` | 46.3 | 9.46 | 166.73 | 1.301 | 0.0 | cool | -14.6 | -2.3 | PASS | PASS (`talk=71.0%`) | Pending human | PASS (0 ASR typos) | `109ZkXsHWMZkyPdRXI_fG5Yiu2LzP7XE8` |
| `RS-0057` | `MF4-F` | raw | NP | `HOLD` | null | 14.0 | 3.72 | 41.57 | 0.250 | 0.0 | cool | -14.8 | -2.6 | PASS | PASS (`1.16%` vs `486.1%`) | Auto PASS | N/A (raw) | `1RxDnJYVosSyWHurUDYjLx3dq1YVqDouW` |
| `RS-0058` | `MF4-F` | edu | RS | `ALLOW_PUBLIC` | `RS-0057` | 49.2 | 13.23 | 175.25 | 1.303 | 0.0 | cool | -14.8 | -2.3 | PASS | PASS (`talk=70.7%`) | Pending human | PASS (note 150f vs 420f) | `1jbcil_RtQX_J-IYdARJM3AfKjhcOUBQe` |
| `RS-0059` | `MF4-G` | raw | NP | `HOLD` | null | 14.0 | 7.83 | 116.46 | 0.303 | 0.0 | cool | -15.0 | -4.2 | PASS | PASS (1000 rain + ripples) | Auto PASS | N/A (raw) | `1LVAhA6zSkSA4TJ1SGIhlkNz56Ecn9bwP` |
| `RS-0060` | `MF4-G` | edu | RS | `ALLOW_PUBLIC` | `RS-0059` | 46.5 | 26.07 | 170.37 | 1.302 | 0.0 | cool | -14.7 | -2.3 | PASS | PASS (`talk=71.3%`) | Pending human | PASS (0 ASR typos) | `1-4zCWc5PeUNsCpyB2yfrw0wCa697D63-` |
| `RS-0061` | `MF4-H` | raw | NP | `HOLD` | null | 14.0 | 2.37 | 35.91 | 0.259 | 0.0 | cool | -15.5 | -1.5 | PASS | PASS (pan + waveform) | Auto PASS | N/A (raw) | `1_l1HpXhHPn9qpiGZJP1mhwIqOXuYPJ9S` |
| `RS-0062` | `MF4-H` | edu | RS | `ALLOW_PUBLIC` | `RS-0061` | 48.3 | 10.38 | 171.45 | 1.302 | 0.0 | cool | -14.6 | -2.4 | PASS | PASS (`talk=72.3%`) | Pending human | PASS (0 ASR typos) | `18iTKCUe-Q5v94s_qdRvKVW9XA2RhV65M` |
| `RS-0063` | `MF4-I` | raw | NP | `HOLD` | null | 28.0 | 15.36 | 253.40 | 0.388 | 0.0 | cool | -17.9 | -2.5 | PASS | Partial (crate/flag polish) | Auto PASS | N/A (raw) | `1yyWYmeX3tzPoYUyLGwhDSHJJIaOrG_E-` |
| `RS-0064` | `MF4-I` | edu | RS | `ALLOW_PUBLIC` | `RS-0063` | 51.7 | 22.78 | 191.25 | 2.415 | 0.0 | cool | -14.6 | -2.3 | PASS | PASS (`talk=72.7%`) | Pending human | PASS (0 ASR typos) | `1MV9A7JvlbG2suSEvPZ0X4Kn0KT2VsE_N` |

*(Edu `Total (s)` = `narrate_time_s + render_total_time_s` from `edu_benchmarks.json`. Raw audio LUFS varies honestly on sparse SFX demos like `MF4-E` `-27.0 LUFS`; all true peaks are strictly `<= -1.3 dBTP`.)*

---

## 4. Honest Limitations & Open Defects

1. **Human QA Pending:** Contact sheets, 8-frame strips, and telemetry plots were inspected directly; full live-motion playback and human listening review have NOT been performed.
2. **`MF4-I` Minor Visual Polish Items:** In `MF4-I`, Kavi walked past `crate_x` faster than its `48 px/s` slide speed (so the crate trails behind him around `t=12–16s`); the XPBD rooftop flag draws as a rounded coral tube rather than a tall rectangular banner cloth; `MF4-C` row C displays `lean_comp=-12.0 deg` numerically and achieves `0.0 px` IK lock without applying visible torso rotation tilt to the drawn sprite yet.
3. **`MF4-B` External Wall Impulse:** `P_x` shifts during wall bounces in the `5kg`/`1kg` arena (expected external impulse; pure wall-free elastic conservation is covered by `tests/test_motionforge_iv.py`).
4. **Intra-Segment Word Timing:** `edu_composer_v4.py` eliminated Whisper ASR typos completely via script-forced display alignment, using proportional character-length timing inside each segment's Whisper `[start, end]` span rather than DP/phoneme forced alignment.
5. **External / Unchanged Blockers:** Upload Manager Google Sheet returns `404` to local `gdrive` CLI; `MuseTalk-1.5-q4` cache remains empty; `MF4-D`/`MF4-I` use single neutral sprite + IK reach sleeve for Mira.

---

## 5. Read-Only Storage Audit Proposal (NO Deletions Performed)

| Location | Measured Size | Status / Proposal |
|---|---:|---|
| `output/` | `903M` | **Keep untouched** (contains historical projects; earlier scan identified 15 exact SHA-256 Drive-backed duplicate MP4s = `109.37 MB` — eligible for optional founder-approved cleanup only after double-checking Drive) |
| `Render Sandbox/` | `175M` | **Keep local mirror** (now holds `RS-0047..RS-0064` videos + JSONs synced to Drive; optional cleanup of local synced `Videos/` MP4s only if founder wants space freed) |
| `trainingdata/` | `54M` | **Protected — never delete** |
| `assets/` | `21M` | **Protected — never delete** |
| `experiments/motionforge_iv/` | `3.9M` (code/JSON/sheets; videos gitignored) | **Keep** |
| SSD free space | **`183 GiB` / `460 GiB`** | Healthy (`7%` volume used on root snapshot) |

*See [MOTIONFORGE_V_HANDOFF.md](file:///Users/pushp/Desktop/CreatorOS/docs/MOTIONFORGE_V_HANDOFF.md) for Phase 21 readiness and next steps.*

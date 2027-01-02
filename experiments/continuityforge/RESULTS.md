# Operation ContinuityForge I — Results Report (`experiments/continuityforge/RESULTS.md`)

**Branch:** `exp/continuityforge` (base: `exp/stickman-fight @ 682ee53`; `main` untouched @ `11226bd`)  
**Hardware:** Apple M4 MacBook Air (`16 GiB` unified RAM, `177 GiB` free SSD, `eco_4gb` profile)  
**Budget:** ₹0 · **Large model downloads:** `0.0 GB` (`1.05 MB` total for 2 Apache-2.0 Kokoro Hindi voice files)

---

## 1. Delivered Modules & Tests

- `experiments/continuityforge/`: `inspector.py`, `frames.py`, `scenes.py`, `adapters.py`, `color_match.py`, `normalize.py`, `voice_continuity.py`, `assembler.py`, `run_benchmark.py`, `render_raw.py`, `build_edu.py`, `archive_cf.py`
- `docs/CONTINUITYFORGE_RESEARCH.md` — live Hugging Face REST API audit of `FastMetal-1.3B-QAD` (`13.40 GB`, Apache-2.0, T2V-only on MLX), `FastMetal-5B-QAD` (`19.52 GB`, gated), `FastMetal-14B-QAD` (excluded), `Blaizzy/mlx-video`, `ml-explore/mlx-examples/video/wan2.1`, `dgrauet/ltx-2.3-mlx-q4` (`59.69 GB`, LTX-2.x Community License), and local cached `flux2-klein-4b-mflux-q4` (`4.3 GB`, Apache-2.0).
- Unit tests (`tests/test_continuityforge.py`): **`4/4` PASS** (`0.069s`), including the dark-slate + horizon-line regression test for `compute_reframe_window`.

---

## 2. Quantitative Benchmark Results (`CF-BENCH-001`)

| Metric | Before | After / Result | Notes |
|---|---:|---:|---|
| **`FLUX.2 Klein 4B Edit` continuation (`eco_4gb`, `576×1024`, 4 steps)** | — | **`123.27s`** (`793,415 B`) | Offline cached `Apache-2.0` model |
| **LAB mean ΔE (seam)** | `38.62` | **`7.17`** (`-81.4%`) | Reinhard LAB (`strength=0.85`) |
| **Luma delta (seam)** | `46.52` | **`8.63`** (`-81.4%`) | Exposure/dusk tone restored |
| **SSIM (first frame)** | `0.3396` | **`0.5094`** (`+50.0%`) | Structural match improved |
| **PSNR (first frame)** | `9.58 dB` | **`19.19 dB`** | `+9.61 dB` |
| **HSV histogram correlation** | `0.0420` | **`0.3137`** (`7.5×`) | Global tone matched |
| **Character-aware `16:9 → 9:16` reframe error** | `420.0 px` | **`0.0 px`** | Fixed `Y >= 65` skin floor + vertical Sobel |
| **Stitched 9.03s episode (`1080×1920 @ 30 FPS`)** | — | **`QA=True` (`-16.2 LUFS`, `-2.3 dBTP`)** | `270` frames, VideoToolbox H.264/AAC |
| **Temporal flicker (continuation vs source tail)** | `2.582 / 123.963` | **`0.043 / 0.193`** | Mean / max luma jump (MAD `6.187` vs `1.797`) |
| **Scene cuts detected** | — | `7` (`STICKMAN-FIGHT-RAW`), `10` (`The_Last_Bell_FreeCanvas`) | HSV Bhattacharyya + luma delta |
| **Local Hindi TTS (`Kokoro-82M` `hm_omega`, `hf_alpha`)** | Not cached | **`20.75s` master, `-14.7 LUFS`, `-2.18 dBTP`** | `1.05 MB` total, Apache-2.0, `0` voice drift |
| **Local non-RS baseline (`ash-and-thunder-001/final.mp4`)** | `-0.7 dBTP` (hot!) | Inspected locally only | `30.97s`, `-14.3 LUFS`, `6` cuts; **0 external Gemini MP4s supplied** |

---

## 3. Bugs Caught & Fixed During Execution

1. **`taskpolicy` absolute path:** `/usr/sbin/taskpolicy` + inheriting `HOME` for offline HF cache in `adapters.py`.
2. **`ebur128` regex:** `inspector.py` initially matched the first momentary `-70.0 LUFS` line; fixed with `re.findall(...)[-1]` (`-14.3 LUFS` verified).
3. **Eager OpenCV import:** Simplified `experiments/continuityforge/__init__.py` so `.venv-core` / `.venv-kokoro` can import `voice_continuity` without `cv2`.
4. **Wide-shot vertical reframe bias:** Full-width horizon lines + dark slate pixels (`24, 28, 42` BGR) matching `YCrCb` without a luminance floor biased `compute_reframe_window` to center (`420 px` error). Fixed using vertical Sobel `|dI/dx|`, median-subtracted chroma salience, and `Y >= 65` skin floor → **`0.0 px` error** (regression test added).

---

## 4. Honest Limitations & Pending Items

- **Global LAB matching ≠ per-character hue recovery:** Visual inspection caught that the "cool indigo moonlight" edit prompt shifted the right fighter's crimson glow to cyan; global LAB restored the dark dusk lighting/exposure (`ΔE 38.62 → 7.17`) but could **not** restore the lost red hue.
- **Character ref auto-crop too broad:** `extract_character_ref` returned `[0, 0, 1080, 1920]` on the dark high-contrast stickman arena due to moon/floor stone edges spanning the frame.
- **Hindi G2P minor artifact:** `espeak-ng inc/hi` transcribed `जोड़` with a slight retroflex artifact (`ɟˈoːr.`); human listening QA is required to compare prosody against `ai4bharat/indic-parler-tts`.
- **Neural video continuation NOT run:** `FastVideo/FastMetal-1.3B-QAD` is **`13.40 GB`** (`fp16` UMT5 = `11.36 GB`) and **T2V-only on MLX** — held pending explicit founder approval.
- **External Gemini footage NOT supplied:** `output/ash-and-thunder-flow/clips/` is empty.
- **Two-Video QA Separation:**
  - Technical QA: **PASS** (`CF-RAW.mp4` `26.5s`, `-15.3 LUFS`, `-5.3 dBTP`; `CF_edu.mp4` `96.6s`, `-14.6 LUFS`, `-2.3 dBTP`; both `11/11` auto checks).
  - Animation QA: Procedural parallax/wipe verified on contact sheets; zero new neural limb articulation.
  - Audio QA: Automated LUFS/dBTP pass; human listening review of Hindi prosody & Kavi narration **PENDING**.
  - Educational QA: All 10 Constitution questions narrated in plain English (`Q1–Q10`) and shown in `CF_edu.mp4`; zero brand leaks.
- **Separate Archive Outputs:** `RS-0097` (`CF-RAW.mp4`, `Non_Publishable/`, `HOLD`) and `RS-0098` (`CF_edu.mp4`, `RS_Main`, `ALLOW_PUBLIC`). Remember: `SYNCED` ≠ `PUBLISHED`.

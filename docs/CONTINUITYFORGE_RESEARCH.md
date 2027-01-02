# Operation ContinuityForge I — Model Compatibility & Research Report (`docs/CONTINUITYFORGE_RESEARCH.md`)

**Date:** `2027-01-02` · **Branch:** `exp/continuityforge` (base: `exp/stickman-fight @ 682ee53`; `main` untouched @ `11226bd`)  
**Hardware:** Apple M4 MacBook Air (`16 GiB` unified RAM, `177 GiB` free SSD, `vm.swapusage`: `1,692 MB / 3,072 MB` used at baseline, `mlx 0.32.5`, `Python 3.11.16`)  
**Budget:** ₹0 · **Zero unauthorized large downloads** · **No 14B install**

---

## 1. Research Priority 1 — Verified Video Model & Runtime Matrix

All sizes below were queried directly from the live Hugging Face REST API (`?blobs=true`) and primary READMEs on `2027-01-02` (**zero weights downloaded**).

| Repo / Checkpoint | License | Output Rights | Exact Repo Size | Native I2V on MLX? | Expected RAM (M4 16 GB) | Verdict |
|---|---|---|---:|---|---|---|
| **`FastVideo/FastMetal-1.3B-QAD`** *(Wan2.1-T2V-1.3B, 3-step DMD2 INT8)* | **`Apache-2.0`** *(TAEHV/RIFE MIT)* | Commercial + non-commercial permitted; no creator claims | **`13.40 GB`** *(DiT `1.509 GB`, fp16 UMT5 `11.362 GB`, VAE `0.508 GB`)* | **NO** (`pipeline_tag: text-to-video`; `mlx_wan_prompt_to_video.py` is T2V-only!) | Heavy peak during UMT5 encoding (~`11.4 GB` fp16 encoder unless streamed/CPU-offloaded; swap risk on 16 GB!) | **HOLD — Awaiting Founder Approval** for `13.40 GB` download + T2V-only caveat |
| **`FastVideo/FastMetal-5B-QAD`** *(Wan2.2-TI2V-5B, 3-step DMD2 INT8)* | **`Apache-2.0`** | Commercial + non-commercial permitted | **`19.52 GB`** *(DiT `5.315 GB`, UMT5 `11.362 GB`, VAE `2.819 GB`)* | **T2V on MLX** (native TI2V/I2V primarily CUDA in FastVideo) | `~9.3 GiB` DiT/decode peak + `4–5 GiB` macOS = **very tight on 16 GB Air** | **GATED** — do NOT download until 1.3B passes memory/thermal/disk checks |
| **`FastVideo/FastMetal-14B-QAD`** | `Apache-2.0` | Commercial + non-commercial | Excluded | T2V | `36 GB+` recommended | **PROHIBITED** (excluded by prompt & RAM) |
| **`Blaizzy/mlx-video`** *(wrapper)* | `MIT` *(code only; check weight license)* | Depends on chosen weights | Wrapper | Only 14B Wan / LTX-2/2.5 (`64–128 GB`) | `Wan2.1 1.3B` T2V `8–12 GB`; I2V models `64–128 GB` | Code patterns reusable; I2V weights exceed 16 GB Air |
| **`ml-explore/mlx-examples/video/wan2.1`** | `MIT` *(code)* / `Apache-2.0` *(Wan weights)* | Wan-AI claims no rights on outputs | `lightx2v/Wan2.1-Distill-Models` single shard: **`17.14–32.79 GB`** (+ encoder/VAE) | YES (`img2video.py`, 14B) | `30–100+ GB` (immediate OOM/swap on 16 GB Air) | **NOT VIABLE locally** on 16 GB Air |
| **`dgrauet/ltx-2-mlx`** (`dgrauet/ltx-2.3-mlx-q4`) | **`other`** (`LTX-2.x Community License`, free `< $10M` ARR, non-MIT/Apache) | Permitted `< $10M` ARR; check attribution | **`59.69 GB` full** (`11.32 GB`/transformer + `6.34 GB` connector + `1.45 GB` VAE + external Gemma 12B!) | YES (I2V w/ `--low-ram`) | Needs `q4` + tiny res (`512×320`) + external Gemma encoder | **NOT VIABLE / LICENSE CAVEAT** on 16 GB Air (`dgrauet/ltx-2-mlx-q4` returns HTTP 401) |
| **Local cached `flux2-klein-4b-mflux-q4`** | **`Apache-2.0`** | Commercial + non-commercial | **`4.3 GB` (ALREADY CACHED)** | Keyframe `edit` continuation (not video) | **`3.18–4.05 GB` MLX peak** | **ACTIVE TODAY** for frame-locked continuation keyframes |

### Critical Technical Discovery
1. **None** of the lightweight `16 GB`-feasible FastMetal-QAD checkpoints (`1.3B`, `5B`) expose **native Image-to-Video (I2V) conditioning** in FastMetal's MLX runtime (`mlx_wan_prompt_to_video.py` is text-to-video only).
2. **`FastMetal-1.3B-QAD` is NOT a "1.5 GB download"**: while `mlx_dit.safetensors` is `1.509 GB`, the standalone repository totals **`13.40 GB`** because of the `fp16` UMT5 text encoder (`11.362 GB`). Per `AGENTS.md` ("no unauthorized large model downloads"), we paused before downloading `13.40 GB` and requested founder go/no-go approval — while still building and benchmarking the entire ContinuityForge pipeline locally using cached Apache-2.0 models!
3. **True local I2V gap:** True image-conditioned neural video generation (`Wan2.1 14B I2V`, `LTX-2.3 22B`) requires `30–128 GB` RAM or heavy swap — therefore a **multi-model hybrid pipeline** (manual import of free-tier external Veo/Gemini/Flow I2V clips + local `FLUX.2 Klein 4B` continuation keyframes + local ContinuityForge color/reframe/audio/assembly + procedural 2-bone IK/parallax) is the **only verified ₹0 path on 16 GB Air right now**.

---

## 2. Supplied Reference Footage Audit

- **External Gemini-generated `.mp4` footage:** **NOT found inside the repository** (`output/ash-and-thunder-flow/clips/` is empty; `GOOGLE_FLOW_PROMPTS.md` and `6` `FLUX.2 Edit` keyframes `k1..k6` exist).
- **Existing local `ASH & THUNDER` baseline:** `output/ash-and-thunder-001/final.mp4` (`30.967s`, `1080×1920`, `30 FPS`, `18.82 MB`, `-14.3 LUFS`, **`-0.7 dBTP`** — slightly above the `-1.0 dBTP` target!). Inspected strictly **outside** Render Sandbox (`RS_Main`).
- **Render Sandbox-safe continuity benchmark sources:** `experiments/freecanvas/videos/The_Last_Bell_FreeCanvas.mp4` (`72.00s`, `RS-0091`), `experiments/stickman_fight/videos/STICKMAN-FIGHT-RAW.mp4` (`15.0s`, `RS-0095`), and `experiments/animeforge_genesis/videos/AF-SCENE-SIGNAL.mp4` (`14.0s`) — kept 100% free of *Ash & Thunder* / *WitLap* IP.

---

## 3. Research Priority 4 — Local Hindi TTS Verification

| Model | License | Hindi Support | Size | M4 16 GB Fit | Status |
|---|---|---|---|---|---|
| **`hexgrad/Kokoro-82M`** *(already cached!)* | **`Apache-2.0`** | **YES — 4 native Hindi voices** (`hf_alpha.pt`, `hf_beta.pt`, `hm_omega.pt`, `hm_psi.pt`, `lang_code='h'`) | **`511 KB`/voice** (`2.0 MB` total) | **Instant (~7× RT MPS)** | **Ready to test with tiny `1.0 MB` voice files!** |
| `ai4bharat/indic-parler-tts` | `Apache-2.0` | Excellent (20+ Indic languages, prompt emotion control) | `~2–4 GB` download | Good (`MPS`) | Requires founder approval (multi-GB) |
| `facebook/mms-tts-hin` | `CC-BY-NC-4.0` | Yes | `~150 MB` | Instant | **Disqualified for commercial** (NC-only) |
| `Qwen3-TTS-0.6B-CustomVoice` | `Apache-2.0` | **NO** (10 languages + 2 dialects, no Hindi) | `2.3 GB` (cached) | Good | Use for English/German/etc. only |

---

## 4. Eight-Item Learning Spec (Constitution §4)

1. **Learning objective:** Build a cross-model video continuity pipeline & verify which local M4 `16 GB` video/Hindi models are genuinely feasible.
2. **Prerequisite knowledge:** Video codecs/FPS, LAB color space, optical flow/SSIM, EBU R128 loudness, I2V vs T2V conditioning.
3. **Core concepts:** Frame-accurate tail extraction, LAB Reinhard color matching, damped character-aware reframing, provider-agnostic I2V adapters, native Hindi G2P.
4. **New terminology:** *T2V* (text-to-video, no start image), *I2V* (image-to-video, continues a start frame), *DMD2/QAD* (distillation + quantization-aware training), *Reinhard LAB matching* (perceptual color/contrast transfer), *dBTP* (true-peak loudness).
5. **Visual demo:** Video A (`CF-RAW.mp4`) showing tail extraction → `FLUX.2 Edit` continuation frame → un-matched vs LAB color-matched stitch → vertical reframing → metrics dashboard (`A–H`)!
6. **Expected outcome:** Viewers know why `FastMetal-1.3B` is T2V-only (`13.40 GB`), how ContinuityForge stitches multi-model clips seamlessly, and how `Kokoro-82M` unlocks native Apache-2.0 Hindi.
7. **Knowledge-check questions:** Why can't a T2V-only model directly guarantee first-frame continuation? Why is LAB better than RGB for matching two AI renderers' lighting?
8. **Further investigation:** Founder decision on approving `FastMetal-1.3B-QAD` (`13.40 GB`) download for real local T2V benchmarking, and supplying Gemini `.mp4` reference clip(s) for *Ash & Thunder* continuation tests.

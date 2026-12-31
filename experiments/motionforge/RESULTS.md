# CreatorOS R&D — Experiment 001: Project MotionForge (`RESULTS.md`)

**Date:** 2026-12-31  
**Git Commit:** `1f00859`  
**Hardware:** Apple MacBook Air M4 (4 P-cores + 6 E-cores, 16 GB unified memory, fanless)  
**Environment:** `.venv-mflux` (local Python; `mlx`, `torch` MPS, `transformers`, `opencv-python`, `numpy`, `Pillow`)  
**Resource Governor:** `eco_4gb` (isolated single-process runs via `taskpolicy -b nice -n 20`)  
**Cost / External Compute:** ₹0 — 100% local, zero paid APIs, zero remote GPUs, zero large new model downloads  
**Isolation:** All experimental code lives exclusively under `experiments/motionforge/` (zero edits to stable production pipelines).

---

## 1. Objective & Scope

Prototype and benchmark a lightweight hybrid 2D/2.5D character animation engine locally on 16 GB Apple Silicon using one original full-body character (**Kavi**, rooftop courier) and one sunset rooftop background, comparing three rendering approaches at `1080×1920`, `30 FPS`, `12.0s`:

- **Approach A (`RS-0014`):** Static illustration (Kavi on rooftop) with smooth cubic zoom/pan camera motion.
- **Approach B (`RS-0015`):** Five `FLUX.2 Edit` full-body poses (`neutral`, `walk`, `run`, `jump`, `land`) chained via ease-in/out cross-dissolve transitions.
- **Approach C (`RS-0016`):** Segmented transparent RGBA sprites with uniform scaling, exact foot-sole pivot grounding, squash/stretch + shear deformation, parabolic gravity jump + ground collision, height-scaled contact shadow, dust particle puffs, multilayer parallax, damped-spring camera tracking, speed lines, 2-frame B&W impact flash, and bidirectional Farnebäck optical-flow morphing.

Roadmap coverage from the research plan: **EXP-01** (multilayer depth), **EXP-02** (lightweight 2D mesh/shear warp + Verlet cloth module), **EXP-03** (`FLUX.2 Edit` transparent RGBA sprites), **EXP-04** (Farnebäck optical flow baseline), **EXP-06** (gravity trajectory + ground collision), and **EXP-13** (collision-aware camera shake).

---

## 2. Asset Generation Benchmark (`eco_4gb`, cached `flux2-klein-4b`)

Model: `mflux-community/flux2-klein-4b-mflux-q4` (**Apache-2.0**, 4-bit quantized, 4 steps, `vae_tile_size=256`, `cooldown_s=16.0`).  
Total wall-clock time across all 6 isolated subprocesses: **`474.2 s` (~7.9 min)**.

| Asset | Mode | Size | Seed | Elapsed | Peak MLX | Peak RSS | Swap Delta | End Swap | Battery |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pose_neutral.png` | `txt2img` | `576×896` | `3101` | `40.77 s` | `2.922 GB` | `1.194 GB` | **`+1978.07 MB`** | `3035.69 MB` | `66%` |
| `pose_walk.png` | `edit` | `576×896` | `3102` | `76.20 s` | **`4.052 GB`** | `1.233 GB` | `-8.00 MB` | `3027.69 MB` | `65%` |
| `pose_run.png` | `edit` | `576×896` | `3103` | `76.19 s` | **`4.052 GB`** | `1.441 GB` | `+328.69 MB` | `3356.38 MB` | `64%` |
| `pose_jump.png` | `edit` | `576×896` | `3104` | `77.05 s` | **`4.052 GB`** | `1.306 GB` | `+615.37 MB` | `3971.75 MB` | `62%` |
| `pose_land.png` | `edit` | `576×896` | `3105` | `79.35 s` | **`4.052 GB`** | `1.203 GB` | `-24.00 MB` | `3907.75 MB` | `61%` |
| `bg_rooftop_wide.png` | `txt2img` | `1024×576` | `3201` | `44.00 s` | `2.958 GB` | `2.025 GB` | `-16.00 MB` | `3891.75 MB` | `61%` |

> **Honest telemetry notes:**
> - `flux2-edit` consistently hits **`4.052 GB` MLX peak** (slightly above the nominal 4.0 GB `eco_4gb` soft budget) and pushed cumulative system swap from **`1057.62 MB` → `3971.75 MB` peak (`+2.91 GB`)** on a 16 GB MacBook Air despite single-process isolation and 16s cooldowns.
> - `thermal_before`/`after` and `mem_pressure_before`/`after` recorded `null` during `generate_assets.py` due to a nested-dict key lookup bug in `metrics.py` (fixed immediately afterward; end-of-generation check reported `thermal_status="cool"`, `memory_pressure_level=1`, `cpu_speed_limit=100`). All `run_experiment.py` telemetry below is complete and live.

---

## 3. Cached-Only Transparent Sprite Extraction (`segment_sprites.py`)

Method: Flat pale studio backdrop (`#F4F6F9`) → border-seeded Lab floodfill + cached **`depth-anything/Depth-Anything-V2-Small-hf`** (Apache-2.0, ~95 MB, MPS) interior-gap refinement + morphological edge decontamination + tight alpha crop.  
Total time for all 5 poses: **`4.31 s`** on MPS (**zero** new downloads, **zero** green-screen spill).

| Sprite | Raw Size | Crop BBox `[x0,y0,x1,y1]` | Sprite Size | FG Coverage | Foot Row in Crop |
|---|---:|---|---:|---:|---:|
| `pose_neutral.png` | `576×896` | `[96, 17, 438, 876]` | `342×859` | `25.94%` | `849` |
| `pose_walk.png` | `576×896` | `[85, 18, 532, 859]` | `447×841` | `27.19%` | `831` |
| `pose_run.png` | `576×896` | `[30, 56, 545, 809]` | `515×753` | `29.55%` | `743` |
| `pose_jump.png` | `576×896` | `[11, 27, 560, 690]` | `549×663` | `23.27%` | `653` |
| `pose_land.png` | `576×896` | `[49, 105, 489, 753]` | `440×648` | `27.16%` | `638` |

Visual inspection (`results/sprites_qa_sheet.jpg`): Crisp ink edges, zero white studio halo, clean interior cutouts between arms/legs/scarf, strong identity preservation across jacket, trim, coral scarf, satchel, joggers, and sneakers. Raw PNGs preserve `17–105 px` top headroom.

---

## 4. Three-Approach Rendering Benchmark (`1080×1920`, `30 FPS`, `12.0s`, `eco_4gb`)

| Metric | Approach A (`a_static`) | Approach B (`b_ai_poses`) | Approach C (`c_motionforge`) |
|---|---:|---:|---:|
| **Render Sandbox ID** | `RS-0014` (`Comparison`) | `RS-0015` (`Comparison`) | `RS-0016` (`Prototype`) |
| **Render Time** | `17.87 s` | `19.26 s` | `58.48 s` |
| **Peak Process RSS** (`/usr/bin/time -l`) | `0.460 GB` | `0.475 GB` | `0.893 GB` |
| **Swap Before → After (Delta)** | `3843.75 → 3843.75 MB` (`0.0 MB`) | `3843.75 → 3843.75 MB` (`0.0 MB`) | `3843.75 → 3819.75 MB` (`-24.0 MB`) |
| **Thermal Status (Before → After)** | `cool → cool` | `cool → cool` | `cool → cool` |
| **Memory Pressure Level** | `1 → 1` | `1 → 1` | `1 → 1` |
| **Battery After** | `60%` | `60%` | `60%` |
| **File Size** | `1.51 MB` | `2.58 MB` | `3.08 MB` |
| **Mean Frame L1 Diff (Motion Energy)** | `0.551` | `1.816` | **`3.760`** (`6.8×` A) |
| **Max Frame L1 Diff** | `1.842` | `20.278` | `196.358` *(2-frame flash)* |
| **Zero-Motion Frames (`diff < 0.05`)** | `127 / 359` | `35 / 359` | **`0 / 359`** |
| **Mean HSV Color Consistency** | `0.9860` | `0.9223` | `0.8879` |
| **Automated Video QA Checks** | **`7 / 7` PASS** | **`7 / 7` PASS** | **`7 / 7` PASS** |
| **Automated Audio QA Checks** | `0 / 4` *(silent by design)* | `0 / 4` *(silent by design)* | `0 / 4` *(silent by design)* |

> **Why `qa.passed` is `false`:** CreatorOS's production `run_qa()` requires an AAC audio stream (`has_audio_stream`, `audio_codec_aac`, `av_sync_ok`, `no_audio_clipping`). All three MotionForge renders are intentionally silent visual/motion benchmarks. Every video check (`h264`, `yuv420p`, `1080×1920`, `30.0 FPS`, `12.0s`, no extended black frames) passed 7/7.

---

## 5. Bugs Found & Fixed During Iteration 1

1. **Floating character in Approach C (~225 px above ground shadow) & Approach A (~39 px):** `apply_skeletal_warp()` added `pad_y = 20%` (`172 px`) below `_load_pose_canvas()`'s `36 px` bottom margin, while `composite_rgba()` placed the padded bottom edge onto `ground_y`. Fixed by measuring the exact lowest opaque alpha pixel (`foot_row_in_src`) inside `apply_skeletal_warp()`, returning `foot_bottom_offset_px`, and placing `foot_y = ky + bob_y + foot_bottom_offset_px * scale` (verified by unit assertion `unit_checks_ok 50.0` and full-res inspection of `frame_c_idle.jpg` & `frame_c_land.jpg`).
2. **Tail-like synthetic orange `VerletRibbon` behind Kavi's thighs:** Because Kavi's `FLUX.2 Edit` sprites already include a crisp drawn coral-orange scarf, drawing a second tube ribbon using an unadjusted `collar_dy` looked like a floating tail. Kept `VerletRibbon` reusable & unit-tested in `animator.py`, and disabled the duplicate overlay via `enable_extra_verlet_scarf: false` in `config.json`.
3. **Approach B `trans_from` overwrite & uniform-scale mismatch:** Fixed `trans_from` being overwritten after frame 1 and normalized all 5 sprites using `pose_neutral`'s height (`859 px`) so crouched `pose_land` is not blown up to standing height.
4. **Contact sheet blind spot:** Uniform 8-frame sampling skipped the `0.86s` jump arc; switched Approach C's sheet to explicit keyframe timestamps `[0.80, 3.00, 4.10, 5.60, 7.42, 7.90, 8.20, 11.00]`s plus full-res spot checks (`frame_c_idle.jpg`, `frame_c_jump.jpg`, `frame_c_land.jpg`).

---

## 6. Visual Inspection Findings (Honest Assessment)

- **Approach A (`results/sheet_a.jpg`):** Crisp, consistent rooftop composite with Kavi firmly grounded on the concrete ledge after the foot-offset fix. Smooth camera push-in, but completely static character with `127` near-zero-motion sub-pixel frames.
- **Approach B (`results/sheet_b.jpg`):** Strong outfit/face/scarf consistency across all 5 poses on a flat white studio backdrop. Visible weaknesses: (a) raw white studio background lacks environment grounding, (b) Ken Burns zoom-in (`1.03–1.11×`) slightly clips the very top pixels of Kavi's hair on `pose_neutral`/`pose_walk` frames, and (c) `0.35s` cross-dissolves show double-exposure ghosting during pose swaps.
- **Approach C (`results/sheet_c.jpg`, `frame_c_idle.jpg`, `frame_c_jump.jpg`, `frame_c_land.jpg`):**
  - **What clearly works:** Pixel-locked grounding (`frame_c_idle.jpg`), clean parabolic jump apex with shrunken ground contact shadow (`frame_c_jump.jpg`), low landing squash with dust puffs erupting directly around the sneakers (`frame_c_land.jpg`), sharp 2-frame B&W anime impact flash (`t=7.90s`), parallax foreground rail + drifting concrete seams + sunset embers + horizontal sprint speed lines — all at **`< 0.9 GB` RSS, `0 MB` swap growth, `thermal=cool`**.
  - **Real defects discovered by inspecting mid-transition frames (`frame_c_morph_walk_run.jpg`, `frame_c_morph_idle_walk.jpg`):**
    1. **Dense Farnebäck optical flow fails on large discrete anime pose jumps:** Both `walk → run` and `idle → walk` show unmistakable **double-exposure ghosting** (faded standing head/torso floating over crouched runner, faint pixel shards above shoulder) rather than true in-between motion — and computing bidirectional Farnebäck on `620×860` drives most of Approach C's extra render time (`58.48s` vs `18–19s`) and RSS (`0.893 GB` vs `0.475 GB`).
    2. **UI banner overflow:** In Approach C, the final letters `"ax"` of `"parallax"` overflow the right border of the dark rounded banner rectangle (`x=720`) by ~25 px.
    3. **3/4 perspective foot height in `pose_land`:** The lowest sneaker pixel (rear foot) sits squarely on `ground_y`, making the nearer foreground foot appear slightly above the ledge line — a geometric artifact of placing a 3/4-view sprite on a flat 2D side-scrolling line.
    4. **Single-frame cycle limitation:** Holding one `walk` pose and one `run` pose across 2.4–2.6s produces sliding/hopping rather than genuine cyclic stride articulation.

---

## 7. Recommendations for Next Iteration

1. **Replace Farnebäck on large pose deltas (EXP-04):** Use a crisp **1–2 frame anime smear / snap-cut** between distant poses (`idle→walk`, `walk→run`, `run→jump`), which eliminates ghosting and should cut Approach C render time from `58.5s` toward ~`20s`. Reserve optical flow or lightweight RIFE exclusively for small-delta adjacent cycle frames.
2. **Generate 4-frame cyclic pose sheets (`EXP-03`):** Generate 4 key stride frames for `walk` and 4 for `run` via `flux2-edit` (same 4 GB cap, ~5 min one-time batch) to eliminate pose sliding completely.
3. **True multi-part limb rig + 2-bone IK (`EXP-02` & `EXP-05`):** Split torso/head/arms/legs at joints for continuous procedural swinging and ground-locked foot stepping.
4. **Scarf-less base + Verlet cloth layer (`EXP-07`):** Generate Kavi without a baked scarf so `VerletRibbon` drives wind-reactive secondary cloth motion cleanly behind the shoulder without double-scarfing.
5. **Memory/speed sweep on `flux2-edit` (`EXP-16`–`EXP-19` & `EXP-24`):** Benchmark `vae_tile_size` (`128` vs `256`), resolution (`512×768` vs `576×896`), and `h264_videotoolbox` encoding to reduce the `+2.91 GB` swap spike observed during `flux2-edit`.
6. **Optional audio track & UI polish:** Fix banner box width (`720 → 790`) and add a lightweight procedural wind/footstep/landing-thud test track in future R&D runs if full `11/11` `run_qa()` compliance is desired.

---

## 8. Key Deliverables & Reproducible Files

- **Config:** [config.json](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/config.json)
- **Source:** [generate_assets.py](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/generate_assets.py) · [segment_sprites.py](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/segment_sprites.py) · [animator.py](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/animator.py) · [run_experiment.py](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/run_experiment.py) · [metrics.py](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/metrics.py)
- **Data:** [benchmarks.json](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/benchmarks.json) · [gen_metrics.json](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/gen_metrics.json) · [sprites_meta.json](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/sprites/sprites_meta.json)
- **Videos:** [approach_a_static.mp4](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/videos/approach_a_static.mp4) · [approach_b_ai_poses.mp4](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/videos/approach_b_ai_poses.mp4) · [approach_c_motionforge.mp4](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/videos/approach_c_motionforge.mp4)
- **Visual QA Sheets:** [poses_sheet.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/poses_sheet.jpg) · [sprites_qa_sheet.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/sprites_qa_sheet.jpg) · [sheet_a.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/sheet_a.jpg) · [sheet_b.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/sheet_b.jpg) · [sheet_c.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/sheet_c.jpg)
- **Spot-Check Frames:** [frame_c_idle.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/frame_c_idle.jpg) · [frame_c_jump.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/frame_c_jump.jpg) · [frame_c_land.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/frame_c_land.jpg) · [frame_c_morph_walk_run.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/frame_c_morph_walk_run.jpg) · [frame_c_morph_idle_walk.jpg](file:///Users/pushp/Desktop/CreatorOS/experiments/motionforge/results/frame_c_morph_idle_walk.jpg)
- **Render Sandbox Archive (HOLD):** `RS-0014` · `RS-0015` · `RS-0016`

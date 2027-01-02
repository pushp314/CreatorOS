# FLUX.2 Klein 4B + 2-Bone IK Stickman Fight — Results (`RESULTS.md`)

**Branch:** `exp/stickman-fight` (branched from `exp/animeforge-genesis @ e5a6fec`; `main` untouched @ `11226bd`)  
**Hardware:** Apple M4 MacBook Air (`16 GiB`, `eco_4gb`, `HF_HUB_OFFLINE=1`, ₹0 spend, zero downloads)

> **Honesty notice:** No local video diffusion model weights are cached on this Mac (`MuseTalk-1.5-q4` is an empty `4 KB` stub; prior `LTX-Video-0.9.5` tests `RS-0008..0010` ran on Kaggle and scored Failed/Failed/Partial on combat). Per founder choice, this experiment pairs **real local `FLUX.2 Klein 4B` image generation (`Apache-2.0`)** with **procedural 2-bone IK stickman fight choreography**.

---

## 1. Local Image Generation Assets (`mflux-community/flux2-klein-4b-mflux-q4`)

| Asset | Resolution / Seed | Peak MLX Mem | Wall Time | Usage |
|---|---|---:|---:|---|
| `assets/arena_bg.png` | `576×1024`, 4 steps, seed `701` | `3.18 GB` | `~42s` | Crimson-dusk moonlit torii dojo arena background |
| `assets/keyframe_clash.png` | `576×1024`, 4 steps, seed `702` | `3.18 GB` | `~40s` | Ultimate clash energy burst (`9.28–10.03s`) & poster thumbnail |

---

## 2. Rendered Video Deliverables & QA

| Deliverable | Path | Duration | Size | Loudness / Peak | Render Time | SHA-256 (short) | Auto QA |
|---|---|---:|---:|---:|---:|---|---|
| **Video A (Fight)** | `videos/STICKMAN-FIGHT-RAW.mp4` (`RS-0095`, `NP`/`HOLD`) | `15.0s` | `11.85 MiB` | `-15.6 LUFS` / `-1.4 dBTP` | `17.82s` | `a5ef3233…82bff1` | **11/11 PASS** |
| **Video B (10-Q EDU)** | `videos/STICKMAN-FIGHT_edu.mp4` (`RS-0096`, `RS_Main`/`ALLOW_PUBLIC`) | `92.233s` | `47.38 MiB` | `-14.6 LUFS` / `-2.2 dBTP` | `203.88s` | `91c419a3…755632` | **11/11 PASS** |

**Visual inspection:** Both [sheet_fight.jpg](results/sheet_fight.jpg) (12 tiles: standoff, dash, B&W manga impact #1, backflip/smear, flurry, clash ring, uppercut launch, ground slam, FLUX.2 clash burst, B&W ultimate hit-stop, dual dust skid, `KAZE VS KIRA` title sting), [thumbnail.jpg](results/thumbnail.jpg), and [sheet_edu.jpg](results/sheet_edu.jpg) (8 tiles) inspected cleanly.

**Known limitations:** Hybrid image-gen + procedural IK (not AI video diffusion); glowing minimalist silhouettes rather than hand-drawn anime anatomy; subjective human full-motion playback and listening QA remain **PENDING**.

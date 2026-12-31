# MotionForge II Corrective — True Procedural Character Animation (`RESULTS.md`)

**Branch:** `exp/motionforge-ii` (isolated from `main`; baseline `11226bd`, rig v1 `93c7da3`)  
**Hardware:** Apple M4 MacBook Air (16 GB unified memory), `eco_4gb`, ₹0 cost, zero new model downloads.  
**Reference studied:** `trainingdata/MotionForge · Skeletal preview/MotionForge.html`, `export.cjs`, and `trainingdata/Video/video.mp4` (`640×310`, `30 FPS`, `12.0s`, 360 frames).

---

## 1. Suite Results (`15.0s`, `1080×1920`, `30 FPS`, `h264_videotoolbox`, `eco_4gb`)

| Exp | Sandbox ID | Policy | Total (s) | RSS (GB) | Rel Joint Disp (`px/f`) | Bone Err (`px`) | Ground Pen (`px`) | L/R Thigh Corr | Stance Slide IK (`px/f`) | QA (`LUFS / dBTP`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MF2-A** *(Ref FK Port)* | `RS-0024` | `ALLOW_PUBLIC` | `29.55` | `0.234` | `16.659` | **`0.0`** | **`0.0`** | **`-1.000`** | `null` *(ref)* | `11/11` (`-15.3 / -0.9`) |
| **MF2-B** *(Dark-Grid Gait)* | `RS-0025` | `ALLOW_PUBLIC` | `33.82` | `0.250` | **`22.283`** | **`0.0`** | **`0.0`** | `-0.359` | `22.657`* | `11/11` (`-16.2 / -1.0`) |
| **MF2-C** *(IK vs FK Split)* | `RS-0026` | `ALLOW_PUBLIC` | `39.63` | `0.237` | `17.386` | **`0.0`** | **`0.0`** | `-0.375` | **`6.078`** *(vs `14.911` FK)* | `11/11` (`-16.2 / -1.0`) |
| **MF2-D** *(Jump/Gravity)* | `RS-0027` | `ALLOW_PUBLIC` | `42.79` | `0.249` | `11.467` | **`0.0`** | **`0.0`** | `-0.360` | `7.669` | `11/11` (`-16.4 / -1.1`) |
| **MF2-E** *(Kavi on Grid)* | `RS-0028` | `ALLOW_PUBLIC` | `45.45` | `0.251` | `15.605` | **`0.0`** | **`0.0`** | `-0.373` | `21.547`* | `11/11` (`-16.5 / -1.0`) |
| **MF2-F** *(1:1 Side-by-Side)* | `RS-0029` | `ALLOW_PUBLIC` | `56.66` | `0.251` | `15.605` | **`0.0`** | **`0.0`** | `-0.373` | `21.547`* | `11/11` (`-16.5 / -1.0`) |
| **MF2-G** *(Cinematic Rooftop)* | `RS-0030` | `ALLOW_PUBLIC` | `37.57` | `0.252` | `14.854` | **`0.0`** | **`0.0`** | `-0.356` | `8.893` | `11/11` (`-16.5 / -1.3`) |

*\*Stationary-root treadmill modes (`MF2-B`, `MF2-E`, `MF2-F`) hold the character centered (`vx=0`) so raw world-space foot-plant velocity appears as `~21–23 px/frame`.*

---

## 2. Visual Verification (Including 8-Frame 1.0s Stride Strip)

- **`run_stride_8f_MF2-F.jpg` (`6.00s → 6.87s`, 8 consecutive samples inside 1.0s of RUN):** Confirms unmistakable frame-by-frame alternating legs, opposing bent-arm swings, knee bends, heel lift, and **1:1 joint transfer** from the dark-grid math skeleton (`LEFT`) to illustrated Kavi (`RIGHT`).
- **All 7 videos (`RS-0024`–`RS-0030`)** are `SYNCED` to Google Drive (`Metadata/` first, `Videos/` second, exact byte sizes verified) with `upload_policy: "ALLOW_PUBLIC"` (`codev2.gs` exact match).

## 3. Known Limitations

- Single-view `3/4` torso/head artwork stays 3/4 during side-profile runs.
- On `MF2-F` `t=10.90s` deep landing crouch, the coral Verlet scarf spiked briefly above Kavi's head because `collar_xy` estimated height from `stand_hip_h` instead of actual crouched `wb["torso"].end`.
- Raw `L/R` thigh correlation (`-0.36` vs `-1.00` in ref) reflects asymmetric knee bending + blended state transitions across idle/walk/run/sprint.
- `MF2-A` `true_peak_dbfs` is `-0.9 dBFS` (passes `run_qa() < 0.0`, 0.1 dB above strict `-1.0` preference).

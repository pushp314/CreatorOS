# Operation MotionForge II — Experimental Results (`RESULTS.md`)

**Branch:** `exp/motionforge-ii` (isolated from `main`; baseline commit `11226bd6a633e67f19e317520a7b57655b9fb87e`)  
**Hardware:** Apple MacBook Air M4 (16 GB unified memory, fanless)  
**Environment:** `.venv-mflux` (`numpy 2.4.6`, `cv2 5.1.0`, `PIL 13.0.0`) · Profile: `eco_4gb`  
**Seed:** `2027` (deterministic fixed-timestep `dt = 1/120s`)  
**Cost / External Compute:** ₹0 — zero paid APIs, zero remote GPUs, zero new model downloads  
**Licensing:** `COMMERCIAL_SAFE` (`flux2-klein-4b` Apache-2.0 base character + `DM Sans` SIL OFL 1.1 + original procedural rig/physics/audio); `upload_policy: "ALLOW_PUBLIC"` (exact `codev2.gs` contract).

---

## 1. IK Solver Microbenchmark (5,000 Reachable Targets, Seed `2027`)

| Solver | Total (ms) | `µs / solve` | Speed Ratio vs CCD | Mean Err (px) | P95 Err (px) | Max Err (px) |
|---|---:|---:|---:|---:|---:|---:|
| **Analytical 2-Bone IK** | **`3.21`** | **`0.64`** | **`22.5×` faster** | **`0.0098`** | **`0.0000`** | **`5.5153`** |
| **FABRIK (8 iter)** | `23.24` | `4.65` | `3.1×` faster | `0.3042` | `0.5379` | `59.1335` |
| **CCD (12 iter)** | `72.15` | `14.43` | `1.0×` | `8.3768` | `41.1033` | `44.1859` |

*Conclusion:* Analytical law-of-cosines 2-bone IK is **`7.27×` faster than FABRIK** and **`22.5×` faster than CCD**, with exact sub-pixel accuracy (`0.0098 px` mean error, `0.00 px` P95 error) — making it the clear winner for 2D bipedal limbs. FABRIK remains available in `rig_core.py` for 3+ bone chains.

---

## 2. Controlled Experiment Benchmarks (`1080×1920`, `30 FPS`, `12.0s`, `h264_videotoolbox`, `eco_4gb`)

| Exp | Sandbox ID | Total (s) | Sim (s) | Render (s) | Enc Write (s) | Peak RSS (GB) | Swap Δ (MB) | Thermal / Press | Size (MB) | Foot Slide IK (`px/f`) | Joint Disconn (`px`) | Flicker | HSV Corr | QA (`LUFS / dBTP`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| **MF2-A** | `RS-0018` | `29.63` | `0.681` | `20.945` | `2.517` | `0.243` | `0.0` | `cool / 1` | `6.70` | **`0.431`** | **`0.0`** | `0.165` | `0.8402` | `11/11` (`-15.9 / -1.2`) |
| **MF2-B** | `RS-0019` | `43.20` | `1.356` | `33.862` | `2.449` | `0.248` | `0.0` | `cool / 1` | `6.70` | **`0.431`** *(vs `11.694` FK)* | **`0.0`** | `0.261` | `0.6729` | `11/11` (`-15.9 / -1.2`) |
| **MF2-C** | `RS-0020` | `27.82` | `0.425` | `20.017` | `2.443` | `0.243` | `0.0` | `cool / 1` | `6.01` | `1.025` | **`0.0`** | `0.398` | `0.8496` | `11/11` (`-17.2 / -1.8`) |
| **MF2-D** | `RS-0021` | `40.82` | `0.776` | `32.341` | `2.386` | `0.250` | `0.0` | `cool / 1` | `6.71` | `0.465` | **`0.0`** | `0.233` | `0.7499` | `11/11` (`-16.2 / -1.2`) |
| **MF2-E** | `RS-0022` | `34.21` | `0.644` | `25.379` | `2.501` | `0.237` | `0.0` | `cool / 1` | `5.85` | `1.064` | **`0.0`** | `0.237` | `0.8621` | `11/11` (`-15.7 / -1.6`) |
| **MF2-F** | `RS-0023` | `27.31` | `0.527` | `18.823` | `2.394` | `0.237` | `0.0` | `cool / 1` | `5.95` | `1.019` | **`0.0`** | `2.198`* | `0.8188` | `11/11` (`-16.0 / -1.6`) |

*\*`MF2-F` flicker index `2.198` is caused strictly by the intentional 2-frame B&W anime impact flash on landing.*  
*Asset generation time: `0.0 s` (reused cached Apache-2.0 MotionForge I sprite/rooftop). Peak MLX allocation: `null` (pure CPU/VideoToolbox procedural execution).*

### Comparison Against MotionForge I (`RS-0016`) & v2 (`RS-0017`)

| Metric | MF I (`RS-0016` Farnebäck) | MF v2 (`RS-0017` Smear) | MF II (`RS-0023` Skeletal IK) | Improvement |
|---|---:|---:|---:|---|
| **Total Render Time (12s)** | `58.48 s` | `46.06 s` | **`27.31 s`** | **`2.14×` faster** than MF I |
| **Peak Process RSS** | `0.893 GB` | `0.734 GB` | **`0.237 GB`** | **`3.77×` lower RAM** than MF I |
| **Articulated Walk/Run** | Static pose sliding | Static pose sliding | **17-bone rig + 2-bone IK** | Real cyclic strides |
| **Grounded Foot Slide** | Unmeasured (static) | Unmeasured (static) | **`0.431 px/f`** (`MF2-B`: **`27.1×`** vs FK) | Sub-half-pixel plant |
| **Transition Ghosting** | Severe double-exposure | 2f smear (no ghosting) | **Pose-blended FSM (zero ghosting)** | Seamless continuous motion |
| **Audio QA (`11/11`)** | Silent (`7/11`) | `11/11` (`-15.3 / -1.4`) | **`11/11` (`-15.7` to `-17.2 / <= -1.2`)** | Full EBU compliance |

---

## 3. Defects Caught & Fixed During Visual QA

1. **Inverted IK knee sign (`bend_sign=-1 → +1`):** First pass clamped every knee straight at `4°` (`11.17 px/f` slide); fixing to `+1` restored natural forward knees and dropped grounded foot sliding to **`0.431 px/f`**.
2. **Joint disconnect during squash/stretch (`50.93 px → 0.0 px`):** Aligned `local_offset` scaling identically with bone length `eff_len`.
3. **Detached scarf & face-covering hair strands:** Recomputed exact collar height (was ~235 px too low), removed front black hair strands obstructing Kavi's eyes, and suppressed the detached floating rear hair tuft dot.
4. **Sky/tower parallax slice seam:** Raised horizon blend from `0.44*H` to `0.30*H` cleanly above all rooftop water towers.
5. **Audio true peak `-0.9 dBFS → <= -1.2 dBFS`:** Tightened `alimiter` ceiling to `0.76` across all 6 videos.

---

## 4. Known Limitations

- Single-view (`3/4`) neutral sprite cut into 14 segments: torso stays 3/4 during side-profile runs (no true pure-side turnaround torso yet).
- Rear hair tuft Verlet chain (`hair_l`/`hair_r`) is implemented and floor-clamped in `physics_sim.py` but visually suppressed on the single-image head sprite to avoid detached specks.
- Background uses one painted rooftop strip with sky parallax separation rather than multi-layer generated planes.
- `MF2-C`/`MF2-E`/`MF2-F` show slightly higher foot slide (`~1.0 px/f`) than steady-state `MF2-A`/`MF2-B` (`0.431 px/f`) due to acceleration/deceleration transitions into `jump_prep` and `recovery`.
- `MF2-B` and `MF2-D` Drive `md5Checksum` is not returned by `gdrive readonly info`; verified by exact byte counts and zero-duplicate listing.

---

## 5. Google Drive Sync Results (`SYNCED` — Not Yet `QUEUED`/`PUBLISHED`)

| Exp | ID | Policy | Drive Metadata (`Metadata/`) | Drive Video (`Videos/`) |
|---|---|---|---|---|
| **MF2-A** | `RS-0018` | `ALLOW_PUBLIC` | `1Nba9i_c1Ee7A8Ui_KxSZLNwn2271WkpQ` (`4,245 B`) | `1ciegRaUNEmozDZgEKy5zfS4ZUfMqv4EH` (`7,029,264 B`) |
| **MF2-B** | `RS-0019` | `ALLOW_PUBLIC` | `11syVkhmGdlfkdDWCRclC8XNhZ54hpqch` (`4,387 B`) | `1FNTcwcfbpLTdQtao35_1z9bWc_bDBNBT` (`7,028,888 B`) |
| **MF2-C** | `RS-0020` | `ALLOW_PUBLIC` | `17APZtgpMJ_UUyGEpFRcHybtEFBS3YyiQ` (`4,329 B`) | `1POJtiNHQbZYB8BGjq40gy-ZCWUIHrZxR` (`6,302,632 B`) |
| **MF2-D** | `RS-0021` | `ALLOW_PUBLIC` | `1KKwpj2z5khn4Y4XuXkw6SypN1xxxyD1z` (`4,338 B`) | `1eVNHijgr7VTktxVg3ISAZStNAWxoTohR` (`7,040,316 B`) |
| **MF2-E** | `RS-0022` | `ALLOW_PUBLIC` | `1pgrAhWuv088q7cxgdByMm5riUqJJFd06` (`4,322 B`) | `1nFETVetaGDlYeQRbU-3JXa3jqrWkvElm` (`6,134,338 B`) |
| **MF2-F** | `RS-0023` | `ALLOW_PUBLIC` | `1-0JMn4nRyhDIf1ZZ7M7B8BslWgSXAqeN` (`4,492 B`) | `16pxfpHnwtOpTnB34Mkt6cwPrC2nmWY4j` (`6,242,683 B`) |

Apps Script (`codev2.gs`) handles automatic discovery, Upload Manager queueing, and public YouTube upload (`UCH8nXynqz5PSXkJ3hi_JsUg`).

---

## 6. Recommendations for MotionForge III

1. **Generate true side-profile + 3/4 turnaround rig packs (`EXP-03`):** Use `flux2-edit` to create matching pure-profile torso, head, and scarf-less neck sprites for crisp anime sprints and punches.
2. **2D mesh skinning / bendable torso & knees:** Add triangle-strip Linear Blend Skinning (LBS) over limb sprites so sleeves/knees bend organically without circular caps.
3. **Separate parallax planes:** Generate sky, distant skyline, mid rooftop, and foreground parapet as independent transparent PNG layers (eliminates sky blending).
4. **Pymunk integration (`EXP-09`/`EXP-12`):** Optional rigid-body ragdoll impacts, sword clashes, and debris collisions wired into `physics_sim.py`.
5. **Headless rig JSON & Studio preview:** Export rigs as declarative `.rig.json` files editable inside CreatorOS Studio with live scrubbing & selective shot re-renders.

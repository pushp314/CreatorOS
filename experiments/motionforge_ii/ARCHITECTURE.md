# Operation MotionForge II — Architecture & Library Research (`ARCHITECTURE.md`)

**Branch:** `exp/motionforge-ii` (isolated from `main`; baseline commit `11226bd`)  
**Hardware:** Apple M4 MacBook Air, 16 GB unified memory, zero paid APIs, zero remote GPUs, zero new large downloads.

---

## 1. Open-Source 2D Animation & Physics Evaluation (Section 3)

| Option | License | Dependencies / Compatibility | Decision |
|---|---|---|---|
| **Pymunk** (Chipmunk2D binding) | MIT | Needs `pip install pymunk` + C wheel; great for rigid-body ragdolls, overkill for kinematic character walk/run/IK | Defer to MotionForge III (ragdoll / sword collision `EXP-09`/`EXP-12`) |
| **tinyik** | MIT | Pure Python generic N-joint IK; slower numerical solver, lacks planar anime knee-hinge clamping & shortest-angle pose blending | Implemented faster analytical 2-bone + FABRIK + CCD directly in pure Python/NumPy (`0.64 µs/solve`) |
| **DragonBones Runtime** | MIT (discontinued upstream) | C++/JS/ActionScript runtimes; no maintained native Python/OpenCV pipeline | Not reused; conceptual hierarchy/bone-offset model adapted |
| **Spine Runtimes** | Custom commercial license | Requires paid Spine Editor license for commercial distribution | **Rejected** (licensing cost & restrictions) |
| **Custom Pure Python / NumPy / OpenCV** | CreatorOS repo (MIT-clean) | Zero new installs; works identically across `.venv-mflux` & `.venv-core`; deterministic fixed-dt & Apple Silicon friendly | **Selected** for MotionForge II |

---

## 2. Modular Architecture (`experiments/motionforge_ii/`)

```mermaid
flowchart LR
    A["cut_parts.py<br/>14 RGBA Sprites + Joint Caps"] --> D["compositor.py<br/>Z-Ordered Affine Warp + Parallax"]
    B["rig_core.py<br/>17-Bone FK + 2-Bone IK / FABRIK / CCD"] --> C["state_machine.py<br/>8-State FSM + Pose Blending"]
    P["physics_sim.py<br/>Fixed-dt 1/120s + Gravity + Verlet + Springs"] --> C
    C --> D
    P --> D
    D --> E["FFmpeg h264_videotoolbox<br/>+ Two-Pass loudnorm AAC"]
```

- **`rig_core.py`:** 17-bone anatomical hierarchy (`root`, `pelvis`, `torso`, `neck`, `head`, L/R `upper_arm`, `lower_arm`, `hand`, `upper_leg`, `lower_leg`, `foot`). Strict local rotation limits, uniform segment welding (`0.0 px` disconnect), shortest-angle `blend_poses()`, plus three benchmarked solvers (`solve_two_bone_ik`, `solve_fabrik`, `solve_ccd`).
- **`state_machine.py`:** Validated 8-state transition graph (`idle`, `walk`, `run`, `jump_prep`, `takeoff`, `airborne`, `landing`, `recovery`). Distance-coupled stride phase (`d_phase = |dx| / (2 * stride)`) drives grounded foot-lock IK targets, cutting grounded foot sliding **`27.1×`** vs open-loop FK (`11.694 → 0.431 px/frame`).
- **`physics_sim.py`:** Strictly decoupled from rendering. Fixed `1/120s` accumulator, seeded `np.random.Generator`, projectile gravity + ground collision impact detection, `SpringDamper1D/2D` (squash/stretch, satchel, camera shake), `VerletChain` with gusty wind + floor clamping (scarf with fringe + rear hair chains), and `ParticleSystem` (footstep dust & landing bursts).
- **`cut_parts.py`:** Extracts 14 masked RGBA parts from MotionForge I's Apache-2.0 `pose_neutral.png` (`342×859`), strips the baked scarf tail so live Verlet cloth replaces it without double-scarfing, flips `foot_l` forward with 9% depth darkening, and blends color-matched rounded joint end-caps behind cut seams.
- **`compositor.py`:** Multilayer parallax (`0.42×` sky above `0.30*H`, `0.72×` water towers/city, `1.0×` concrete deck seams, `1.32×` embers, `1.45×` foreground rail), contact shadows, z-ordered affine part compositing, tapered cel-shaded Verlet scarf with ink outline & fringe, sparse speed lines, 2-frame impact flash, clean telemetry HUD, and original procedural stereo audio synced to physics events (`-15.7` to `-17.2 LUFS`, `-1.2` to `-1.8 dBTP`).
- **`run_experiments.py`:** Runs `MF2-A`–`MF2-F` in isolated `eco_4gb` subprocesses with `/usr/bin/time -l` kernel peak RSS, swap, thermal, memory pressure, foot-slide, joint-disconnect, flicker, HSV consistency, and `11/11` automated QA.

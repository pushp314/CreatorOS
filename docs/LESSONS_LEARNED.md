# CreatorOS — Lessons Learned (`docs/LESSONS_LEARNED.md`)

Verified engineering failures, root causes, and permanent takeaways so future agents never repeat them.

---

## Animation, Kinematics & Physics

1. **Static pose sliding ≠ walking (`RS-0014`–`RS-0017`):** Translating a frozen AI illustration across scrolling scenery fails viewer expectations instantly. True locomotion requires recalculating joint transforms every frame (`DEC-006`).
2. **Farnebäck optical flow causes severe ghosting (`RS-0016`):** Dense optical-flow blending between distinct pose silhouettes generates double-exposure artifacts and uses `0.893 GB` RSS (`58.48s`). Replaced by 2-frame smears (`RS-0017`) and then true skeletal kinematics (`RS-0018+`).
3. **Inverted 2-bone IK knee sign (`exp/motionforge-ii`):** Using `bend_sign=-1` bent knees backward, tripping the `4°` angle clamp and causing ramrod-straight `11.17 px/f` slide. Switching to `bend_sign=+1` restored forward knees and dropped grounded foot sliding to `0.431 px/f`.
4. **Uniform `local_offset` + `eff_len` scaling (`rig_core.py`):** Scaling bone lengths for squash/stretch without scaling child `local_offset` created a `50.93 px` disconnect; scaling both identically yields `0.0 px` disconnect.
5. **Never approximate secondary-physics anchors (`MF2-F` `t=10.90s`):** Estimating scarf `collar_xy` from `stand_hip_h` instead of the evaluated crouched `wb["torso"].end` caused the Verlet scarf to shoot above Kavi's head during landing crouch. **Always bind cloth/hair anchors directly to evaluated world-bone endpoints.**
6. **Separate treadmill vs world-space foot sliding:** Measuring raw `|foot_x(t) - foot_x(t-1)|` on a stationary-root treadmill (`vx=0`) reports `~22 px/f` (conflating belt speed with foot slip). Report world-space foot lock on translating scenes separately from relative belt-tracking error on treadmills.
7. **State-machine tuple unpacking (`state_machine.py`):** Unpacking a 5-tuple without `[0]` raised `AttributeError: 'tuple' object has no attribute 'angles_deg'` — always cover every state transition in unit tests.
8. **Single-image part cutting pitfalls (`cut_parts.py`):** Hand/foot polygons leak background slivers; `foot_l` must face forward and carry slight depth darkening (`~9%`); foot `src_rot_offset = 0.0` keeps soles flat; face-covering hair Verlet ribbons and detached specks ruin readability.

## Rendering, Fonts & Audio

9. **`DM Sans` lacks `Δ` (U+0394):** Renders blank on slate cards (`RS-0017`). Always use ASCII `Delta`, `%`, or `->` in `DM Sans` overlays.
10. **Strict `-1.0 dBTP` requires headroom below `0.82`:** `alimiter=limit=0.82` allowed `-0.9 dBFS` on `MF2-A`. Tightening to `alimiter=limit=0.76:level=disabled` after `loudnorm=I=-14.5:TP=-2.0` consistently keeps peaks `<= -1.2 dBTP`.
11. **Single clean narration track:** In WitLap Batch 1, overlapping Pip + explainer voices collided in intros. Never overlap competing spoken tracks.
12. **Parallax horizon seam (`0.44*H` → `0.30*H`):** Slicing painted rooftops through water towers shears buildings; slice strictly above architectural silhouettes or use true multi-plane assets.
13. **Check actual HF cache contents, not just folder names:** `models--mlx-community--MuseTalk-1.5-q4` exists on disk with an empty `refs/` folder and zero weights.

## Infrastructure, Drive & Publishing

14. **`codev1.gs` vs `codev2.gs` mismatch:** Prompts/old docs cited `...xhw-` (404) and `upload_policy: "READY"`. Live Drive `Videos/` is `1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-` (`b`, not `h`), and live `codev2.gs` demands **`upload_policy: "ALLOW_PUBLIC"`** + **`/^COMMERCIAL_SAFE(?:\s|$)/`** + `flags: []`.
15. **Shared Drive rate limits:** Burst `gdrive` operations can hit `defaultPerMinutePerProject: 12000`; batch calmly and retry transient rate errors after backoff.
16. **Large `git push` timeouts:** A 6.89 MiB pack hit `HTTP 408` (~191 KiB/s) on local push earlier — keep heavy generated `.mp4`/`.wav`/`.png` blobs out of Git where possible (store large renders on Drive, keep lightweight sheets/code/metadata in Git).
17. **`test_sandbox_narrator.py` vs `.venv-mflux`:** `loguru` exists only in `.venv-core`, not `.venv-mflux`. Run archive/narrator/memory tests under `.venv-core` and OpenCV/animation tests under `.venv-mflux`.
18. **Zero-copy `SYNCED` ≠ `PUBLISHED`:** Local Drive sync only delivers files to Apps Script; never report a video as uploaded to YouTube until Apps Script writes back an 11-char `youtube_video_id`.
19. **Primary-source license checks pay off:** Verifying verbatim `ltx-video-2b-v0.9.5.license.txt` revealed Open RAIL-M (allows commercial + non-commercial with mandatory Attachment A(e) machine-generated disclosure) instead of assuming an unclear custom ban.
20. **Eco-Cap `metrics.py` key path:** Read `eco["thermal"]["thermal_status"]` (nested), not top-level `thermal_status`.
21. **Capsule collision vs anchor node 0 (`secondary_physics.py`):** Placing a torso collider over nodes `0..2` blew scarf stretch up to `292%`. Exclude neck-wrap nodes (`collide_start_idx=3`), interpolate anchors across 240 Hz substeps, and end with a PBD follow-the-leader distance projection for `0.0%` stretch.
22. **Exact rig/render scale parity (`MF3-D`):** Passing `scale=0.72` to `draw_character_rig()` against a `0.90`-scale rig detached Kavi's head above his neck. Render split panels at exact rig scale on a wider canvas, then downsample.
23. **OpenCV 5.1 slice contiguity & skin-masked facial overlays (`MF3-F`):** `cv2.ellipse(out[:, :, :3], ...)` fails on non-contiguous RGBA slice views; copy into contiguous `rgb` and mask brow/blink writes to bright skin pixels so dark hair bangs are never painted over.
24. **Offline Qwen3-TTS loading (`tts_worker_qwen.py`):** `HF_HUB_OFFLINE=1` broke `qwen_tts`'s `model_info()` API call; pass the resolved local snapshot directory path directly for zero-network offline inference.
25. **Script-forced captions > raw Whisper ASR display text (`MF3-B/C/D/F/H`):** `faster-whisper tiny.en` produces clean timestamps but occasional proper-noun typos (`"Cavie"`, `"QN3TTS"`, `"vice"`, `"without her bulge"`, `"3 -quarter"`). Next iteration should align original script words strictly to Whisper timestamps.
26. **Receipt-based Drive resume + 65s backoff (`archive_and_sync.py`):** Bulk Drive uploads hit `RATE_LIMIT_EXCEEDED`; caching completed receipts & backing off 65s per transient 403 keeps multi-video sync clean and idempotent.
27. **Read-only PIL NumPy buffers & OpenCV 5.1 int coordinates (`run_mf4.py`):** `np.asarray(pil, dtype=np.uint8)` returns a read-only view that crashes `cv2.line`/`cv2.rectangle` (`Py array marked as readonly`); use `np.array(pil, dtype=np.uint8, copy=True)`. Always cast float coordinates (e.g., `rig.ground_y`) with `int(round(...))` before OpenCV drawing.
28. **Enclose rigid-body test tracks & prevent corner-tipping (`MF4-B`):** Friction races without side bumpers lose sleds off-screen, and high friction (`mu=0.92`) applies corner torque that flips narrow boxes; add bumpers + flat wide sleds (`inv_inertia=0.0`) for pure sliding benchmarks.
29. **Check arm IK target reachability vs scaled bone lengths (`MF4-C`):** At `scale=0.60`, Kavi's arm reach is `118.8 px`; placing targets `148 px` away forced identical error on IK and hardcoded rows. Verify targets sit inside `l1 + l2` and widen multi-character separation to `>= 215 px` (`MF4-D`) so silhouettes never overlap.
30. **Script-forced subtitle display alignment (`edu_composer_v4.py`):** Mapping clean original script tokens onto `faster-whisper tiny.en` segment speech spans eliminated 100% of ASR typos in burned mobile pills (`MF4-A_edu..MF4-I_edu`). Keep benchmark vs video frame counts matched when quoting metrics inside scripts (`MF4-F`: 150f vs 420f).
31. **Continuous scarf ribbon rendering (`run_mf4.py`):** Alternating `shade_rgb` per segment created candy-stripe banding; render one continuous `PAL["ink"]` outline pass underneath a solid coral pass (tip shade only for `u > 0.72`).
32. **`np.int16` overflow silently breaks luminance masks (`clean_mira_and_configs.py`):** `255 * 587 = 149,685` overflows signed `int16` (`max 32,767`)! Cast RGB arrays to `np.int32` before weighted luminance math. Connected-component removal of white blobs `>= 200 px` removed `4,057` head / `20,313` body sticker pixels cleanly while keeping eye sclera intact.
33. **Lower-eyelid squint & double-brow erase (`facial_rig.py`):** High lower-lid pushes (`0.85 * ry`) paint thick frown bars across pupils on `happy`/`amused`; cap push at `0.42 * ry` with a soft `1 px` curve and erase the original brow strip inside a tight skin+brow box below hair bangs.
34. **`espeak-ng -q --ipa` beats naive letter visemes (`MF5-C`):** Local zero-download IPA phonemes + RMS silence gating + anticipatory coarticulation achieved `0.0%` silence flapping (vs `81.02%` loop), `100.0%` `MBP` closure, and all `9` visemes.
35. **Never retry `gdrive mutate upload` blindly after post-upload 403 (`archive_mf5.py`):** Retrying `upload_file()` when only the post-upload `list_folder` check hit `403` created a duplicate `RS-0067` copy. Cache each Drive folder list once, upload strictly once, and retry only verification reads.
36. **Check dict keys for listener vs speaker emotions (`dialogue_perf.py`):** Pass valid `LISTENING_STATES` keys (with safe `.get()` fallback) so scenes like `MF5-K` turn 6 never hit `KeyError: 'happy'`.
37. **Always query full HF repo `?blobs=true` before planning downloads (`CONTINUITYFORGE_RESEARCH.md`):** `FastMetal-1.3B-QAD` has a `1.51 GB` DiT, but the repo totals **`13.40 GB`** due to its `11.36 GB` `fp16` UMT5 text encoder, and MLX supports T2V only (no native start-frame I2V).
38. **Dark slate backgrounds fool un-floored `YCrCb` skin masks (`normalize.py`):** `(24, 28, 42)` BGR lies inside `[133..173] × [77..127]` `Cr/Cb` without a luminance floor, and horizontal horizon edges bias naive Canny centroids to `x=center`. Require `Y >= 65` + vertical Sobel `|dI/dx|` + median-subtracted chroma salience (`420.0 px → 0.0 px` error).
39. **`ebur128` logs instantaneous `-70.0 LUFS` before the final summary (`inspector.py`):** Use `re.findall(...)[-1]` instead of `re.search(...)` so integrated LUFS matches reality (`-14.3 LUFS`, not `-70.0`).
40. **Global Reinhard LAB matching cannot undo per-character hue drift (`CF-BENCH-001`):** A "cool indigo moonlight" `FLUX.2 Edit` prompt shifted the right fighter's red glow to cyan. LAB (`strength=0.85`) fixed global exposure/dusk tone (`ΔE 38.62 → 7.17`, `SSIM 0.3396 → 0.5094`), but could not restore red hue — use masked per-object grading or neutral-lighting edit prompts.
41. **Keep `__init__.py` free of eager `cv2` imports & pass `HOME` + `/usr/sbin/taskpolicy`:** Lets `.venv-core` / `.venv-kokoro` import lightweight modules like `voice_continuity.py` cleanly, and ensures offline HF cache lookup succeeds inside `taskpolicy -b` subprocesses.

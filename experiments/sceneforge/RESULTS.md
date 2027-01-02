# Operation SceneForge — Results (`experiments/sceneforge/RESULTS.md`)

**Branch:** `exp/sceneforge` (base: `docs/research-constitution @ cc7ed98`; `main` untouched @ `11226bd`)  
**Parent Standard:** `docs/CREATOROS_RESEARCH_CONSTITUTION.md` (`DEC-016` — first Forge executed end-to-end under the permanent constitution!)  
**Hardware / Budget:** Apple M4 MacBook Air (16 GB unified RAM), local-first, `eco_4gb`, **₹0**, zero unauthorized model downloads.  
**Archive & Drive Status:** **`RS-0089`** (`SF-LAB` raw → `Non_Publishable/`, `HOLD`) and **`RS-0090`** (`SF-LAB_edu` edu → `RS_Main`, `ALLOW_PUBLIC`) are **`SYNCED`** on Google Drive via `rclone:gdrive-personal` (**`90/90` total Render Sandbox entries synced**; `43` main `RS`, `47` `Non_Publishable/` + 1 untouched `RS-0067` dup).

---

## 1. Ten Independent Completion Gates (Constitution §5)

| # | Gate | Status | Evidence |
|---:|---|---|---|
| 1 | `IMPLEMENTED` | **PASS** | `creatoros/sceneforge/` (6 modules implementing `creatoros.core.SceneForgeHook`) |
| 2 | `AUTOMATED_TESTED` | **PASS** | `tests/test_sceneforge.py` (`5/5`) + Core/VF/MF5 regressions (`26/26` PASS) |
| 3 | `ENGINEERING_VIDEO_RENDERED` | **PASS** | `experiments/sceneforge/videos/SF-LAB.mp4` (`32.0s`, `1080×1920`, `30 FPS`) |
| 4 | `ENGINEERING_VIDEO_QA_PASSED` | **PASS (Auto + Visual Sheet)** | `11/11` Tech QA (`-15.1 LUFS`, `-7.3 dBTP`), `sheet_SF-LAB.jpg` inspected; *human full-motion playback pending* |
| 5 | `EDUCATIONAL_VIDEO_RENDERED` | **PASS** | `experiments/sceneforge/videos/SF-LAB_edu.mp4` (`68.53s`, `1080×1920`, `30 FPS`) |
| 6 | `EDUCATIONAL_VIDEO_QA_PASSED` | **PASS (Auto + Visual Sheet)** | `11/11` Tech QA (`-14.6 LUFS`, `-2.4 dBTP`), 10/10 questions answered, warm Kavi badge fixed, `sheet_SF-LAB_edu.jpg` inspected; *human listening pending* |
| 7 | `LEARNING_MATERIAL_DOCUMENTED` | **PASS** | 8-item spec in `docs/SCENEFORGE_RESEARCH.md` + `edu_lab/script.txt` + `explanation.md` + `subtitles.srt` |
| 8 | `METADATA_VALIDATED` | **PASS** | `RS-0089.json` & `RS-0090.json` validated (2 tags, `COMMERCIAL_SAFE`, zero `<`/`>`, `flags: []` on `RS-0090`) |
| 9 | `GOOGLE_DRIVE_SYNCED` | **PASS** | Verified via `rclone:gdrive-personal`, receipts in `Render Sandbox/Reports/RS-0089_transfer.json` & `RS-0090_transfer.json` |
| 10 | `FINAL_ARCHIVE_VERIFIED` | **PASS** | `EXPERIMENT_REGISTRY.md` updated + `memory_check` (`errors=0`) |

---

## 2. Controlled Benchmarks (`experiments/sceneforge/results/sf_benchmarks.json`, M4 CPU)

### Cold vs SHA-256 Cached Environment Render
| Environment | Default Lighting | Props | Cold (ms) | Warm Cached (ms/f) | Warm CPU FPS | Speedup |
|---|---|---:|---:|---:|---:|---:|
| **`creatoros_lab`** | `lab_cool` | 5 | 34.6 | **25.4** | **39.4** | `1.37×` |
| **`rooftop_sunset`** | `golden_hour` | 3 | 85.3 | **35.4** | **28.3** | **`2.41×`** |
| **`city_alley_rain`** | `night` | 5 | 187.4 | **49.0** | **20.4** | **`3.82×`** |

### Weather Particle Throughput & Spatial Continuity Validator
- `clear`: `0 pts` · `0.22 ms/f`
- `dust`: `110 pts` · `0.88 ms/f`
- `rain`: `420 pts` · `1.65 ms/f`
- `storm`: `680 pts` · `2.08 ms/f`
- **Live Video A cache ratio:** **`2,201` hits / `19` misses (`99.14%` hit rate!)**
- **Continuity validator:** **`0.060 ms`** · `clean_errors = 0` · `drift_caught = True` · `light_flip_caught = True`

---

## 3. Two-Video Deliverables & Drive Receipts (`SYNCED` ≠ `PUBLISHED`)

| RS ID | Video | Variant | Dur (s) | LUFS / dBTP | Policy / Bucket | Drive Meta ID | Drive Video ID |
|---|---|---|---:|---|---|---|---|
| **`RS-0089`** | `SF-LAB.mp4` | `raw_benchmark` | `32.00` | `-15.1 / -7.3` | `HOLD` / `Non_Publishable/` | `1bek-fIXhfFALizk_hh8UBEJ_LmTgKLPy` | `1maJQk17ii3a3cdyYglNVp5ule1Xfxn2M` |
| **`RS-0090`** | `SF-LAB_edu.mp4` | `educational` | `68.53` | `-14.6 / -2.4` | `ALLOW_PUBLIC` / `RS_Main` | `1uowZXhc22M_l3zNzcvpIg_Y3Xr3TSMMr` | `1X7NP2_8Jn-NTmqAR6gsXNfoMaRHvMq_G` |

---

## 4. Honest Limitations & Human QA Checklist (**PENDING**)
1. **Minor visual polish:** In `city_alley_rain`, the left `lamp_a` globe slightly overlaps the `"L"` in `"LAB 24H"`. Procedural lab/alley walls are intentionally simpler than hand-painted matte paintings.
2. **Human QA pending:** Watch `SF-LAB.mp4` (verify lighting sweep, rain slant, directional shadow flip, and `28.0–30.2s` red `ground_drift` fault window) and listen to `SF-LAB_edu.mp4` (verify Kavi's pronunciation of `"SceneForge"`, `"SHA-256"`, `"parallax"`, and `"StoryForge"`, BGM ducking, and caption pacing).
3. **No 2D normal-map lighting yet** — queued for future SceneForge/RenderForge iteration.
4. **Drive publishing:** Files are `SYNCED`; `codev2.gs` handles YouTube queue & publication independently.

## 5. Reproduction Commands
```bash
PYTHONPATH=. .venv-core/bin/python -m unittest tests/test_sceneforge.py tests/test_creatoros_core.py tests/test_voiceforge.py
PYTHONPATH=. .venv-mflux/bin/python -m experiments.sceneforge.sf_benchmarks
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-core/bin/python -m experiments.sceneforge.build_sf_edu --narrate
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-mflux/bin/python -m experiments.sceneforge.build_sf_demo
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-mflux/bin/python -m experiments.sceneforge.build_sf_edu --render
PYTHONPATH=. .venv-core/bin/python -m experiments.sceneforge.archive_sf
```

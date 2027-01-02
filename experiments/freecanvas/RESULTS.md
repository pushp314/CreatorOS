# Project FreeCanvas — Results & QA Summary

## 1. Deliverables Checklist

| # | Deliverable | Path | Spec / Size | Status |
|---|---|---|---|---|
| 1 | Main animated short film | `experiments/freecanvas/videos/The_Last_Bell_FreeCanvas.mp4` | `1080×1920`, `30 FPS`, `72.00s`, `51.18 MiB` (`53.66 MB`), `-14.6 LUFS`, `-2.3 dBTP` | **PASS (11/11 auto QA)** |
| 2 | Poster thumbnail | `experiments/freecanvas/results/thumbnail.jpg` | `1080×1920`, JPEG, clean centered title | **PASS (inspected)** |
| 3 | English subtitle file | `experiments/freecanvas/the_last_bell_en.srt` | 8 dialogue cues (`00:00:10,600`–`00:01:08,040`) + burned-in subs | **PASS** |
| 4 | Editable production source ZIP | `experiments/freecanvas/FreeCanvas_Source.zip` | Scripts, timeline, SRTs, reports, metadata (no media/weights) | **Built below** |
| 5 | Production report | `experiments/freecanvas/PRODUCTION_REPORT.md` | Full creative, technical & honest-limits breakdown | **PASS** |
| 6 | YouTube metadata | `experiments/freecanvas/youtube_metadata.md` | Film + `RS-0092` metadata (2 tags, zero angle brackets) | **PASS** |
| 7 | Technical QA records | `experiments/freecanvas/results/film_qa.json`, `edu_qa.json` | 11/11 checks each + SHA-256 checksums | **PASS** |
| 8 | Separate educational video | `experiments/freecanvas/videos/FreeCanvas_EDU.mp4` | `1080×1920`, `30 FPS`, `59.667s`, `30.87 MiB`, `-14.6 LUFS`, `-2.4 dBTP` | **PASS (11/11 auto QA)** |

---

## 2. Automated Technical QA

| Metric | `The_Last_Bell_FreeCanvas.mp4` (`RS-0091`) | `FreeCanvas_EDU.mp4` (`RS-0092`) |
|---|---:|---:|
| Resolution / FPS | `1080×1920` / `30.0` | `1080×1920` / `30.0` |
| Codec / Pixel Format | `h264` / `aac` / `yuv420p` | `h264` / `aac` / `yuv420p` |
| Video / Audio Duration | `72.00s` / `72.00s` | `59.667s` / `59.662s` |
| File Size | `51.18 MiB` (`53,662,743` B) | `30.87 MiB` (`32,365,879` B) |
| Integrated Loudness | `-14.6 LUFS` | `-14.6 LUFS` |
| True Peak | `-2.3 dBTP` | `-2.4 dBTP` |
| Extended Black Segments | `0` | `0` |
| Render Time (Eco-Cap) | `244.35s` (`8.84 FPS`) | `114.72s` |
| SHA-256 | `14dd6d5f…273f03` | `aa7391fd…16b9d` |
| Automated Checks | **11 / 11 PASS** | **11 / 11 PASS** |
| Human Full-Motion & Listening QA | **PENDING** | **PENDING** |

---

## 3. Separate QA Domains

- **Technical QA:** PASS (`11/11` both videos; clean exit code `0`, exact duration match).
- **Animation QA:** Inspected 10-shot film sheet (`sheet_film.jpg`), centered title card, `thumbnail.jpg`, and 8-tile EDU sheet (`sheet_edu.jpg`). Upgraded v2 silhouettes, wagasa umbrella-blade, close-ups, and unobstructed poster title verified. Full-motion playback review by founder still **PENDING**.
- **Audio QA:** Measured `-14.6 LUFS`, `-2.3/-2.4 dBTP`, zero clipping, zero dialogue overlaps. Human listening evaluation of phonetic Hinglish pronunciation, reverb balance, and ducking still **PENDING**.
- **Educational QA:** Separate `59.667s` Kavi-narrated breakdown (`131` DP-aligned words) covering what was built, why Ukiyo-Noir, how animation works, voices/score/SFX, rendering, and future upgrades.

---

## 4. Render Sandbox Archival & Licensing

- **Licenses:** `Kokoro-82M` (`Apache-2.0`), `Qwen3-TTS-12Hz-0.6B-CustomVoice` (`Apache-2.0`), `faster-whisper tiny.en` (`MIT`), `DM Sans` (`SIL OFL 1.1`), `espeak-ng 1.52.0` (`GPL-3.0` external CLI), plus original CreatorOS code/art/score/SFX.
- **Note:** `SYNCED` ≠ `PUBLISHED`. Direct YouTube uploads and `codev2.gs` edits are never performed.

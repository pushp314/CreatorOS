# CreatorOS — Render Sandbox Content & Educational Standards (`docs/CONTENT_STANDARD.md`)

**Brand:** Render Sandbox (`https://www.youtube.com/@rendersandbox`)  
**Repository:** `https://github.com/pushp314/creatoros`  
**Presenter:** Kavi (see `docs/CHARACTER_BIBLE.md`)  
**Parent Directive:** **`docs/CREATOROS_RESEARCH_CONSTITUTION.md`** *(mandatory two-video rule, 10-question standard, learning spec, 10 completion gates)*

---

## 1. Two-Variant Research Format (Mandatory — Never Combine)

Every meaningful R&D experiment **must** produce two **separate** linked files (never combine into one video or overwrite raw evidence with edited educational cuts):

| Variant | Role | Default Duration | Typical Destination |
|---|---|---:|---|
| **A. Engineering Test / Demonstration (`raw_benchmark`)** | Live technical proof, frame inspection, regression tests, before/after, reproducible algorithm output | `10–60 s` | `Non_Publishable/` if raw-only/short/failed, or main `RS` if self-contained & eligible |
| **B. Educational Explanation (`educational`)** | Independently understandable plain-English teaching video presented by Kavi (or Kavi + Mira) | `30–75 s` | Main `RS` (`ALLOW_PUBLIC`) when all QA & license checks pass |

Link both variants via `parent_experiment_id` (and shared `experiment_group` / `variant_type` metadata fields).

---

## 2. Ten Required Questions (Educational Variant — Aligns With Constitution §2)

Every educational research video MUST answer (expanding the earlier 7-question baseline; `DEC-016`):

1. **WHAT** did we build or investigate?
2. **WHY** was this necessary?
3. **WHAT** problem were we solving?
4. **HOW** does the underlying technology work?
5. **HOW** did we implement it?
6. **WHAT** tests did we perform?
7. **WHAT** were the actual results? *(real measured numbers only)*
8. **WHAT** did not work? *(honest defects / failures)*
9. **WHAT** did we learn?
10. **WHAT** comes next?

---

## 3. Pacing & Structure

- **Narration Structure (Constitution §3):** `OPENING HOOK → INTRODUCE THE PROBLEM → EXPLAIN THE CONCEPT → SHOW THE IMPLEMENTATION → DEMONSTRATE THE RESULT → EXPLAIN LIMITATIONS → SUMMARIZE WHAT WE LEARNED → NEXT RESEARCH DIRECTION`.
- **Opening (0–3 s):** Immediate visual hook — show the bug, artifact, or striking comparison + ask a clear question. No long logo intros.
- **Explanation (3–18 s):** Explain the concept with simple non-jargon language, readable diagrams, bone/mesh/vector overlays, and live algorithm visualization.
- **Comparison (18–42 s):** Side-by-side baseline vs improved result under identical conditions, clearly labeled with actual measured benchmarks (never use `Δ` glyph in `DM Sans` — use ASCII `Delta` or `%`!).
- **Conclusion (final 5–10 s):** Summarize real gain, state remaining limitation honestly, tease the next experiment, subtle Render Sandbox branding.

---

## 4. Technical & Visual Standards

- **Format:** Vertical `1080×1920` (`9:16`), `30 FPS`, MP4 container, `H.264` (`h264_videotoolbox` or `libx264`), `yuv420p`, `BT.709`, `+faststart`.
- **Branding Palette** *(verified from `rig_kavi.json` / `MotionForge.html`; dedicated PNG/SVG logo not yet present — marked proposed)*:
  - Background: `#101C25` (deep slate navy)
  - Grid / subtle lines: `#263B48`
  - Primary accent (Cyan): `#47D8DC` (bones / improved / CreatorOS)
  - Secondary accent (Amber): `#FFBD59` (joints / warnings / highlights)
  - Muted secondary: `#287D90` (back limbs / baseline)
  - Positive check: `#70EE9C` (foot lock / pass)
  - Text light: `#EBF4F7` / labels `#91B0BC`
- **Typography & Safe Zones:** `DM Sans` (SIL OFL 1.1) — avoid missing Unicode glyphs like `Δ`. Keep primary titles & captions away from YouTube Shorts right-side buttons and bottom chrome (`bottom >= 260 px` clear, `side margins >= 60 px`).
- **Subtitles:** Accurate, word-aligned `.srt` saved alongside every educational video + high-contrast burned mobile-readable captions (max ~4 words / 26 chars per chunk, no overlaps).

---

## 5. Audio Standards (Generate Narration FIRST!)

- **Workflow:** Write & verify script → generate narration WAV **before** final animation timing → compute exact scene durations & lip-sync visemes from real WAV duration.
- **Targets:**
  - Integrated loudness: **`-16.0 to -14.0 LUFS`**
  - True peak: **`<= -1.0 dBTP`** (use `alimiter=limit=0.76:level=disabled` after two-pass `loudnorm=I=-14.5:TP=-2.0`)
  - Background music / ambience: ducked clearly below narration (`~10–18%` linear gain / `-16 to -20 dB` relative)
  - Zero clipping, zero overlapping colliding voices, natural pauses.
- **Verification:** Always verify audio both numerically (`loudnorm`/true peak/sync) **and** qualitatively (note explicitly if human listening check by founder is still pending vs automated verification).

---

## 6. Preserved Sidecar Package per Educational Video

For every educational video, store:
1. Narration script (`.txt`/`.md`)
2. Storyboard & shot list (`.json`/`.md`)
3. Verified technical/math explanation notes
4. Benchmark references (`benchmarks.json`)
5. Subtitle file (`.srt` + `.ass` if used)
6. Audio configuration (model, voice, speed, mastering target)
7. Visual asset & model license references

---

## 7. Independent Four-Track QA Rubric

Never collapse all checks into one `passed` flag. Always report separately:

1. **Technical QA:** FFprobe stream/codec/pix_fmt/res/fps/duration, AV sync, black frames, loudness, true peak, SHA-256, `<= 45 MB`.
2. **Animation QA:** Bone-length error, ground penetration, world-space stance foot sliding, L/R gait alternation per steady state, transition angle jumps, visual limb continuity, seam artifacts, secondary physics stability (no spikes/blowups), character identity consistency.
3. **Audio QA:** Intelligibility, pronunciation of technical terms, natural pacing, no robotic clipping, BGM ducking, lip/subtitle timing offset (flag honestly if human listening review pending).
4. **Educational QA:** Answers all 7 questions, accurate math/claims, no misleading comparisons, readable mobile text & safe zones, understandable without knowing internal `RS`/`MF` IDs, honest limitations.

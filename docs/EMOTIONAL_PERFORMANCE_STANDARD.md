# Emotional Performance Standard (`docs/EMOTIONAL_PERFORMANCE_STANDARD.md`)

**Important Disclaimer:** Emotional state parameters (`valence`, `arousal`, `confidence`, `tension`, `attention`, `engagement`) are **controllable animation design variables** — NOT objective psychological measurements or diagnoses.

---

## 1. Subtlety & Believability Rules

1. **Default to restraint:** Real acting relies on subtle brow offsets, slight eye squints, head tilts, and quiet pauses — NOT constant exaggerated anime shouting faces.
2. **Smooth transitions (zero popping):** Every expression change uses configurable transition durations (`0.18–0.55s`), interpolation curves (`ease_in_out_cubic`, `spring_settle`, `snap_attack`), and interruption blending from the current active controller values.
3. **Neutral breathing room:** Allow calm `neutral` recovery between emotional beats so peaks remain meaningful.
4. **Mixed expressions supported:** Layer weights cleanly (e.g. `0.65 * happy + 0.35 * embarrassed` or `0.60 * curious + 0.30 * worried`).
5. **15 Base Reusable Presets (`EXP-42`):** `neutral`, `happy`, `sad`, `angry`, `fearful`, `surprised`, `confused`, `curious`, `disgusted`, `excited`, `embarrassed`, `worried`, `determined`, `tired`, `amused` — each tested at **low (`0.30`), medium (`0.65`), and high (`1.00`)** intensity.

## 2. Eye, Gaze & Listening Standards (`EXP-45`, `EXP-48`)

- **Eye-head lead:** Eyes jump first (`~2–3` frame ballistic saccade); head follows smoothly over `~0.12–0.28s`.
- **Natural blinking:** Seeded `2.6–5.0s` intervals, asymmetric subtle timing, suppressed during peak shock/surprise, occasionally coupled to large gaze shifts.
- **Listener mouth lock:** When character B is **listening** to character A, character B's mouth MUST remain closed (`viseme="X"`, `mouth_open=0.0`) unless explicitly emitting a timed backchannel cue (`"mm-hmm"`).
- **Non-identical reactions:** Listeners never mirror the speaker's exact expression on the exact same frame; add a `0.18–0.45s` reaction delay and distinct listening state (`attentive`, `curious`, `confused`, `agreeing`, `disagreeing`, `surprised`, `concerned`, `amused`, `distracted`, `thinking`).

## 3. Priority Resolution Order (`PerformanceTimeline`)

Lowest → Highest:
1. `base_emotion` (6D continuous state with persistence/decay)
2. `listening_reaction` (conversational state + reaction delay)
3. `acting_pattern` (posture, head nod/shake/tilt, gesture scale)
4. `dialogue_expression` (scripted beat override)
5. `microexpression` (brief `0.15–0.35s` brow/lid/mouth glint)
6. `viseme_mouth` (phoneme/silence-gated lip sync — overrides mouth only!)
7. `blink_override` (upper eyelid closure — never blocks brows/mouth!)

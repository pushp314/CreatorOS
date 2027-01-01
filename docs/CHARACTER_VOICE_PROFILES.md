# Character Voice Profiles (`docs/CHARACTER_VOICE_PROFILES.md`)

All voices are **100% locally cached, Apache-2.0 licensed, zero voice cloning, zero imitation of real people**.

---

## 1. Active Cast

| Character | Primary Voice | Provider & License | Speed | Delivery Personality | Status |
|---|---|---|---:|---|---|
| **Kavi** | `am_puck` | `hexgrad/Kokoro-82M` (Apache-2.0) | `1.00–1.02` | Warm, clear, curious young engineer-explainer | Active (provisional — pending founder listening sign-off) |
| **Mira** | `af_heart` | `hexgrad/Kokoro-82M` (Apache-2.0) | `1.02–1.03` | Crisp, observant, expressive courier partner | Active (distinct contrast vs Kavi) |

## 2. Cached Alternate / Benchmark Voices

| Voice | Provider & License | Measured Role |
|---|---|---|
| `am_michael` | `Kokoro-82M` (Apache-2.0) | MF3 benchmark (`WER 0.1429` — runner-up) |
| `bm_george` | `Kokoro-82M` (Apache-2.0) | Cached British male alternate (unbenchmarked in MF5) |
| `aiden` | `Qwen3-TTS-12Hz-0.6B-CustomVoice` (Apache-2.0) | MF3 benchmark (`WER 0.1071`, `19.09s`, `"Covey"`) + **MF5 `EXP-47` `instruct` emotion control test** |

## 3. Expressive Speech Policy (Honest Boundaries)

- **Do NOT** present crude pitch-shifting or speed cranking as genuine emotional speech synthesis.
- Use **true conditioning** where supported (`Qwen3-TTS 0.6B` `instruct` prompt), or **natural phrasing, punctuation pauses, and segmented pacing** (`Kokoro-82M`), and document the exact trade-off honestly (speed vs expressiveness vs WER/pronunciation).
- **Audio mastering targets:** Integrated loudness **`-16.0 to -14.0 LUFS`**, true peak **`<= -1.0 dBTP`** (`alimiter=limit=0.76:level=disabled` after two-pass `loudnorm`), BGM ducked quietly below speech (`~10%` gain), zero unintended simultaneous speech.
- **Technical pronunciation map (Kavi):** `IK -> "eye kay"`, `FK -> "eff kay"`, `LBS -> "linear blend skinning"`, `XPBD -> "X P B D"`, `CCD -> "C C D"`, `px/f -> "pixels per frame"`, `LUFS -> "luffs"`, `dBTP -> "decibels true peak"`, `IPA -> "I P A"`, `G2P -> "G two P"`.

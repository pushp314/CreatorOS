# Voice, Expressions & Honest Lip-Sync (MF3-F_edu)

**1. What are we investigating?**
Local Apache-2.0 TTS voice selection + 6 expressions + blinking + word-aligned 8-viseme lip-sync.

**2. Why does it matter?**
Educational R&D videos need a consistent, clear presenter without robotic flapping.

**3. Previous approach**
Silent raw demos or simple RMS oval flapping without word alignment.

**4. New method**
Kokoro vs Qwen3-TTS benchmark, faster-whisper word timing -> 8 visemes modulated by RMS/ZCR + seeded blinks.

**5. Visual comparison**
Live expression matrix cycling neutral, happy, fear, anger, surprise, curiosity while speaking.

**6. Actual result**
Zero network downloads; narration-first pipeline guarantees AV sync and silence-locked mouth.

**7. Remaining limits**
2D vector visemes are less photorealistic than full neural lip-sync (MuseTalk cache was empty).

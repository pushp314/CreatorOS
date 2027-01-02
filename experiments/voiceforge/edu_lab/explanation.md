# Inside VoiceForge and CreatorOS Core (VF-LAB_edu)

**Problem**
Default TTS mispronounced Kavi & Mira and lacked a shared timeline tying audio, visemes, and captions.

**How TTS Works**
Text -> phonemes -> acoustic waveform locally on M4 (Kokoro-82M & Qwen3-TTS-0.6B, Apache-2.0).

**Voice Identity**
Versioned CharacterRegistry profiles lock Kavi (am_puck) and Mira (af_heart) + Misaki IPA overrides.

**Emotion Control**
Honest separation: Kokoro phrasing-only vs Qwen3-TTS native instruct conditioning across 10 emotions.

**Facial Sync**
Core TimelineEngine + EventBus feed cached 9-viseme espeak-ng tracks directly to MotionForge V.

**Results & Limits**
58.46s lab demo, 0 overlaps, -14.9 LUFS / -2.3 dBTP. Human listening sign-off pending.

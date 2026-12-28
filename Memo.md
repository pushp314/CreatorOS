# CreatorOS — Media Engine
## Technical Project Memo & Agent Engineering Specification

**Project:** CreatorOS  
**Component:** Media Engine Prototype  
**Document Type:** Technical Architecture & Implementation Memo  
**Version:** 1.0  
**Status:** Approved for prototyping  
**Primary Objective:** Generate a complete, professional-quality 30-second vertical video using open-weight AI voice generation and programmatic video rendering.

---

# 1. Executive Summary

CreatorOS is a self-hosted, AI-powered content creation and social media publishing platform designed to automate the production and distribution of digital content.

Before developing the complete CreatorOS platform, we will build an independent Media Engine prototype.

The Media Engine will demonstrate that our system can:

1. Accept a video topic and script.
2. Generate natural-sounding human speech using an open-weight text-to-speech model.
3. Create a visual sequence corresponding to the script.
4. Generate synchronized subtitles.
5. Combine voice, visuals, subtitles, music and effects.
6. Render a finished vertical video using FFmpeg.
7. Export a publication-ready MP4 file.

The first prototype must produce one complete 30-second video.

We will initially avoid complex text-to-video generation. Instead, we will use programmatic video composition with images, motion graphics, typography and audio.

A separate experiment will benchmark Wan 2.2 for AI-generated video scenes. It will not be a dependency of the initial prototype.

**Core philosophy: Build a reliable production pipeline before introducing expensive and computationally intensive generative models.**

# 2. Project Objectives

## Primary objectives

- Develop an independent, reusable video production engine.
- Prioritise open-source and commercially usable AI models.
- Avoid mandatory paid AI APIs.
- Support local inference wherever practical.
- Produce consistent 1080 × 1920 vertical videos.
- Maintain synchronization between speech, subtitles and visual scenes.
- Keep every generated asset locally accessible.
- Make the pipeline configurable and reproducible.
- Prepare the engine for future integration with CreatorOS.

## Secondary objectives

- Evaluate voice quality across different models.
- Measure generation time and resource consumption.
- Support multiple voice profiles.
- Create reusable video templates.
- Establish a modular architecture for additional AI providers.
- Prepare an independent GPU-worker interface for future video generation.

# 3. Approved Technology Stack

The following technologies are the initial approved choices.

| Component | Technology | Responsibility |
|---|---|---|
| Programming language | Python 3.11+ | Pipeline orchestration |
| Speech generation | Qwen3-TTS | Primary voice generation |
| Lightweight speech | Kokoro-82M | Secondary voice benchmark |
| Video rendering | FFmpeg | Final video composition |
| Speech recognition | Whisper / faster-whisper | Transcription |
| Image processing | Pillow | Image preparation |
| Numerical processing | NumPy | Audio and timing operations |
| API interface | FastAPI | Future service interface |
| Configuration | YAML / JSON | Templates and generation settings |
| Containerisation | Docker | Reproducible deployment |

Use compatible, officially maintained model implementations and record their exact versions.

Before downloading model weights, verify the specific checkpoint's licence, dependencies, hardware requirements and commercial-use permissions.

Official references:

- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS
- Kokoro: https://github.com/hexgrad/kokoro
- FFmpeg: https://ffmpeg.org/
- Whisper: https://github.com/openai/whisper
- faster-whisper: https://github.com/SYSTRAN/faster-whisper

# 4. Hardware and Execution Environment

Our available infrastructure:

**Primary development machine**
- MacBook Air M4.
- 16 GB unified memory.
- 512 GB storage.
- macOS.

**Production infrastructure**
- Ubuntu 24.04 VPS.
- Hostinger KVM-8.
- Docker support.
- No assumed dedicated GPU.

## Hardware strategy

The agent must distinguish between CPU inference, Apple Silicon acceleration and CUDA-based GPU inference.

Do not assume that a model supporting CUDA automatically supports Apple Silicon acceleration.

The first responsibility is to inspect the actual environment.

Record:

- Operating system.
- Python version.
- CPU architecture.
- Available RAM.
- Available disk space.
- GPU availability.
- PyTorch backend.
- FFmpeg version.
- Model compatibility.

Do not attempt to load multiple large models simultaneously on the 16 GB Mac.

Implement resource-aware model loading and unloading.

If the primary Qwen3-TTS checkpoint cannot run reliably on the Mac, evaluate smaller supported configurations or an external GPU worker. Do not silently replace the approved model.

# 5. Media Engine Architecture

The prototype must follow a modular pipeline.

## Stage 1: Input Processing

Accept a structured project configuration containing:

- Project name.
- Video title.
- Topic.
- Script.
- Language.
- Target duration.
- Video dimensions.
- Frame rate.
- Voice profile.
- Visual style.
- Subtitle style.
- Background music configuration.
- Output location.

Example:

```json
{
  "project_name": "dns-security-001",
  "title": "How DNS Cache Poisoning Works",
  "language": "en",
  "target_duration": 30,
  "width": 1080,
  "height": 1920,
  "fps": 30,
  "voice_profile": "technical_presenter",
  "visual_style": "cinematic_educational",
  "subtitles": true,
  "background_music": true
}
```

The script should be divided into manageable speech segments.

Do not generate one enormous audio file if segmented generation produces better timing and editing control.

## Stage 2: Voice Generation

Primary model: Qwen3-TTS.

Initial model evaluation:

- Qwen3-TTS 0.6B.
- Qwen3-TTS 1.7B.

The agent must test hardware compatibility before selecting the default model.

Generate speech with appropriate:

- Pronunciation.
- Pacing.
- Pauses.
- Sentence emphasis.
- Emotional expression.
- Conversational delivery.

Create three initial voice profiles:

**Technical Presenter**
- Clear.
- Confident.
- Conversational.
- Suitable for cybersecurity and educational content.

**Storyteller**
- Expressive.
- Suspenseful.
- Dramatic.
- Suitable for storytelling and horror content.

**Professional Presenter**
- Calm.
- Authoritative.
- Natural.
- Suitable for professional and business content.

These profiles are configuration presets, not necessarily three separate cloned voices.

Do not clone a real person's voice without explicit permission.

### Audio output requirements

- WAV master files.
- Consistent sample rate.
- Consistent channel configuration.
- No clipping.
- No abrupt segment boundaries.
- Natural pauses.
- Proper sentence transitions.

Retain individual audio segments and their metadata.

## Stage 3: Visual Asset Preparation

The initial prototype will use:

- Original generated images.
- Licensed stock footage where appropriate.
- User-provided media.
- Programmatically generated graphics.
- Animated typography.
- Simple diagrams.

Do not require Wan 2.2 for the initial render.

Each visual scene should be associated with a script segment or timeline range.

Implement:

- Aspect-ratio correction.
- Image scaling.
- Cropping.
- Motion effects.
- Zoom and pan.
- Scene transitions.
- Background treatment.

Avoid stretching images or distorting subjects.

## Stage 4: Subtitle Generation

Use the script as the initial transcript and Whisper/faster-whisper for optional audio verification and alignment.

Generate word-level or phrase-level timestamps where practical.

Requirements:

- Accurate timing.
- Readable typography.
- Proper line wrapping.
- High contrast.
- Safe margins.
- Consistent positioning.
- No subtitle overlap.

The subtitle system must support:

- Standard subtitles.
- Animated word highlighting.
- Emphasised keywords.
- Custom typography.
- Brand-specific styling.

## Stage 5: Background Audio

Support:

- Background music.
- Sound effects.
- Intro and outro audio.
- Audio ducking during speech.

Only use original, user-owned or appropriately licensed audio.

The voice must remain intelligible above background music.

Music volume should be configurable rather than hardcoded.

## Stage 6: FFmpeg Rendering

FFmpeg is the authoritative rendering and encoding engine.

Initial output specification:

| Property | Required output |
|---|---|
| Format | MP4 |
| Video codec | H.264 |
| Audio codec | AAC |
| Width | 1080 |
| Height | 1920 |
| Frame rate | 30 FPS |
| Orientation | 9:16 |
| Duration | Approximately 30 seconds |
| Pixel format | yuv420p |
| Fast-start | Enabled |

The rendered file must be playable in standard media players and suitable for YouTube Shorts.

Do not force the video to exactly 30 seconds by cutting off speech.

The actual duration should follow the complete script and audio. Aim for 30 seconds, with an initial acceptable range of 27–33 seconds.

## Stage 7: Export

Every completed project must contain:

```text
output/
└── dns-security-001/
    ├── final.mp4
    ├── thumbnail.jpg
    ├── project.json
    ├── script.txt
    ├── subtitles.srt
    ├── subtitles.ass
    ├── render_metadata.json
    ├── audio/
    │   ├── segment_001.wav
    │   ├── segment_002.wav
    │   └── final_voice.wav
    ├── visuals/
    │   ├── scene_001.png
    │   ├── scene_002.png
    │   └── scene_003.png
    └── logs/
        ├── generation.log
        └── rendering.log
```

Preserve intermediate files so that individual scenes, subtitles or audio segments can be regenerated without rebuilding everything.

# 6. Wan 2.2 — Separate Video Generation Experiment

Wan 2.2 TI2V-5B will be evaluated separately.

Official repository:

https://github.com/Wan-Video/Wan2.2

Initial experiment:

- Text-to-video.
- Image-to-video.
- Short cinematic scenes.
- 720p output.
- 24 FPS.
- Prompt consistency.
- Motion quality.
- Generation time.
- GPU memory consumption.

The experiment must determine whether AI-generated scenes offer sufficient visual improvement to justify their computational cost.

Do not integrate Wan into the production pipeline until the benchmark is complete.

Create an independent experiment directory:

```text
experiments/
└── wan-2.2/
    ├── prompts/
    ├── input_images/
    ├── generated_videos/
    ├── benchmarks/
    └── evaluation.md
```

Never assume that a model that runs on a rented GPU will also run locally.

# 7. Benchmarking and Quality Evaluation

We need objective measurements rather than subjective claims.

## Voice benchmark

Test Qwen3-TTS 0.6B, Qwen3-TTS 1.7B where hardware permits, and Kokoro-82M.

Evaluate:

- Naturalness.
- Pronunciation.
- Emotional expression.
- Speaking consistency.
- Audio clarity.
- Generation time.
- Peak memory consumption.

Use the same script for all models.

## Video benchmark

Evaluate the Wan experiment using:

- Motion quality.
- Visual consistency.
- Prompt adherence.
- Frame artefacts.
- Generation time.
- GPU memory usage.
- Cost per accepted scene.

## Rendering benchmark

Measure:

- Total rendering time.
- Output size.
- Audio/video synchronization.
- Subtitle alignment.
- Frame rate.
- Encoding errors.
- Playback compatibility.

Store benchmark results in structured JSON and a human-readable report.

# 8. Testing and Acceptance Criteria

The prototype is not complete merely because FFmpeg produces an MP4.

It must pass the following tests.

### Functional requirements

- [ ] Accept a valid project configuration.
- [ ] Load the selected voice model.
- [ ] Generate speech from the supplied script.
- [ ] Save individual audio segments.
- [ ] Prepare visual scenes.
- [ ] Generate synchronized subtitles.
- [ ] Combine all assets.
- [ ] Render a valid MP4.
- [ ] Generate a thumbnail.
- [ ] Save project metadata.
- [ ] Preserve logs and intermediate assets.

### Quality requirements

- [ ] No missing audio segments.
- [ ] No abrupt audio cut-offs.
- [ ] No clipping.
- [ ] No visibly distorted images.
- [ ] No subtitle overlap.
- [ ] No major audio/video synchronization errors.
- [ ] No black frames caused by rendering errors.
- [ ] Final video plays successfully.
- [ ] Output matches the requested dimensions and frame rate.

### Operational requirements

- [ ] Reproducible generation.
- [ ] Clear error messages.
- [ ] Resource-aware execution.
- [ ] Configurable output directories.
- [ ] No hardcoded API keys.
- [ ] No unlicensed assets.
- [ ] No silent model substitutions.

# 9. Engineering Rules for the Agent

The agent must operate as a senior Python engineer, multimedia engineer and AI infrastructure engineer.

Follow these rules:

1. Inspect the existing environment before installing dependencies.
2. Do not overwrite or delete unrelated files.
3. Do not modify existing projects without explicit approval.
4. Keep the Media Engine independent from CreatorOS initially.
5. Use modular code rather than a single large Python script.
6. Maintain requirements and version information.
7. Record model checkpoints and licences.
8. Never download enormous model weights without checking available storage.
9. Never run resource-intensive inference without checking available RAM.
10. Do not claim a model works without executing a test.
11. Do not report a successful video render without validating the actual output.
12. Keep logs for every generation and rendering operation.
13. Document all architectural decisions.
14. Ask for approval before purchasing GPU resources or using paid APIs.
15. Do not publish or upload generated content to social media during this prototype.

All external model downloads and installations must be reviewed for source integrity and licensing.

# 10. Development Milestones

**M0 — Environment Assessment**

Inspect hardware, software, available storage and model compatibility.

Deliverables:
- environment_report.md
- dependency_plan.md
- architecture.md

**M1 — Voice Generation**

Install and test Qwen3-TTS.

Generate a short sample using the Technical Presenter profile.

Deliverables:
- working voice generation module
- sample WAV
- benchmark report

**M2 — Visual and Subtitle Preparation**

Prepare visual assets and subtitle generation.

Deliverables:
- visual asset pipeline
- subtitle generation module
- sample scene timeline

**M3 — FFmpeg Integration**

Combine voice, images, motion graphics, subtitles and background music.

Deliverable:
- first complete 30-second MP4

**M4 — Quality Assurance**

Inspect audio, video, subtitle synchronization and rendering reliability.

Deliverables:
- QA report
- benchmark results
- corrected rendering pipeline

**M5 — Wan 2.2 Experiment**

Run a separate benchmark if suitable GPU resources are available.

Deliverables:
- sample generated scenes
- performance measurements
- integration recommendation

**M6 — CreatorOS Integration Readiness**

Prepare the Media Engine as an independent service.

Deliverables:
- documented Python interface
- API specification
- Docker configuration
- asset storage conventions
- integration guide

# 11. Future Integration with CreatorOS

The Media Engine should eventually expose a simple interface.

Example:

```python
result = media_engine.generate_video(
    project="dns-security-001",
    script="Your approved script",
    voice_profile="technical_presenter",
    visual_style="cinematic_educational",
    duration=30,
    output_format="mp4"
)
```

The returned result should contain:

```json
{
  "status": "completed",
  "video_path": "output/dns-security-001/final.mp4",
  "thumbnail_path": "output/dns-security-001/thumbnail.jpg",
  "duration": 30,
  "resolution": "1080x1920",
  "fps": 30,
  "metadata_path": "output/dns-security-001/render_metadata.json"
}
```

This interface is illustrative. Implement it with proper validation, asynchronous execution and structured errors.

CreatorOS will eventually call the Media Engine through an internal API or worker interface.

The Media Engine must not depend on the social publishing platform.

# 12. Final Instructions

Begin with M0 only.

Do not immediately start downloading models or generating videos.

First:

1. Inspect the machine.
2. Report available resources.
3. Verify Qwen3-TTS compatibility.
4. Check dependency requirements.
5. Estimate storage requirements.
6. Propose an installation strategy.
7. Present the execution plan.

Wait for approval before expensive or potentially disruptive operations.

After approval, execute one milestone at a time.

For every milestone, provide:

- What was implemented.
- Files created or modified.
- Commands executed.
- Test results.
- Performance measurements.
- Known issues.
- Next milestone.

**Definition of success:** A reproducible, independently functioning Media Engine capable of generating a complete, visually coherent, naturally narrated, properly synchronized 30-second vertical video without requiring a paid video-generation API.

The priority is reliability, quality, modularity and ownership—not the number of AI models installed.

---

**End of Technical Project Memo**

**Project motto:** Build the production engine first. Automate the creative workflow second. Scale the publishing platform third.
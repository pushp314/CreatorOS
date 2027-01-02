# CreatorOS Core Architecture (`docs/CREATOROS_CORE_ARCHITECTURE.md`)

**Status:** Foundation Implemented (`exp/voiceforge`, modular local Python — zero microservices, zero circular imports)  
**Alignment:** Maps directly to the founder's CreatorOS Studio architecture diagram.

---

## 1. System Layer Map

```mermaid
flowchart TD
    CIL["Creative Intelligence Layer (Future)"]
    subgraph Forges["Domain Subsystems (Forges)"]
        SF["StoryForge (Future)"]
        DF["DirectorForge (Future)"]
        ScF["SceneForge (Future)"]
        MF["MotionForge (Active: MF I-V)"]
        VF["VoiceForge (Active: VF-01..VF-10)"]
        SoF["SoundForge (Future)"]
    end
    subgraph Core["CreatorOS Core Runtime (creatoros/core/)"]
        CR["CharacterRegistry"]
        AR["AssetRegistry"]
        EB["EventBus"]
        TE["TimelineEngine"]
        RM["ResourceManager"]
        IF["Subsystem Protocols"]
    end
    subgraph Out["Output Forges"]
        RF["RenderForge (Future)"]
        LF["LearnForge (Future / Edu Composer)"]
    end
    FP["Final Production (Video · Audio · Subtitles · QA · Archive · codev2.gs)"]

    CIL --> Forges
    VF --> Core
    MF --> Core
    ScF -.-> Core
    SF -.-> Core
    DF -.-> Core
    SoF -.-> Core
    Core --> Out
    Out --> FP
```

---

## 2. Dependency Rules (Strictly Enforced)

1. **`creatoros/core/`** depends **only** on the Python standard library (`dataclasses`, `typing`, `hashlib`, `json`, `pathlib`, `threading`, `time`). Zero imports from `voiceforge`, `motionforge_*`, `torch`, `mlx`, or `cv2`.
2. **`creatoros/voiceforge/`** imports **`creatoros.core`** + lightweight stdlib/`numpy`/`soundfile` (heavy TTS runs inside existing isolated worker subprocesses `.venv-kokoro` / `.venv-qwen-tts`, preserving `DEC-002` RAM reclamation).
3. **MotionForge integration** happens through plain JSON/dataclass data payloads (`[{t, viseme, open, width, jaw}]`, `TimelineTrack`, `CoreEvent`) — zero circular imports between VoiceForge and MotionForge.
4. **No hardcoded Kavi/Mira logic** inside `creatoros/core/` — Kavi and Mira are loaded as declarative JSON/dataclass records.

---

## 3. Core Components (`creatoros/core/`)

| Module | Primary Types | Responsibility |
|---|---|---|
| `character_registry.py` | `CharacterSpec`, `CharacterRegistry` | Versioned registry storing `character_id`, `name`, `identity`, `appearance_refs`, `rig_ref`, `voice_profile_id`, `expression_config`, `animation_capabilities`, `asset_refs`, `license_info`. Persists cleanly to/from JSON. |
| `asset_registry.py` | `AssetRecord`, `AssetRegistry` | Content-addressed SHA-256 registry tracking audio, artwork, animation, models, scene assets, licenses, model versions, checksums, and dependencies (`find_by_sha256()` prevents duplicate regeneration). |
| `event_bus.py` | `CoreEvent`, `EventType`, `EventBus` | Deterministic in-process pub/sub with bounded ordered event log. Standard events: `DIALOGUE_STARTED`, `DIALOGUE_COMPLETED`, `SPEAKER_CHANGED`, `EMOTION_CHANGED`, `VISEME_UPDATED`, `EXPRESSION_CHANGED`, `AUDIO_COMPLETED`, `ANIMATION_COMPLETED`, `RENDER_STARTED`, `RENDER_COMPLETED`. |
| `timeline.py` | `TimelineClip`, `TimelineTrack`, `TimelineEngine` | Unified multi-track representation coordinating `dialogue`, `audio`, `visemes`, `expressions`, `gestures`, `scene_events`, and `subtitles`. Supports conflict checks, slice queries (`at(t_s)`), and JSON serialization. |
| `resource_manager.py` | `ExecutionProfile`, `ResourceManager` | Single-heavy-model mutual exclusion, macOS memory/free-RAM checks (`vm_stat` / `ECO_CAP` ceilings), model init/unload hooks, asset/result caching, cooperative `CancellationToken`, and progress callbacks. |
| `interfaces.py` | `VoiceForgeInterface`, `MotionForgeInterface`, `SceneForgeHook`, `StoryForgeHook`, `SoundForgeHook`, `RenderForgeHook`, `LearnForgeHook`, `DirectorForgeHook` | `typing.Protocol` contracts so VoiceForge and MotionForge integrate cleanly now while future Forges slot in without refactoring Core. |

---

## 4. Standardized VoiceForge → MotionForge Data Contract

VoiceForge outputs a **`VoiceProductionResult`** dictionary/JSON containing:
- `job_id`, `character_id`, `voice_profile_id`, `model_id`, `model_version`, `license`
- `raw_audio_path` (preserved untouched!), `mastered_audio_path`, `sample_rate`, `duration_s`
- `words` (`[{word, start, end}]`, DP script-aligned, 0 ASR typos)
- `viseme_track` (`{fps, visemes, openness, width, jaw_drop, metrics}`)
- `subtitles_srt_path`, `timeline_json_path`, `qa_metrics`, `resource_usage`

MotionForge consumes `viseme_track`, `words`, and `TimelineEngine` emotion/speaker events directly without knowing whether audio came from `Kokoro-82M`, `Qwen3-TTS-0.6B`, or a future backend.

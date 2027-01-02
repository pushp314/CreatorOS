"""VF-10: Unified VoiceForgeEngine implementing `creatoros.core.VoiceForgeInterface`.

Pipeline:
  Input dialogue turns
    -> CharacterRegistry lookup -> CharacterVoiceProfile (VF-02)
    -> PronunciationEngine (VF-03) -> ProsodyPreset chunks (VF-04) -> EmotionDirective (VF-05)
    -> Isolated TTS worker (Kokoro-82M or Qwen3-TTS-0.6B, AssetRegistry SHA-256 cached!)
    -> DialogueDirector turn-taking & overlap guard (VF-06)
    -> AudioEnhancer raw mix + mastered EBU R128 output (VF-07, raw kept untouched!)
    -> Alignment + 9-viseme coarticulated track + DP captions + SRT (VF-08)
    -> TimelineEngine updates + Core EventBus emission -> standardized VoiceProductionResult!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from creatoros.config import VoiceProfile
from creatoros.core.asset_registry import AssetRegistry
from creatoros.core.character_registry import CharacterRegistry, build_default_character_registry
from creatoros.core.event_bus import EventBus, EventType
from creatoros.core.resource_manager import CancellationToken, ResourceManager
from creatoros.core.timeline import TimelineClip, TimelineEngine
from creatoros.tts_client import synthesize_project_segments
from creatoros.voiceforge.alignment import (
    align_script_to_whisper_dp,
    build_viseme_track_cached,
    write_srt,
)
from creatoros.voiceforge.audio_enhance import (
    MasteringConfig,
    master_audio,
    mix_turns_to_raw_wav,
)
from creatoros.voiceforge.dialogue import DialogueDirector, DialogueTurnSpec
from creatoros.voiceforge.emotions import resolve_emotion_control
from creatoros.voiceforge.profiles import CharacterVoiceProfile, build_default_voice_profiles
from creatoros.voiceforge.pronunciation import PronunciationEngine
from creatoros.voiceforge.prosody import PROSODY_PRESETS


class VoiceForgeEngine:
    """Reusable local-first speech production subsystem plugged into CreatorOS Core."""

    def __init__(
        self,
        *,
        characters: Optional[CharacterRegistry] = None,
        voice_profiles: Optional[Dict[str, CharacterVoiceProfile]] = None,
        asset_registry: Optional[AssetRegistry] = None,
        event_bus: Optional[EventBus] = None,
        resource_manager: Optional[ResourceManager] = None,
        pronunciation: Optional[PronunciationEngine] = None,
        device: str = "mps",
    ) -> None:
        self.characters = characters or build_default_character_registry()
        self.voice_profiles = voice_profiles or build_default_voice_profiles()
        self.assets = asset_registry or AssetRegistry()
        self.event_bus = event_bus or EventBus()
        self.resources = resource_manager or ResourceManager("eco_4gb")
        self.pronunciation = pronunciation or PronunciationEngine()
        self.device = device

    def _resolve_profile(self, character_id: str, override_id: Optional[str] = None) -> CharacterVoiceProfile:
        if override_id:
            return self.voice_profiles[override_id]
        spec = self.characters.get(character_id)
        return self.voice_profiles[spec.voice_profile_id]

    def synthesize_dialogue(
        self,
        turns: List[Dict[str, Any]],
        out_dir: Path,
        *,
        scene_id: str,
        fps: int = 30,
        timeline: Optional[TimelineEngine] = None,
        bgm_path: Optional[Path] = None,
        mastering: Optional[MasteringConfig] = None,
        whisper_words_by_turn: Optional[Dict[str, List[dict]]] = None,
        tail_pad_s: float = 0.6,
        token: Optional[CancellationToken] = None,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """Execute full VoiceForge pipeline and return a standardized VoiceProductionResult dict."""
        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        tl = timeline or TimelineEngine(scene_id=scene_id, fps=fps)
        specs = [
            t if isinstance(t, DialogueTurnSpec) else DialogueTurnSpec(**t)
            for t in turns
        ]

        # Group by (provider, lang_code) so each isolated TTS worker loads AT MOST ONCE!
        grouped: Dict[tuple[str, str], List[tuple[DialogueTurnSpec, CharacterVoiceProfile, dict, str, str]]] = {}
        for sp in specs:
            if token:
                token.raise_if_cancelled()
            prof = self._resolve_profile(sp.character_id, sp.voice_profile_override)
            emo = resolve_emotion_control(prof.provider, sp.emotion)
            tts_text, display_text = self.pronunciation.prepare(
                sp.text, provider=prof.provider, extra_overrides=prof.pronunciation_overrides
            )
            grouped.setdefault((prof.provider, prof.lang_code), []).append((sp, prof, emo, tts_text, display_text))

        turn_wavs: Dict[str, Path] = {}
        durations: Dict[str, float] = {}
        tts_summaries: Dict[str, dict] = {}
        model_records: Dict[str, dict] = {}

        total_groups = max(1, len(grouped))
        for g_idx, ((provider, lang_code), items) in enumerate(grouped.items()):
            if progress_cb:
                progress_cb(f"Synthesizing {provider} ({len(items)} turns)", 0.1 + 0.5 * (g_idx / total_groups))
            first_prof = items[0][1]
            # Cooperative Eco-Cap check before spawning heavy worker subprocess
            mem = self.resources.check_memory(estimated_gb=1.8 if provider == "qwen3_tts" else 0.9)
            if not mem["ok"]:
                raise MemoryError(f"Eco-Cap refused {provider} TTS: {mem['reason']}")
            worker_out = out_dir / f"tts_{provider}_{lang_code}"
            segs = []
            for sp, prof, emo, tts_text, _ in items:
                preset = PROSODY_PRESETS.get(emo["prosody_preset"], PROSODY_PRESETS["conversational"])
                segs.append({
                    "id": sp.turn_id,
                    "voice_id": prof.voice_id,
                    "speaker": prof.voice_id,
                    "narration": tts_text,
                    "language": prof.language,
                    "instruct": emo["instruct"],
                    "speed": prof.speed if provider == "kokoro" else 1.0,
                    "pause_after": 0.0,  # DialogueDirector owns inter-turn pauses precisely!
                    "lead_in": 0.0,
                })
            vp = VoiceProfile(
                name=first_prof.profile_id,
                provider=provider,
                voice_id=first_prof.voice_id,
                speed=first_prof.speed,
                instruct="",
                lang_code=lang_code,
            )
            summary = synthesize_project_segments(segs, vp, worker_out, device=self.device)
            tts_summaries[f"{provider}:{lang_code}"] = summary
            for row in summary["segments"]:
                import soundfile as sf
                wp = Path(row["wav_path"])
                turn_wavs[row["id"]] = wp
                durations[row["id"]] = float(sf.info(str(wp)).duration)
                rec, _ = self.assets.register_file(
                    wp,
                    kind="audio",
                    license=summary.get("license", "Apache-2.0"),
                    model_id=summary.get("model"),
                    model_version=summary.get("model_version"),
                    tags=["voiceforge", scene_id, row["id"]],
                )
                model_records[row["id"]] = rec.to_dict()

        # VF-06: Schedule turns deterministically & enforce overlap guard
        char_voice_map = {sp.character_id: self._resolve_profile(sp.character_id, sp.voice_profile_override).profile_id for sp in specs}
        director = DialogueDirector(char_voice_map, event_bus=self.event_bus)
        scheduled = director.schedule_turns(specs, durations, lead_in_s=0.35)
        overlaps = director.detect_overlaps()

        # Populate TimelineEngine + align words per turn (clean DP script text!)
        mix_entries: List[dict] = []
        srt_cues: List[dict] = []
        unique_chars = sorted({s.character_id for s in scheduled})
        pan_map = {cid: (-0.16 if i % 2 == 0 else 0.16) for i, cid in enumerate(unique_chars)} if len(unique_chars) > 1 else {}

        for st in scheduled:
            wp = turn_wavs[st.turn_id]
            st.wav_path = str(wp)
            st.raw_wav_path = str(wp)
            asr_w = (whisper_words_by_turn or {}).get(st.turn_id, [])
            st.words = align_script_to_whisper_dp(st.text, asr_w, st.start_s, st.duration_s)
            tl.add_clip(TimelineClip(
                clip_id=f"dlg:{st.turn_id}",
                track="dialogue",
                start_s=st.start_s,
                end_s=st.end_s,
                character_id=st.character_id,
                label=st.text,
                payload={"emotion": st.emotion, "allow_overlap": st.allow_overlap, "voice_profile_id": st.voice_profile_id},
            ))
            tl.add_clip(TimelineClip(
                clip_id=f"aud:{st.turn_id}",
                track="audio",
                start_s=st.start_s,
                end_s=st.end_s,
                character_id=st.character_id,
                label=wp.name,
                payload={"wav_path": str(wp)},
            ))
            tl.add_clip(TimelineClip(
                clip_id=f"exp:{st.turn_id}",
                track="expressions",
                start_s=st.start_s,
                end_s=st.end_s,
                character_id=st.character_id,
                label=st.emotion,
                payload={"intensity": st.emotion_intensity},
            ))
            tl.add_clip(TimelineClip(
                clip_id=f"sub:{st.turn_id}",
                track="subtitles",
                start_s=st.start_s,
                end_s=st.end_s,
                character_id=st.character_id,
                label=st.text,
                payload={"words": st.words},
            ))
            mix_entries.append({"start_s": st.start_s, "wav_path": str(wp), "pan": pan_map.get(st.character_id, 0.0)})
            name = self.characters.get(st.character_id).name if self.characters.has(st.character_id) else st.character_id.title()
            srt_cues.append({"start_s": st.start_s, "end_s": st.end_s, "text": st.text, "words": st.words, "speaker_label": name})

        total_dur_s = round(max((t.end_s for t in scheduled), default=1.0) + tail_pad_s, 4)

        # VF-07: Raw unmastered WAV + mastered EBU R128 WAV (raw preserved untouched!)
        if progress_cb:
            progress_cb("Mixing & mastering audio", 0.72)
        raw_wav = out_dir / f"{scene_id}_raw.wav"
        mastered_wav = out_dir / f"{scene_id}_mastered.wav"
        mix_turns_to_raw_wav(mix_entries, total_dur_s, raw_wav)
        master_info = master_audio(raw_wav, mastered_wav, bgm_wav=bgm_path, config=mastering)

        # VF-08: Per-character viseme tracks (ONLY speak when it's that character's turn!)
        if progress_cb:
            progress_cb("Computing IPA viseme tracks", 0.88)
        n_frames = max(1, int(round(total_dur_s * fps)))
        viseme_tracks: Dict[str, dict] = {}
        for cid in unique_chars:
            char_words = [w for st in scheduled if st.character_id == cid for w in st.words]
            # Build character-isolated raw WAV so listener silence gates strictly to mouth_open==0!
            char_raw = out_dir / f"{scene_id}_{cid}_iso.wav"
            char_entries = [m for m, st in zip(mix_entries, scheduled) if st.character_id == cid]
            mix_turns_to_raw_wav(char_entries, total_dur_s, char_raw)
            vt = build_viseme_track_cached(char_words, char_raw, n_frames, fps)
            viseme_tracks[cid] = {
                "fps": fps,
                "visemes": vt["visemes"],
                "openness": [round(float(x), 4) for x in vt["openness"]],
                "width": [round(float(x), 4) for x in vt["width"]],
                "jaw_drop": [round(float(x), 4) for x in vt["jaw_drop"]],
                "metrics": vt["metrics"],
            }
            tl.add_clip(TimelineClip(
                clip_id=f"vis:{cid}",
                track="visemes",
                start_s=0.0,
                end_s=total_dur_s,
                character_id=cid,
                label="9-viseme espeak-ng IPA",
                payload=vt["metrics"],
            ))

        srt_path = write_srt(srt_cues, out_dir / f"{scene_id}.srt")
        tl_path = tl.save_json(out_dir / f"{scene_id}_timeline.json")
        self.event_bus.emit(
            EventType.AUDIO_COMPLETED,
            t_s=total_dur_s,
            source="voiceforge.pipeline",
            payload={"scene_id": scene_id, "mastered_audio": str(mastered_wav), "overlaps": len(overlaps)},
        )

        result = {
            "schema_version": "1.0",
            "scene_id": scene_id,
            "duration_s": total_dur_s,
            "fps": fps,
            "raw_audio_path": str(raw_wav),
            "mastered_audio_path": str(mastered_wav),
            "subtitles_srt_path": str(srt_path),
            "timeline_json_path": str(tl_path),
            "turns": [
                {
                    "turn_id": st.turn_id,
                    "character_id": st.character_id,
                    "start_s": st.start_s,
                    "duration_s": st.duration_s,
                    "end_s": st.end_s,
                    "text": st.text,
                    "emotion": st.emotion,
                    "emotion_intensity": st.emotion_intensity,
                    "listener_state": st.listener_state,
                    "listener_delay_s": st.listener_delay_s,
                    "voice_profile_id": st.voice_profile_id,
                    "words": st.words,
                }
                for st in scheduled
            ],
            "overlaps_detected": overlaps,
            "viseme_tracks": viseme_tracks,
            "mastering": master_info,
            "tts_summaries": tts_summaries,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        (out_dir / f"{scene_id}_voice_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if progress_cb:
            progress_cb("VoiceForge complete", 1.0)
        return result

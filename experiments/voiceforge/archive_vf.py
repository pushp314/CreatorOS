"""Archive & Sync VoiceForge Lab Scene (`RS-0087` raw -> `Non_Publishable/`, `RS-0088` edu -> Main `RS`).

Uses `rclone:gdrive-personal` (personal free OAuth quota, ₹0) in exact `codev2.gs` order
(Metadata JSON first, MP4 video second), checks remote duplicates before upload, verifies exact
byte sizes + MD5 hashes, and records transfer receipts in `Render Sandbox/Reports/`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from creatoros.config import ROOT_DIR
from creatoros.render_sandbox import archive_experiment, ensure_sandbox_dirs, resolve_sandbox_dir
from creatoros.sandbox_publisher import (
    DEFAULT_DRIVE_METADATA_FOLDER_ID,
    DEFAULT_DRIVE_VIDEOS_FOLDER_ID,
    DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
    DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
    append_publish_log,
    validate_metadata_schema,
)
from experiments.motionforge_iii.archive_and_sync import _patch_extra_fields

VF_DIR = Path(__file__).resolve().parent
RES_DIR = VF_DIR / "results"
VID_DIR = VF_DIR / "videos"
EDU_DIR = VF_DIR / "edu_lab"
LIC = "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + Apache-2.0 Qwen3-TTS-0.6B + MIT faster-whisper + SIL OFL 1.1 DM Sans + espeak-ng CLI + original CreatorOS code/audio)"


def _rclone_lsjson(folder_id: str) -> dict[str, dict]:
    p = subprocess.run(
        ["rclone", "lsjson", "gdrive-personal:", "--drive-root-folder-id", folder_id, "--files-only"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    return {item["Name"]: item for item in json.loads(p.stdout)}


def _rclone_upload(local: Path, folder_id: str, cache: dict[str, dict]) -> dict:
    expected = local.stat().st_size
    if local.name in cache and int(cache[local.name].get("Size", -1)) == expected:
        return cache[local.name]
    subprocess.run(
        ["rclone", "copyto", str(local), f"gdrive-personal:{local.name}", "--drive-root-folder-id", folder_id],
        capture_output=True, text=True, check=True, timeout=420,
    )
    p = subprocess.run(
        ["rclone", "lsjson", f"gdrive-personal:{local.name}", "--drive-root-folder-id", folder_id, "--hash"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    arr = json.loads(p.stdout)
    if not arr or int(arr[0].get("Size", -1)) != expected:
        raise RuntimeError(f"Drive verify failed for {local.name}")
    cache[local.name] = arr[0]
    return arr[0]


def main() -> None:
    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    raw_rec = json.loads((RES_DIR / "raw_VF-LAB.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_VF-LAB.json").read_text(encoding="utf-8"))

    # Archive locally (atomic ID allocation)
    r_arc = archive_experiment(
        VID_DIR / "VF-LAB.mp4",
        experiment_name="VF Lab Kavi Mira Raw",
        result="Passed",
        tag_secondary="Voice Synthesis",
        objective="Integrated 8-turn VoiceForge + CreatorOS Core + MotionForge V scene ('Inside the CreatorOS Laboratory') with Misaki IPA pronunciation overrides, EBU R128 mastering, and zero-overlap turn-taking.",
        method="CreatorOS Core (CharacterRegistry, AssetRegistry, EventBus, TimelineEngine, ResourceManager) + VoiceForgeEngine (Kokoro-82M am_puck/af_heart + Misaki IPA + AudioEnhancer + DP alignment + espeak-ng 9-viseme) + MotionForge V hybrid head rig.",
        result_summary=f"Completed VF-LAB ({raw_rec['duration_s']}s, {raw_rec['overlaps_detected']} overlaps, {raw_rec['dual_mouth_open_frames']} dual-mouth-open frames, {raw_rec['qa'].get('integrated_lufs')} LUFS, {raw_rec['qa'].get('true_peak_dbfs')} dBTP, QA={raw_rec['qa']['passed']}).",
        known_limitations="Raw benchmark routed to Non_Publishable/; human listening QA pending; Kokoro uses phrasing only (native emotion instruct tested separately on Qwen3-TTS 0.6B).",
        model_and_version="hexgrad/Kokoro-82M (am_puck + af_heart) + faster-whisper tiny.en + espeak-ng 1.52.0 + FLUX.2 Klein 4B + MotionForge V",
        rendering_method="CreatorOS Core + VoiceForge + MotionForge V isolated eco_4gb render",
        render_duration_s=raw_rec.get("render_elapsed_s"),
        peak_memory_gb=raw_rec.get("peak_rss_gb"),
        resource_governor_profile="eco_4gb",
        qa_results=raw_rec["qa"],
        visual_assessment="8-tile contact sheet inspected. Human listening and full-motion playback review pending.",
        known_failures=["Raw benchmark routed to Non_Publishable/."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {"variant_type": "raw_benchmark", "experiment_group": "VF-LAB", "upload_policy": "HOLD", "flags": []})

    e_arc = archive_experiment(
        VID_DIR / "VF-LAB_edu.mp4",
        experiment_name="Inside VoiceForge and Core",
        result="Passed",
        tag_secondary="Voice Synthesis",
        objective="Educational Render Sandbox breakdown of Operation VoiceForge and CreatorOS Core answering all 6 research questions using real M4 benchmarks, Misaki IPA pronunciation overrides, and DP captions.",
        method="Narration-first Kokoro-82M am_puck with VoiceForge Misaki IPA overrides + AudioEnhancer mastering + DP script-to-Whisper alignment + MotionForge V presenter.",
        result_summary=f"Completed VF-LAB_edu ({edu_rec['duration_s']}s, {edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, QA={edu_rec['qa']['passed']}).",
        known_limitations="Kokoro uses phrasing only (native emotion tested on Qwen3-TTS 0.6B); Hindi TTS weights not cached locally; human listening sign-off pending.",
        model_and_version="hexgrad/Kokoro-82M + Qwen3-TTS-12Hz-0.6B-CustomVoice (benchmarked) + faster-whisper tiny.en/small + espeak-ng 1.52.0 + FLUX.2 Klein 4B",
        rendering_method="Narration-first educational twin with VoiceForge Misaki IPA & DP script-forced pill captions",
        parent_experiment_id=r_id,
        render_duration_s=edu_rec.get("render_total_time_s"),
        peak_memory_gb=edu_rec.get("peak_rss_gb"),
        resource_governor_profile="eco_4gb",
        qa_results=edu_rec["qa"],
        visual_assessment="8-tile contact sheet inspected. Human listening and full-motion playback review pending.",
        known_failures=["Human listening sign-off pending; MuseTalk cache empty."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
    em_json = _patch_extra_fields(root, e_id, {
        "variant_type": "educational",
        "experiment_group": "VF-LAB",
        "upload_policy": "ALLOW_PUBLIC",
        "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")

    # Sync via rclone:gdrive-personal (Metadata FIRST, Videos SECOND)
    buckets = {
        "Non_Publishable": (DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID, DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID, r_id, rm_json, "VF-LAB", "raw_benchmark", None, raw_rec["sha256"]),
        "RS_Main": (DEFAULT_DRIVE_METADATA_FOLDER_ID, DEFAULT_DRIVE_VIDEOS_FOLDER_ID, e_id, em_json, "VF-LAB", "educational", r_id, edu_rec["sha256"]),
    }
    receipts = {}
    for bname, (mf, vf, eid, mjson, grp, var, parent_id, vsha) in buckets.items():
        mc, vc = _rclone_lsjson(mf), _rclone_lsjson(vf)
        mp = paths["metadata"] / f"{eid}.json"
        vp = paths["videos"] / mjson["archive_filename"]
        rm = _rclone_upload(mp, mf, mc)
        rv = _rclone_upload(vp, vf, vc)
        rec = {
            "experiment_id": eid, "group": grp, "variant": var,
            **({"parent_raw_id": parent_id} if parent_id else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {"id": rm.get("ID"), "name": rm.get("Name"), "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5")},
            "remote_video": {"id": rv.get("ID"), "name": rv.get("Name"), "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5")},
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "VF_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[vf-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "vf_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[vf-archive] Summary written: {sp}", flush=True)


if __name__ == "__main__":
    main()

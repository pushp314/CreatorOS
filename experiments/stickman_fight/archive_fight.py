"""Archive & Sync Stickman Fight (`RS-0095` raw -> `Non_Publishable/`, `RS-0096` edu -> `RS_Main`)."""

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

SF_DIR = Path(__file__).resolve().parent
RES_DIR = SF_DIR / "results"
VID_DIR = SF_DIR / "videos"
EDU_DIR = SF_DIR / "edu"
LIC = (
    "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + MIT faster-whisper "
    "+ SIL OFL 1.1 DM Sans + espeak-ng 1.52.0 external CLI + original CreatorOS 2-bone IK stickman fight & NumPy SFX)"
)


def _lsjson(folder_id: str) -> dict[str, dict]:
    p = subprocess.run(["rclone", "lsjson", "gdrive-personal:", "--drive-root-folder-id", folder_id, "--files-only"], capture_output=True, text=True, check=True, timeout=60)
    return {x["Name"]: x for x in json.loads(p.stdout)}


def _upload(local: Path, folder_id: str, cache: dict[str, dict]) -> dict:
    expected = local.stat().st_size
    if local.name in cache and int(cache[local.name].get("Size", -1)) == expected:
        return cache[local.name]
    subprocess.run(["rclone", "copyto", str(local), f"gdrive-personal:{local.name}", "--drive-root-folder-id", folder_id], capture_output=True, text=True, check=True, timeout=420)
    p = subprocess.run(["rclone", "lsjson", f"gdrive-personal:{local.name}", "--drive-root-folder-id", folder_id, "--hash"], capture_output=True, text=True, check=True, timeout=60)
    arr = json.loads(p.stdout)
    if not arr or int(arr[0].get("Size", -1)) != expected:
        raise RuntimeError(f"Drive verify failed: {local.name}")
    cache[local.name] = arr[0]
    return arr[0]


def main() -> None:
    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    raw_rec = json.loads((RES_DIR / "fight_qa.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_qa.json").read_text(encoding="utf-8"))

    r_arc = archive_experiment(
        VID_DIR / "STICKMAN-FIGHT-RAW.mp4",
        experiment_name="FLUX2 Stickman Fight 2-Bone IK",
        result="Prototype",
        tag_secondary="FLUX2",
        objective=(
            "Create a 15-second two-stickman anime fight scene (Kaze vs Kira) using local FLUX.2 Klein 4B "
            "arena and clash keyframe images paired with procedural 2-bone IK combat choreography, hit-stops, "
            "impact frames, slash smears, particles, and original frame-synced taiko/clash SFX."
        ),
        method=(
            "mflux-community/flux2-klein-4b-mflux-q4 (arena_bg.png + keyframe_clash.png, Apache-2.0, eco_4gb) "
            "+ solve_two_bone_ik stickman choreography + NumPy 142 BPM taiko/SFX + VideoToolbox H.264."
        ),
        result_summary=(
            f"Completed STICKMAN-FIGHT-RAW ({raw_rec['duration_s']}s, render={raw_rec['render_time_s']}s, "
            f"{raw_rec['qa'].get('integrated_lufs')} LUFS, {raw_rec['qa'].get('true_peak_dbfs')} dBTP, QA={raw_rec['qa']['passed']})."
        ),
        known_limitations=(
            "Hybrid image-gen + procedural 2-bone IK (no local video diffusion model cached offline); "
            "glowing silhouette stickmen rather than full hand-drawn anime anatomy; human playback QA pending."
        ),
        model_and_version="flux2-klein-4b-mflux-q4 + CreatorOS 2-bone IK stickman fight v1.0",
        rendering_method="Hybrid FLUX.2 keyframes + procedural 2-bone IK + VideoToolbox H.264",
        render_duration_s=raw_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=raw_rec["qa"],
        visual_assessment="12-tile contact sheet and FLUX.2 assets inspected; human full-motion QA pending.",
        known_failures=["Raw clip routed to Non_Publishable/ (HOLD); not AI video diffusion; human QA pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {"variant_type": "raw_benchmark", "experiment_group": "STICKMAN-FIGHT", "upload_policy": "HOLD", "flags": []})

    e_arc = archive_experiment(
        VID_DIR / "STICKMAN-FIGHT_edu.mp4",
        experiment_name="FLUX2 Keyframes Plus IK Fight Breakdown",
        result="Prototype",
        tag_secondary="FLUX2",
        objective=(
            "Separate 10-question educational explanation showing how two local FLUX.2 Klein 4B images "
            "combine with procedural 2-bone IK, hit-stop impact frames, and synthesized SFX to build a crisp "
            "15-second anime stickman fight locally on Apple M4 without a video diffusion model."
        ),
        method="Kokoro-82M am_puck + VoiceForge Misaki IPA + DP script-forced pill captions + warm BGRA2RGBA Kavi badge + live fight viewport.",
        result_summary=(
            f"Completed STICKMAN-FIGHT_edu ({edu_rec['duration_s']}s, render={edu_rec['render_time_s']}s, "
            f"{edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, QA={edu_rec['qa']['passed']})."
        ),
        known_limitations="Not AI video diffusion; human listening & full-motion playback review pending.",
        model_and_version="Kokoro-82M (am_puck) + flux2-klein-4b-mflux-q4 + faster-whisper tiny.en + espeak-ng 1.52.0",
        rendering_method="Narration-first 10-question educational twin with Misaki IPA & DP captions",
        parent_experiment_id=r_id,
        render_duration_s=edu_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=edu_rec["qa"],
        visual_assessment="8-tile contact sheet inspected; warm Kavi badge verified; human listening QA pending.",
        known_failures=["Human listening/playback review pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
    em_json = _patch_extra_fields(root, e_id, {
        "variant_type": "educational", "experiment_group": "STICKMAN-FIGHT",
        "upload_policy": "ALLOW_PUBLIC", "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")
    for eid, mj in ((r_id, rm_json), (e_id, em_json)):
        if "<" in (mj.get("youtube_title", "") + mj.get("description", "")) or ">" in (mj.get("youtube_title", "") + mj.get("description", "")):
            raise RuntimeError(f"Forbidden angle bracket in {eid}")

    buckets = {
        "Non_Publishable": (DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID, DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID, r_id, rm_json, "raw_benchmark", None, raw_rec["sha256"]),
        "RS_Main": (DEFAULT_DRIVE_METADATA_FOLDER_ID, DEFAULT_DRIVE_VIDEOS_FOLDER_ID, e_id, em_json, "educational", r_id, edu_rec["sha256"]),
    }
    receipts = {}
    for bname, (mf, vf, eid, mjson, var, pid, vsha) in buckets.items():
        mc, vc = _lsjson(mf), _lsjson(vf)
        rm = _upload(paths["metadata"] / f"{eid}.json", mf, mc)
        rv = _upload(paths["videos"] / mjson["archive_filename"], vf, vc)
        rec = {
            "experiment_id": eid, "group": "STICKMAN-FIGHT", "variant": var,
            **({"parent_raw_id": pid} if pid else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {"id": rm.get("ID"), "name": rm.get("Name"), "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5")},
            "remote_video": {"id": rv.get("ID"), "name": rv.get("Name"), "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5")},
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "STICKMAN_FIGHT_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[fight-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "stickman_fight_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

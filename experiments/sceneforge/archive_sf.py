"""Archive & Sync SceneForge (`RS-0089` raw -> `Non_Publishable/`, `RS-0090` edu -> `RS_Main`)."""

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
EDU_DIR = SF_DIR / "edu_lab"
LIC = "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + MIT faster-whisper + SIL OFL 1.1 DM Sans + espeak-ng 1.52.0 + original CreatorOS procedural scenes/code/audio)"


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
    raw_rec = json.loads((RES_DIR / "raw_SF-LAB.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_SF-LAB.json").read_text(encoding="utf-8"))

    r_arc = archive_experiment(
        VID_DIR / "SF-LAB.mp4",
        experiment_name="SF Lab Environments Raw",
        result="Passed",
        tag_secondary="Scene Composition",
        objective="Engineering test of SceneForge: 3 reusable environments (rooftop, lab, rainy alley), 7 lighting presets with directional contact shadows, unified wind/weather field, SHA-256 layer caching, and spatial continuity fault detection.",
        method="creatoros/sceneforge/ implementing creatoros.core.SceneForgeHook with grounded Kavi and zero-halo Mira sprites, VideoToolbox H.264, and VoiceForge AudioEnhancer.",
        result_summary=f"Completed SF-LAB ({raw_rec['duration_s']}s, render={raw_rec['render_time_s']}s, {raw_rec['cache_hits']} cache hits / {raw_rec['cache_misses']} misses, {raw_rec['qa'].get('integrated_lufs')} LUFS, {raw_rec['qa'].get('true_peak_dbfs')} dBTP, QA={raw_rec['qa']['passed']}).",
        known_limitations="Raw benchmark routed to Non_Publishable/; procedural facades simpler than matte paintings; human playback review pending.",
        model_and_version="flux2-klein-4b-mflux-q4 (rooftop/characters) + pure Python/NumPy/OpenCV SceneForge v1.0",
        rendering_method="SceneForge multi-plane parallax + VideoToolbox H.264",
        render_duration_s=raw_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=raw_rec["qa"],
        visual_assessment="8-tile contact sheet inspected; human full-playback QA pending.",
        known_failures=["Raw engineering clip routed to Non_Publishable/."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {"variant_type": "raw_benchmark", "experiment_group": "SF-LAB", "upload_policy": "HOLD", "flags": []})

    e_arc = archive_experiment(
        VID_DIR / "SF-LAB_edu.mp4",
        experiment_name="How Reusable Scenes Work",
        result="Passed",
        tag_secondary="Scene Composition",
        objective="Educational 10-question Render Sandbox explanation of SceneForge (reusable environments, parallax, directional lighting, unified wind/weather, SHA-256 caching, spatial continuity) presented by Kavi.",
        method="Kokoro-82M am_puck + VoiceForge Misaki IPA overrides + DP script-forced pill captions + warm BGRA2RGBA Kavi badge + live SF-LAB viewport.",
        result_summary=f"Completed SF-LAB_edu ({edu_rec['duration_s']}s, render={edu_rec['render_time_s']}s, {edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, QA={edu_rec['qa']['passed']}).",
        known_limitations="Procedural lab/alley facades are simpler than painted matte art; human listening & full playback review pending.",
        model_and_version="Kokoro-82M (am_puck) + FLUX.2 Klein 4B + faster-whisper tiny.en + espeak-ng 1.52.0 + SceneForge v1.0",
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
        "variant_type": "educational",
        "experiment_group": "SF-LAB",
        "upload_policy": "ALLOW_PUBLIC",
        "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")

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
            "experiment_id": eid, "group": "SF-LAB", "variant": var,
            **({"parent_raw_id": pid} if pid else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {"id": rm.get("ID"), "name": rm.get("Name"), "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5")},
            "remote_video": {"id": rv.get("ID"), "name": rv.get("Name"), "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5")},
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "SF_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[sf-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "sf_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[sf-archive] Summary: {sp}", flush=True)


if __name__ == "__main__":
    main()

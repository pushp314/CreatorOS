"""Archive & Sync ContinuityForge I (`RS-0097` raw -> `Non_Publishable/`, `RS-0098` edu -> `RS_Main`).

Strictly excludes Ash & Thunder / WitLap IP from Render Sandbox metadata and videos.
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

CF_DIR = Path(__file__).resolve().parent
RES_DIR = CF_DIR / "results"
VID_DIR = CF_DIR / "videos"
EDU_DIR = CF_DIR / "edu"
LIC = (
    "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M incl. hm_omega/hf_alpha Hindi voices "
    "+ MIT faster-whisper + SIL OFL 1.1 DM Sans + espeak-ng 1.52.0 external CLI + original CreatorOS ContinuityForge modules)"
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
    bench = json.loads((RES_DIR / "cf_benchmarks.json").read_text(encoding="utf-8"))
    raw_rec = json.loads((RES_DIR / "raw_qa.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_qa.json").read_text(encoding="utf-8"))
    sb, sa = bench["seam_before_lab"], bench["seam_after_lab"]

    r_arc = archive_experiment(
        VID_DIR / "CF-RAW.mp4",
        experiment_name="ContinuityForge Multi-Model Pipeline",
        result="Prototype",
        tag_secondary="Video Continuity",
        objective=(
            "Demonstrate CreatorOS ContinuityForge I local pipeline: tail-frame extraction, scene-cut "
            "detection, FLUX.2 Klein 4B Edit continuation keyframe, Reinhard LAB color matching, "
            "character-aware 16:9 to 9:16 reframing, EBU R128 loudness normalization, and native Kokoro-82M "
            "Hindi voice-lock continuity (hm_omega and hf_alpha, Apache-2.0)."
        ),
        method=(
            "OpenCV tail/keyframe/saliency extraction + flux2-klein-4b-mflux-q4 edit (eco_4gb) + "
            "ProceduralParallaxAdapter + Reinhard LAB strength=0.85 + VideoToolbox H.264 + Kokoro-82M "
            "Hindi voices (1.05 MB total)."
        ),
        result_summary=(
            f"Completed CF-RAW ({raw_rec['duration_s']}s, render={raw_rec['render_time_s']}s, "
            f"LAB dE {sb['lab_mean_delta_e']} to {sa['lab_mean_delta_e']}, luma delta {sb['luma_delta']} to "
            f"{sa['luma_delta']}, QA={raw_rec['qa']['passed']})."
        ),
        known_limitations=(
            "FastMetal-1.3B-QAD (13.40 GB, T2V-only on MLX) held awaiting founder approval; no external "
            "neural video continuation run; human playback and Hindi prosody listening QA pending."
        ),
        model_and_version="flux2-klein-4b-mflux-q4 + Kokoro-82M (hm_omega, hf_alpha) + CreatorOS ContinuityForge v1.0",
        rendering_method="Hybrid keyframe edit + procedural parallax + LAB color match + VideoToolbox H.264",
        render_duration_s=raw_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=raw_rec["qa"],
        visual_assessment="12-tile contact sheet inspected; human full-motion & Hindi audio QA pending.",
        known_failures=["Raw benchmark routed to Non_Publishable/ (HOLD); neural I2V not run; human QA pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {"variant_type": "raw_benchmark", "experiment_group": "CONTINUITYFORGE-I", "upload_policy": "HOLD", "flags": []})

    e_arc = archive_experiment(
        VID_DIR / "CF_edu.mp4",
        experiment_name="Multi-Model Video Continuity Breakdown",
        result="Prototype",
        tag_secondary="Video Continuity",
        objective=(
            "Separate 10-question educational explanation of ContinuityForge I: why stitching clips from "
            "different AI tools fails, verified Apple M4 16 GB video model sizes and licenses (FastMetal, "
            "LTX-2.3, Wan2.1), how Reinhard LAB matching and saliency reframing work, and native Apache-2.0 "
            "Hindi voice locking in Kokoro-82M."
        ),
        method="Kokoro-82M am_puck + VoiceForge Misaki IPA + DP script-forced pill captions + Kavi badge + live raw demo viewport.",
        result_summary=(
            f"Completed CF_edu ({edu_rec['duration_s']}s, render={edu_rec['render_time_s']}s, "
            f"{edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, QA={edu_rec['qa']['passed']})."
        ),
        known_limitations="Neural video diffusion benchmarks await founder approval for 13.40 GB download; human QA pending.",
        model_and_version="Kokoro-82M (am_puck) + flux2-klein-4b-mflux-q4 + faster-whisper tiny.en + espeak-ng 1.52.0",
        rendering_method="Narration-first 10-question educational twin with Misaki IPA & DP captions",
        parent_experiment_id=r_id,
        render_duration_s=edu_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=edu_rec["qa"],
        visual_assessment="8-tile contact sheet inspected; human listening QA pending.",
        known_failures=["Human listening/playback review pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
    em_json = _patch_extra_fields(root, e_id, {
        "variant_type": "educational", "experiment_group": "CONTINUITYFORGE-I",
        "upload_policy": "ALLOW_PUBLIC", "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")
    for eid, mj in ((r_id, rm_json), (e_id, em_json)):
        txt = mj.get("youtube_title", "") + mj.get("description", "")
        if "<" in txt or ">" in txt:
            raise RuntimeError(f"Forbidden angle bracket in {eid}")
        if "ash & thunder" in txt.lower() or "ash and thunder" in txt.lower() or "witlap" in txt.lower():
            raise RuntimeError(f"Forbidden brand leak in {eid}")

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
            "experiment_id": eid, "group": "CONTINUITYFORGE-I", "variant": var,
            **({"parent_raw_id": pid} if pid else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {"id": rm.get("ID"), "name": rm.get("Name"), "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5")},
            "remote_video": {"id": rv.get("ID"), "name": rv.get("Name"), "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5")},
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "CONTINUITYFORGE_I_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[cf-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "continuityforge_i_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

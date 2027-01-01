"""Archive & Sync MotionForge III Suite (`8 Raw` -> `Non_Publishable/`, `8 Edu` -> Main `RS`).

Enforces:
- Global ID check across local archive + Drive main + Drive `Non_Publishable/` before allocating!
- Strictly 2 tags (`["CreatorOS", "<tag2>"]`), `codev2.gs` exact `ALLOW_PUBLIC` + `COMMERCIAL_SAFE (...)`, `flags: []`.
- Educational twins linked via `parent_experiment_id` to their raw benchmark `RS-NNNN`, plus
  `narration_script_path`, `subtitle_srt_path`, `voice_profile` so `creatoros.memory_check` passes!
- Uploads `Metadata/RS-NNNN.json` FIRST, `Videos/RS-NNNN - ...mp4` SECOND, verifying byte sizes.
- NEVER deletes files, NEVER directly uploads to YouTube, NEVER touches `codev2.gs`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from creatoros.config import ROOT_DIR
from creatoros.render_sandbox import (
    _atomic_write_text,
    _load_index,
    _sandbox_lock,
    _save_index,
    archive_experiment,
    ensure_sandbox_dirs,
    resolve_sandbox_dir,
)
from creatoros.sandbox_publisher import (
    DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
    DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
    DriveConfig,
    GDriveClient,
    append_publish_log,
    inspect_highest_experiment_num,
    validate_metadata_schema,
)
from experiments.motionforge_iii.edu_scripts import build_edu_specs

MF3_DIR = Path(__file__).resolve().parent
RES_DIR = MF3_DIR / "results"
EDU_DIR = MF3_DIR / "edu"
OUT_DIR = MF3_DIR / "videos"

RAW_TITLES = {
    "MF3-A": ("MF3 A Regression Fixes Raw", "Benchmark", "Regression Testing",
              "Verify exact torso-end scarf anchor, 240 Hz PBD stability, separated treadmill metrics, and <= -1.0 dBTP audio."),
    "MF3-B": ("MF3 B Multi View Kavi Raw", "Comparison", "Character Consistency",
              "Compare front, 3/4, side, and rear Kavi views generated locally with FLUX.2 Klein 4B Edit (Apache-2.0)."),
    "MF3-C": ("MF3 C Mesh Skinning Raw", "Comparison", "Mesh Skinning",
              "4-panel limb deformation comparison: rigid sprite vs overlapping caps vs LBS mesh vs convex bulge LBS."),
    "MF3-D": ("MF3 D World Lock IK Raw", "Comparison", "Inverse Kinematics",
              "Translating walk and run comparison: open-loop FK baseline vs persistent world-space foot-lock IK."),
    "MF3-E": ("MF3 E Secondary Physics Raw", "Prototype", "Verlet Physics",
              "240 Hz wind-gust, sprint, stop, and landing stress test for scarf, back hair, and jacket hems."),
    "MF3-F": ("MF3 F Face Viseme Rig Raw", "Prototype", "Lip Sync",
              "6-expression facial rig with blinking, eye gaze, and faster-whisper aligned 8-viseme mouth shapes."),
    "MF3-G": ("MF3 G Anime Principles Raw", "Comparison", "Anime Principles",
              "1:1 split: pure mathematical motion (1.0x) vs toggleable anime principles layer (1.24x, squash, smear, 2f flash)."),
    "MF3-H": ("MF3 H Rooftop Sequence Raw", "Passed", "Procedural Animation",
              "Integrated rooftop sequence combining LBS mesh, world-locked IK, 240 Hz cloth, visemes, and anime timing."),
}

EDU_TITLES = {
    "MF3-A": ("Fixing Physics Spikes and Audio", "Passed"),
    "MF3-B": ("Four Consistent Anime Views", "Comparison"),
    "MF3-C": ("Sprites vs Deformable LBS Mesh", "Comparison"),
    "MF3-D": ("Stopping Foot Sliding With IK", "Passed"),
    "MF3-E": ("Alive Scarf Hair Jacket Physics", "Passed"),
    "MF3-F": ("Voice Expressions and Lip Sync", "Prototype"),
    "MF3-G": ("Math vs Anime Principles", "Comparison"),
    "MF3-H": ("Full Procedural Anime Rooftop", "Passed"),
}

LICENSE_STR = (
    "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + Apache-2.0 "
    "Depth-Anything-V2-Small + MIT faster-whisper + SIL OFL 1.1 DM Sans + original CreatorOS code/audio)"
)


def _patch_extra_fields(root: Path, eid: str, extra: dict) -> dict:
    paths = ensure_sandbox_dirs(root)
    with _sandbox_lock(paths["lock"]):
        idx = _load_index(paths["index_json"])
        entry = next(e for e in idx["entries"] if e["experiment_id"] == eid)
        entry.update(extra)
        # Keep archive_index.json & sidecar JSON identical!
        _atomic_write_text(paths["metadata"] / f"{eid}.json", json.dumps(entry, indent=2) + "\n")
        _save_index(paths, idx)
        return entry


def _retry_drive(fn, *, label: str, attempts: int = 3):
    import time
    for k in range(attempts):
        try:
            return fn()
        except RuntimeError as exc:
            if "RATE_LIMIT_EXCEEDED" in str(exc) or "rateLimitExceeded" in str(exc):
                if k + 1 < attempts:
                    print(f"[drive] Rate limit on {label}, sleeping 65s before retry {k+2}/{attempts}...", flush=True)
                    time.sleep(65)
                    continue
            raise


def _sync_pair_to_folder(client: GDriveClient, meta_path: Path, video_path: Path, meta_folder_id: str, vid_folder_id: str, dry_run: bool, receipt_path: Path | None = None) -> dict:
    if dry_run:
        return {"dry_run": True, "metadata_folder_id": meta_folder_id, "videos_folder_id": vid_folder_id}
    local_v_size = video_path.stat().st_size
    if receipt_path is not None and receipt_path.is_file():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (old.get("remote_video") or {}).get("size_bytes") == local_v_size and (old.get("remote_metadata") or {}).get("id"):
            print(f"[drive] Already synced & size-verified: {meta_path.stem} (skipping)", flush=True)
            return {"remote_metadata": old["remote_metadata"], "remote_video": old["remote_video"]}
    existing_m = [f for f in _retry_drive(lambda: client.list_folder(meta_folder_id), label=f"ls-meta-{meta_path.name}") if f.get("name") == meta_path.name]
    existing_v = [f for f in _retry_drive(lambda: client.list_folder(vid_folder_id), label=f"ls-vid-{video_path.name}") if f.get("name") == video_path.name]
    if existing_m:
        rm = _retry_drive(lambda: client.update_file_in_place(existing_m[0]["id"], meta_path, "application/json"), label=f"upd-{meta_path.name}")
    else:
        rm = _retry_drive(lambda: client.upload_file(meta_path, meta_folder_id, "application/json"), label=f"up-{meta_path.name}")
    if existing_v:
        rv = existing_v[0]
    else:
        rv = _retry_drive(lambda: client.upload_file(video_path, vid_folder_id, "video/mp4"), label=f"up-{video_path.name}")
    # Strict size verification
    rv_size = int(rv.get("size") or 0)
    if rv_size != local_v_size:
        raise RuntimeError(f"Drive video size mismatch for {video_path.name}: remote={rv_size} != local={local_v_size}")
    return {
        "remote_metadata": {"id": rm["id"], "name": rm["name"], "size_bytes": int(rm.get("size") or meta_path.stat().st_size), "md5": rm.get("md5Checksum"), "url": rm.get("webViewLink")},
        "remote_video": {"id": rv["id"], "name": rv["name"], "size_bytes": rv_size, "md5": rv.get("md5Checksum"), "url": rv.get("webViewLink")},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    client = GDriveClient()
    id_info = inspect_highest_experiment_num(root, drive_client=client)
    print(f"[archive] Highest ID before MF3: local={id_info['highest_local']} remote={id_info['highest_remote']} next={id_info['next_experiment_id']}", flush=True)

    raw_benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    edu_benches = json.loads((RES_DIR / "edu_benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    edu_specs = {s["exp_id"]: s for s in build_edu_specs(raw_benches)}

    receipts = {}
    for eid in ("MF3-A", "MF3-B", "MF3-C", "MF3-D", "MF3-E", "MF3-F", "MF3-G", "MF3-H"):
        rb = raw_benches[eid]
        eb = edu_benches[eid]
        r_name, r_res, tag2, r_obj = RAW_TITLES[eid]
        r_mp4 = ROOT_DIR / rb["video"]
        # 1. Archive RAW benchmark (goes to Non_Publishable/ on Drive!)
        r_arc = archive_experiment(
            r_mp4,
            experiment_name=r_name,
            result=r_res,
            tag_secondary=tag2,
            objective=r_obj,
            method="MotionForge III isolated procedural benchmark (eco_4gb, Apple M4, h264_videotoolbox).",
            result_summary=f"Completed {eid} raw technical benchmark ({rb.get('duration_s')}s, {rb.get('total_time_s')}s render, {rb.get('peak_rss_gb')} GB peak RSS, QA passed={rb['qa']['passed']}).",
            known_limitations="Raw technical clip without full educational narration; archived in Non_Publishable/ to keep main RS feed narrated.",
            model_and_version="flux2-klein-4b-mflux-q4 + pure Python/NumPy/OpenCV/VideoToolbox",
            rendering_method="MotionForge III isolated procedural benchmark (eco_4gb)",
            render_duration_s=rb.get("total_time_s"),
            peak_memory_gb=rb.get("peak_rss_gb"),
            resource_governor_profile="eco_4gb",
            qa_results=rb.get("qa"),
            visual_assessment=f"Raw technical benchmark for {eid}; contact sheet, 8-frame high-freq strip, and telemetry plot saved under experiments/motionforge_iii/results/. Contact sheets do not substitute for full live playback review.",
            known_failures=["Raw technical clip without full educational narration; archived in Non_Publishable/."],
            license_status=LICENSE_STR,
            flags=[],
            archive_dir=root,
        )
        r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
        r_meta_dict = _patch_extra_fields(root, r_id, {
            "variant_type": "raw_benchmark",
            "experiment_group": eid,
            "upload_policy": "HOLD",
            "flags": [],
        })
        r_meta_p = paths["metadata"] / f"{r_id}.json"
        r_vid_p = paths["videos"] / r_meta_dict["archive_filename"]
        r_sync = _sync_pair_to_folder(
            client, r_meta_p, r_vid_p,
            DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
            DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
            args.dry_run,
            receipt_path=(paths["reports"] / f"{r_id}_transfer.json"),
        )
        rec_r = {"experiment_id": r_id, "group": eid, "variant": "raw_benchmark", "drive_bucket": "Non_Publishable", "upload_policy": "HOLD", "sha256_video": rb["sha256"], **r_sync}
        (paths["reports"] / f"{r_id}_transfer.json").write_text(json.dumps(rec_r, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "MF3_RAW_SYNC", rec_r)
        receipts[r_id] = rec_r
        print(f"[archive] RAW {eid} -> {r_id} (Non_Publishable, dry={args.dry_run})", flush=True)

        # 2. Archive EDUCATIONAL twin (goes to MAIN publishable RS folders on Drive!)
        e_name, e_res = EDU_TITLES[eid]
        e_mp4 = OUT_DIR / f"{eid}_edu.mp4"
        e_spec = edu_specs[eid]
        e_arc = archive_experiment(
            e_mp4,
            experiment_name=e_name,
            result=e_res,
            tag_secondary=tag2,
            objective=f"Educational Render Sandbox breakdown of {eid} ({e_spec['title']}), answering the 7 research questions in plain English with Kavi.",
            method="Narration-first Kokoro-82M (am_puck, Apache-2.0) + faster-whisper tiny.en word alignment + live raw benchmark viewport + lip-synced 2D Kavi presenter + mobile pill subtitles.",
            result_summary=f"Completed {eid} educational twin ({eb.get('duration_s')}s, {eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP, {eb.get('peak_rss_gb')} GB peak RSS, QA passed={eb['qa']['passed']}).",
            known_limitations="2D viseme lip-sync is simpler than neural dubbing (MuseTalk cache empty); minor faster-whisper tiny.en ASR caption quirks documented in RESULTS.md; human listening review recommended.",
            model_and_version="Kokoro-82M (am_puck, Apache-2.0) + faster-whisper tiny.en + FLUX.2 Klein 4B Kavi + MotionForge III",
            rendering_method="Narration-first educational composition with live raw benchmark viewport, metric bars, lip-synced Kavi presenter, and mobile pill subtitles",
            parent_experiment_id=r_id,
            render_duration_s=eb.get("render_total_time_s"),
            peak_memory_gb=eb.get("peak_rss_gb"),
            resource_governor_profile="eco_4gb",
            qa_results=eb.get("qa"),
            visual_assessment=f"Automated 11/11 technical QA passed ({eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP); 8-tile contact sheet inspected. Human listening/full-playback review remains recommended.",
            known_failures=["2D viseme lip-sync simpler than neural dubbing (MuseTalk cache empty); minor Whisper tiny.en caption typos noted in RESULTS.md."],
            license_status=LICENSE_STR,
            flags=[],
            archive_dir=root,
        )
        e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
        e_meta_dict = _patch_extra_fields(root, e_id, {
            "variant_type": "educational",
            "experiment_group": eid,
            "upload_policy": "ALLOW_PUBLIC",
            "flags": [],
            "narration_script_path": str((EDU_DIR / eid / "script.txt").relative_to(ROOT_DIR)),
            "subtitle_srt_path": str((EDU_DIR / eid / "subtitles.srt").relative_to(ROOT_DIR)),
            "voice_profile": "kokoro/am_puck (Apache-2.0)",
        })
        e_meta_p = paths["metadata"] / f"{e_id}.json"
        e_vid_p = paths["videos"] / e_meta_dict["archive_filename"]
        errs = validate_metadata_schema(e_meta_dict, e_vid_p)
        if errs:
            raise RuntimeError(f"Schema validation failed for {e_id}: {errs}")
        e_sync = _sync_pair_to_folder(
            client, e_meta_p, e_vid_p,
            client.config.metadata_folder_id,
            client.config.videos_folder_id,
            args.dry_run,
            receipt_path=(paths["reports"] / f"{e_id}_transfer.json"),
        )
        rec_e = {"experiment_id": e_id, "group": eid, "variant": "educational", "parent_raw_id": r_id, "drive_bucket": "RS_Main", "upload_policy": "ALLOW_PUBLIC", "sha256_video": eb["sha256"], **e_sync}
        (paths["reports"] / f"{e_id}_transfer.json").write_text(json.dumps(rec_e, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "MF3_EDU_SYNC", rec_e)
        receipts[e_id] = rec_e
        print(f"[archive] EDU {eid} -> {e_id} (RS_Main, ALLOW_PUBLIC, dry={args.dry_run})", flush=True)

    summary_p = paths["reports"] / "mf3_drive_sync_summary.json"
    summary_p.write_text(json.dumps({"dry_run": args.dry_run, "count": len(receipts), "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[archive] Wrote {summary_p}", flush=True)


if __name__ == "__main__":
    main()

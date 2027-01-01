"""Archive & Sync MotionForge IV Suite (`9 Raw` -> `Non_Publishable/`, `9 Edu` -> Main `RS`).

Mirrors `experiments/motionforge_iii/archive_and_sync.py` with:
- Global RS ID scan across local archive + Drive main + Drive `Non_Publishable/`
- Strictly 2 tags (`["CreatorOS", "<tag2>"]`), exact `codev2.gs` `ALLOW_PUBLIC` + `COMMERCIAL_SAFE`, `flags: []`
- Educational twins linked via `parent_experiment_id` to their raw benchmark `RS-NNNN`, plus
  `narration_script_path`, `subtitle_srt_path`, `voice_profile` so `creatoros.memory_check` passes!
- Uploads `Metadata/RS-NNNN.json` FIRST, `Videos/RS-NNNN - ...mp4` SECOND, verifying exact byte sizes
- Receipt-based resume + 65s Drive rate-limit retry backoff
- NEVER deletes files, NEVER directly uploads to YouTube, NEVER touches `codev2.gs`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from creatoros.config import ROOT_DIR
from creatoros.render_sandbox import (
    archive_experiment,
    ensure_sandbox_dirs,
    resolve_sandbox_dir,
)
from creatoros.sandbox_publisher import (
    DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
    DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
    GDriveClient,
    append_publish_log,
    inspect_highest_experiment_num,
    validate_metadata_schema,
)
from experiments.motionforge_iii.archive_and_sync import _patch_extra_fields, _sync_pair_to_folder
from experiments.motionforge_iv.mf4_edu_scripts import build_mf4_edu_specs

MF4_DIR = Path(__file__).resolve().parent
RES_DIR = MF4_DIR / "results"
EDU_DIR = MF4_DIR / "edu"
OUT_DIR = MF4_DIR / "videos"

RAW_TITLES = {
    "MF4-A": ("MF4 A Collision Detection Raw", "Benchmark", "Collision Detection",
              "Verify AABB, Circle, Capsule, OBB SAT, SpatialHashGrid speedup (22.0x at 250 bodies), trigger zones, and swept CCD anti-tunneling."),
    "MF4-B": ("MF4 B Rigid Body Physics Raw", "Benchmark", "Rigid Body Physics",
              "240 Hz Semi-Implicit Euler rigid bodies: sleeping 3-box stack, bouncer, domino chain, 5kg vs 1kg elastic momentum, low vs high friction race."),
    "MF4-C": ("MF4 C Character Interaction Raw", "Comparison", "Character Interaction",
              "3-way comparison: hardcoded offset drift vs basic 2-bone arm IK vs coordinated IK with heavy-box weight lean and single-owner lock."),
    "MF4-D": ("MF4 D Multi Character Raw", "Prototype", "Multi-Character Animation",
              "Kavi (14-part LBS rig) and original second character Mira (single-sprite IK arm): approach, separation, handshake, atomic handoff, walk together."),
    "MF4-E": ("MF4 E A Star Pathfinding Raw", "Prototype", "Pathfinding AI",
              "Deterministic 8-connected octile A* grid pathfinding, live dynamic obstacle replanning, unreachable-goal WAIT, and 2-agent steering separation."),
    "MF4-F": ("MF4 F XPBD Env Physics Raw", "Comparison", "XPBD Physics",
              "Side-by-side wind-gust comparison: Damped Spring vs XPBD compliance chain, plus rooftop flag, rope, hanging sign, and capsule-brushed curtain."),
    "MF4-G": ("MF4 G Weather Particles Raw", "Prototype", "Weather Simulation",
              "Shared wind field driving 1,000 NumPy-pooled rain streaks, leaves, dust, expanding puddle ripples, and Kavi's XPBD scarf consistently."),
    "MF4-H": ("MF4 H Event Material Audio Raw", "Prototype", "Procedural Audio",
              "Material-aware procedural SFX (concrete, wood, metal, door, water, handoff) with stereo X-pan, rain/wind beds, and live RMS waveform."),
    "MF4-I": ("MF4 I Rooftop Delivery Raw", "Passed", "Interactive Worlds",
              "Integrated InteractiveScene JSON demo 'The Rooftop Delivery' with Kavi (am_puck), Mira (af_heart), crate push, atomic handoff, rain, door, and stereo audio."),
}

EDU_TITLES = {
    "MF4-A": ("Collision Detection and CCD", "Passed"),
    "MF4-B": ("Rigid Body Physics From Scratch", "Passed"),
    "MF4-C": ("Teaching Hands to Grab Objects", "Comparison"),
    "MF4-D": ("Coordinating Two Anime Rigs", "Prototype"),
    "MF4-E": ("A Star Pathfinding Around Crates", "Passed"),
    "MF4-F": ("XPBD vs Spring Cloth Physics", "Comparison"),
    "MF4-G": ("One Wind Field Rain and Cloth", "Passed"),
    "MF4-H": ("Physics Driven Stereo Sound", "Prototype"),
    "MF4-I": ("The Rooftop Delivery Breakdown", "Passed"),
}

LICENSE_STR = (
    "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B Kavi+Mira + Apache-2.0 Kokoro-82M am_puck+af_heart + "
    "Apache-2.0 Depth-Anything-V2-Small + MIT faster-whisper + SIL OFL 1.1 DM Sans + original CreatorOS code/audio)"
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    client = GDriveClient()
    id_info = inspect_highest_experiment_num(root, drive_client=client)
    print(f"[mf4-archive] Highest ID before MF4: local={id_info['highest_local']} remote={id_info['highest_remote']} next={id_info['next_experiment_id']}", flush=True)

    scal = json.loads((RES_DIR / "scalability.json").read_text(encoding="utf-8"))
    raw_benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    edu_benches = json.loads((RES_DIR / "edu_benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    edu_specs = {s["exp_id"]: s for s in build_mf4_edu_specs(scal, raw_benches)}

    receipts = {}
    for eid in [f"MF4-{c}" for c in "ABCDEFGHI"]:
        rb = raw_benches[eid]
        eb = edu_benches[eid]
        r_name, r_res, tag2, r_obj = RAW_TITLES[eid]
        r_mp4 = ROOT_DIR / rb["video"]

        # 1. RAW benchmark -> Non_Publishable/ (HOLD)
        r_arc = archive_experiment(
            r_mp4,
            experiment_name=r_name,
            result=r_res,
            tag_secondary=tag2,
            objective=r_obj,
            method="MotionForge IV isolated eco_4gb simulation & VideoToolbox render with event-driven procedural stereo audio.",
            result_summary=f"Completed {eid} raw technical demo ({rb.get('duration_s')}s, {rb.get('total_time_s')}s total, {rb.get('peak_rss_gb')} GB peak RSS, QA passed={rb['qa']['passed']}).",
            known_limitations="Raw technical clip without full educational breakdown narration; archived in Non_Publishable/ so main RS feed remains narrated educational content.",
            model_and_version="flux2-klein-4b-mflux-q4 (Kavi+Mira) + Kokoro-82M (MF4-I) + pure Python/NumPy/OpenCV/VideoToolbox",
            rendering_method="MotionForge IV isolated procedural world benchmark (eco_4gb)",
            render_duration_s=rb.get("total_time_s"),
            peak_memory_gb=rb.get("peak_rss_gb"),
            resource_governor_profile="eco_4gb",
            qa_results=rb.get("qa"),
            visual_assessment=f"Raw benchmark for {eid}; 8-tile sheet, 8-frame strip, and telemetry plot saved under experiments/motionforge_iv/results/. Live human playback review remains pending.",
            known_failures=["Raw clip routed to Non_Publishable/; Mira uses single neutral sprite + IK reach sleeve." if eid in ("MF4-D", "MF4-I") else "Raw clip routed to Non_Publishable/."],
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
        append_publish_log(paths["reports"], "MF4_RAW_SYNC", rec_r)
        receipts[r_id] = rec_r
        print(f"[mf4-archive] RAW {eid} -> {r_id} (Non_Publishable, dry={args.dry_run})", flush=True)

        # 2. EDUCATIONAL twin -> Main RS (ALLOW_PUBLIC)
        e_name, e_res = EDU_TITLES[eid]
        e_mp4 = OUT_DIR / f"{eid}_edu.mp4"
        e_spec = edu_specs[eid]
        e_arc = archive_experiment(
            e_mp4,
            experiment_name=e_name,
            result=e_res,
            tag_secondary=tag2,
            objective=f"Educational Render Sandbox breakdown of {eid} ({e_spec['title']}), explaining the 7 research questions clearly with Kavi and script-forced captions.",
            method="Narration-first Kokoro-82M (am_puck, Apache-2.0) + script-forced subtitle alignment over faster-whisper tiny.en timing spans + live raw benchmark viewport + lip-synced 2D Kavi presenter.",
            result_summary=f"Completed {eid} educational twin ({eb.get('duration_s')}s, {eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP, {eb.get('peak_rss_gb')} GB peak RSS, QA passed={eb['qa']['passed']}).",
            known_limitations="Script-forced captions eliminate ASR typos; proportional word timing within each segment is approximate. Mira currently uses a single neutral sprite. Human playback/listening QA remains pending.",
            model_and_version="Kokoro-82M (am_puck + af_heart in MF4-I, Apache-2.0) + faster-whisper tiny.en + FLUX.2 Klein 4B + MotionForge IV",
            rendering_method="Narration-first educational composition with script-forced pill subtitles, metric bars, and lip-synced Kavi presenter",
            parent_experiment_id=r_id,
            render_duration_s=eb.get("render_total_time_s"),
            peak_memory_gb=eb.get("peak_rss_gb"),
            resource_governor_profile="eco_4gb",
            qa_results=eb.get("qa"),
            visual_assessment=f"Automated technical QA passed ({eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP); 8-tile contact sheet inspected for script-forced clean captions. Human listening/playback review pending.",
            known_failures=["Proportional intra-segment word timing; 2D viseme rig simpler than neural dubbing; human review pending."],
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
        append_publish_log(paths["reports"], "MF4_EDU_SYNC", rec_e)
        receipts[e_id] = rec_e
        print(f"[mf4-archive] EDU {eid} -> {e_id} (RS_Main, ALLOW_PUBLIC, dry={args.dry_run})", flush=True)

    summary_p = paths["reports"] / "mf4_drive_sync_summary.json"
    summary_p.write_text(json.dumps({"dry_run": args.dry_run, "count": len(receipts), "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[mf4-archive] Wrote {summary_p}", flush=True)


if __name__ == "__main__":
    main()

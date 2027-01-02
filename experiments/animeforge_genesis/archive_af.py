"""Archive & Sync Operation AnimeForge Genesis (`RS-0093` raw -> `Non_Publishable/`, `RS-0094` edu -> `RS_Main`)."""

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

AG_DIR = Path(__file__).resolve().parent
RES_DIR = AG_DIR / "results"
VID_DIR = AG_DIR / "videos"
EDU_DIR = AG_DIR / "edu"
LIC = (
    "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B Kavi rig + Apache-2.0 Kokoro-82M "
    "+ MIT faster-whisper + SIL OFL 1.1 DM Sans + espeak-ng 1.52.0 external CLI "
    "+ original CreatorOS AnimeForge/LearnForge/SceneForge code, Taro rig, and NumPy SFX)"
)


def _lsjson(folder_id: str) -> dict[str, dict]:
    p = subprocess.run(
        ["rclone", "lsjson", "gdrive-personal:", "--drive-root-folder-id", folder_id, "--files-only"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    return {x["Name"]: x for x in json.loads(p.stdout)}


def _upload(local: Path, folder_id: str, cache: dict[str, dict]) -> dict:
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
        raise RuntimeError(f"Drive verify failed: {local.name}")
    cache[local.name] = arr[0]
    return arr[0]


def main() -> None:
    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    raw_rec = json.loads((RES_DIR / "raw_qa.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_qa.json").read_text(encoding="utf-8"))
    lsum = json.loads((RES_DIR / "learning_summary.json").read_text(encoding="utf-8"))

    r_arc = archive_experiment(
        VID_DIR / "AF-GENESIS-RAW.mp4",
        experiment_name="AnimeForge Genesis Walk Learning",
        result="Passed",
        tag_secondary="Procedural Animation",
        objective=(
            "Operation AnimeForge Genesis Video A: demonstrate bounded walking improvement "
            "(AF-WALK-00..10), rejection of bad-bounce ablation (AF-WALK-09) and non-gain (AF-WALK-10), "
            "unseen skill transfer to Taro (+18% legs), 3 speeds, and SceneForge alley, plus a 14s "
            "original anime scene (The Beacon in the Rain) reusing the validated walk.json skill."
        ),
        method=(
            "creatoros/animeforge (schema, skill_library, walk_engine, critic) + creatoros/learnforge "
            "(SQLite store, bounded loop) + SceneForge city_alley_rain + MF5 14-ch face + VoiceForge am_puck."
        ),
        result_summary=(
            f"Auto score {lsum['baseline_score']} -> {lsum['best_score']} ({lsum['best_exp_id']}); "
            f"foot slide 11.89 -> 0.00 px/f; ground pen 19.8 -> 0.0 px; stop jump 103.0 -> 1.2 px; "
            f"transfer all_passed={lsum['transfer']['all_passed']}; raw QA={raw_rec['qa']['passed']} "
            f"({raw_rec['duration_s']}s, {raw_rec['qa'].get('integrated_lufs')} LUFS)."
        ),
        known_limitations=(
            "Routed to Non_Publishable/ (HOLD); parameter optimization and code fixes are NOT neural "
            "network weight training; brisk 240 px/s retains a mild knee_pop_snap warning; single-view "
            "3/4 Kavi rig; human playback and listening QA pending."
        ),
        model_and_version="flux2-klein-4b-mflux-q4 (Kavi) + Kokoro-82M (am_puck) + AnimeForge Genesis v1.0",
        rendering_method="LBS skeletal rig + SceneForge multi-plane rain + VideoToolbox H.264",
        render_duration_s=raw_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=raw_rec["qa"],
        visual_assessment="8-tile contact sheets inspected (raw + standalone 14s scene); human playback QA pending.",
        known_failures=["Raw engineering video routed to Non_Publishable/ (HOLD); human QA pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {
        "variant_type": "raw_benchmark",
        "experiment_group": "AF-GENESIS",
        "upload_policy": "HOLD",
        "flags": [],
    })

    e_arc = archive_experiment(
        VID_DIR / "AF-GENESIS_edu.mp4",
        experiment_name="Teaching CreatorOS How to Walk",
        result="Passed",
        tag_secondary="Procedural Animation",
        objective=(
            "Operation AnimeForge Genesis Video B: standalone 10-question educational explanation "
            "of how CreatorOS uses a kinematic critic, SQLite learning DB, bounded single-factor loop, "
            "and cross-rig skill transfer to improve walking from 12.19 to 95.01 without neural retraining."
        ),
        method=(
            "Kokoro-82M am_puck (Kavi) + VoiceForge Misaki IPA overrides + faster-whisper tiny.en "
            "DP script-forced pill captions + warm BGRA2RGBA Kavi badge + live AF-GENESIS-RAW viewport."
        ),
        result_summary=(
            f"Completed AF-GENESIS_edu ({edu_rec['duration_s']}s, render={edu_rec['render_time_s']}s, "
            f"{edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, "
            f"QA={edu_rec['qa']['passed']})."
        ),
        known_limitations=(
            "Parameter optimization and code fixes are NOT neural weight training; brisk 240 px/s "
            "retains mild knee_pop_snap warning; human listening and playback QA remain pending."
        ),
        model_and_version="Kokoro-82M (am_puck) + faster-whisper tiny.en + espeak-ng 1.52.0 + AnimeForge v1.0",
        rendering_method="Narration-first 10-question educational twin with Misaki IPA and DP captions",
        parent_experiment_id=r_id,
        render_duration_s=edu_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=edu_rec["qa"],
        visual_assessment="8-tile contact sheet inspected; warm Kavi badge verified; human listening QA pending.",
        known_failures=["Human listening and full-motion playback review pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
    em_json = _patch_extra_fields(root, e_id, {
        "variant_type": "educational",
        "experiment_group": "AF-GENESIS",
        "upload_policy": "ALLOW_PUBLIC",
        "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")

    for eid, mj in ((r_id, rm_json), (e_id, em_json)):
        blob = mj.get("youtube_title", "") + mj.get("description", "")
        if "<" in blob or ">" in blob:
            raise RuntimeError(f"Forbidden angle bracket in {eid} metadata")

    buckets = {
        "Non_Publishable": (
            DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
            DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
            r_id, rm_json, "raw_benchmark", None, raw_rec["sha256"],
        ),
        "RS_Main": (
            DEFAULT_DRIVE_METADATA_FOLDER_ID,
            DEFAULT_DRIVE_VIDEOS_FOLDER_ID,
            e_id, em_json, "educational", r_id, edu_rec["sha256"],
        ),
    }
    receipts = {}
    for bname, (mf, vf, eid, mjson, var, pid, vsha) in buckets.items():
        mc, vc = _lsjson(mf), _lsjson(vf)
        # Strict Metadata-first, Video-second ordering!
        rm = _upload(paths["metadata"] / f"{eid}.json", mf, mc)
        rv = _upload(paths["videos"] / mjson["archive_filename"], vf, vc)
        rec = {
            "experiment_id": eid, "group": "AF-GENESIS", "variant": var,
            **({"parent_raw_id": pid} if pid else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {"id": rm.get("ID"), "name": rm.get("Name"), "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5")},
            "remote_video": {"id": rv.get("ID"), "name": rv.get("Name"), "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5")},
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "AF_GENESIS_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[af-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "af_genesis_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[af-archive] Summary: {sp}", flush=True)


if __name__ == "__main__":
    main()

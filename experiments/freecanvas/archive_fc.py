"""Archive & Sync Project FreeCanvas (`RS-0091` film -> `Non_Publishable/`, `RS-0092` edu -> `RS_Main`)."""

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

FC_DIR = Path(__file__).resolve().parent
RES_DIR = FC_DIR / "results"
VID_DIR = FC_DIR / "videos"
EDU_DIR = FC_DIR / "edu"
LIC = (
    "COMMERCIAL_SAFE (Apache-2.0 Kokoro-82M + Apache-2.0 Qwen3-TTS-0.6B + MIT faster-whisper "
    "+ SIL OFL 1.1 DM Sans + espeak-ng 1.52.0 external CLI + original CreatorOS Luminous Ukiyo-Noir "
    "procedural animation engine, script, score, and SFX)"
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
    film_rec = json.loads((RES_DIR / "film_qa.json").read_text(encoding="utf-8"))
    edu_rec = json.loads((RES_DIR / "edu_qa.json").read_text(encoding="utf-8"))

    r_arc = archive_experiment(
        VID_DIR / "The_Last_Bell_FreeCanvas.mp4",
        experiment_name="The Last Bell Anime Short",
        result="Prototype",
        tag_secondary="Procedural Anime",
        objective=(
            "Project FreeCanvas autonomous filmmaking test: create a 60 to 90 second original vertical "
            "supernatural dark-fantasy short film (The Last Bell / Aakhiri Ghanti) with Hinglish dialogue, "
            "3 distinct local voices, English subtitles, original synthesized score and SFX, and visible "
            "procedural character and environmental animation using zero paid APIs."
        ),
        method=(
            "Custom Luminous Ukiyo-Noir 2D cel-shaded procedural engine (2-bone IK limbs, flowing scarf, "
            "swinging bronze bell, frozen rain, manga split-screen, impact frames), Kokoro-82M (af_heart, "
            "bm_george w/ cave echo), Qwen3-TTS-0.6B (ryan per-line instruct), NumPy FM bell/koto/taiko DSP, "
            "VoiceForge sidechain ducking, VideoToolbox H.264."
        ),
        result_summary=(
            f"Completed The Last Bell ({film_rec['duration_s']}s, 10 shots, "
            f"render={film_rec['render_time_s']}s, fps={film_rec['effective_fps']}, "
            f"{film_rec['qa'].get('integrated_lufs')} LUFS, {film_rec['qa'].get('true_peak_dbfs')} dBTP, "
            f"QA={film_rec['qa']['passed']})."
        ),
        known_limitations=(
            "Routed to Non_Publishable/ per Render Sandbox RS_Main educational convention; Hinglish lines "
            "use English-trained open-weight TTS phonetic approximations rather than native Hindi weights; "
            "procedural 2D silhouettes lack multi-angle head turnarounds; human full-motion and listening QA pending."
        ),
        model_and_version="Kokoro-82M 0.9.4 + Qwen3-TTS-12Hz-0.6B-CustomVoice + FreeCanvas Ukiyo-Noir v1.0",
        rendering_method="Custom procedural 2D cel-shaded animation + VideoToolbox H.264",
        render_duration_s=film_rec["render_time_s"],
        peak_memory_gb=None,
        resource_governor_profile="eco_4gb",
        qa_results=film_rec["qa"],
        visual_assessment="10-shot contact sheet and thumbnail inspected; human full-playback and listening QA pending.",
        known_failures=["Routed to Non_Publishable/ (HOLD); phonetic Hinglish TTS; human listening QA pending."],
        license_status=LIC,
        flags=[],
        archive_dir=root,
    )
    r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
    rm_json = _patch_extra_fields(root, r_id, {
        "variant_type": "raw_benchmark",
        "experiment_group": "FREECANVAS",
        "upload_policy": "HOLD",
        "flags": [],
        "subtitle_srt_path": str((FC_DIR / "the_last_bell_en.srt").relative_to(ROOT_DIR)),
        "thumbnail_path": str((RES_DIR / "thumbnail.jpg").relative_to(ROOT_DIR)),
    })

    e_arc = archive_experiment(
        VID_DIR / "FreeCanvas_EDU.mp4",
        experiment_name="FreeCanvas Procedural Anime Breakdown",
        result="Prototype",
        tag_secondary="Procedural Anime",
        objective=(
            "Separate narrated educational breakdown explaining how Project FreeCanvas created "
            "The Last Bell locally on an Apple M4 laptop with zero paid APIs: visual style choice, "
            "procedural IK and physics animation, 3-voice Hinglish audio and DSP score, rendering, and next steps."
        ),
        method=(
            "Kokoro-82M am_puck (Kavi) + VoiceForge Misaki IPA overrides + faster-whisper tiny.en "
            "DP script-forced pill captions + warm BGRA2RGBA Kavi badge + live film viewport."
        ),
        result_summary=(
            f"Completed FreeCanvas_EDU ({edu_rec['duration_s']}s, render={edu_rec['render_time_s']}s, "
            f"{edu_rec['qa'].get('integrated_lufs')} LUFS, {edu_rec['qa'].get('true_peak_dbfs')} dBTP, "
            f"QA={edu_rec['qa']['passed']})."
        ),
        known_limitations=(
            "Main film Hinglish uses English-trained open-weight TTS phonetic approximations rather than "
            "native Hindi weights; procedural silhouettes lack multi-angle turnarounds; human listening QA pending."
        ),
        model_and_version="Kokoro-82M (am_puck) + faster-whisper tiny.en + espeak-ng 1.52.0 + FreeCanvas v1.0",
        rendering_method="Narration-first educational breakdown twin with Misaki IPA and DP captions",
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
        "experiment_group": "FREECANVAS",
        "upload_policy": "ALLOW_PUBLIC",
        "flags": [],
        "narration_script_path": str((EDU_DIR / "script.txt").relative_to(ROOT_DIR)),
        "subtitle_srt_path": str((EDU_DIR / "subtitles.srt").relative_to(ROOT_DIR)),
        "voice_profile": "kavi_kokoro_v1 (am_puck, Apache-2.0)",
    })
    errs = validate_metadata_schema(em_json, paths["videos"] / em_json["archive_filename"])
    if errs:
        raise RuntimeError(f"Schema validation error {e_id}: {errs}")

    # Verify no angle brackets leak into description/title for Apps Script safety
    for eid, mj in ((r_id, rm_json), (e_id, em_json)):
        blob = (mj.get("youtube_title", "") + mj.get("description", ""))
        if "<" in blob or ">" in blob:
            raise RuntimeError(f"Forbidden angle bracket in {eid} metadata")

    buckets = {
        "Non_Publishable": (
            DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
            DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
            r_id, rm_json, "raw_benchmark", None, film_rec["sha256"],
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
            "experiment_id": eid, "group": "FREECANVAS", "variant": var,
            **({"parent_raw_id": pid} if pid else {}),
            "drive_bucket": bname, "upload_policy": mjson["upload_policy"], "sha256_video": vsha,
            "remote_metadata": {
                "id": rm.get("ID"), "name": rm.get("Name"),
                "size_bytes": int(rm.get("Size")), "md5": (rm.get("Hashes") or {}).get("md5"),
            },
            "remote_video": {
                "id": rv.get("ID"), "name": rv.get("Name"),
                "size_bytes": int(rv.get("Size")), "md5": (rv.get("Hashes") or {}).get("md5"),
            },
            "transport": "rclone:gdrive-personal",
        }
        (paths["reports"] / f"{eid}_transfer.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        append_publish_log(paths["reports"], "FC_RCLONE_SYNC", rec)
        receipts[eid] = rec
        print(f"[fc-archive] SYNCED {eid} -> {bname} (meta={rm.get('ID')}, vid={rv.get('ID')})", flush=True)

    sp = paths["reports"] / "fc_drive_sync_summary.json"
    sp.write_text(json.dumps({"count": len(receipts), "transport": "rclone:gdrive-personal", "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
    print(f"[fc-archive] Summary: {sp}", flush=True)


if __name__ == "__main__":
    main()

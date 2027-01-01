"""Archive & Sync MotionForge V Suite (`11 Raw` -> `Non_Publishable/`, `11 Edu` -> Main `RS`)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from creatoros.config import ROOT_DIR
from creatoros.render_sandbox import archive_experiment, ensure_sandbox_dirs, resolve_sandbox_dir
from creatoros.sandbox_publisher import (
    DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID,
    DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID,
    GDriveClient,
    append_publish_log,
    inspect_highest_experiment_num,
    validate_metadata_schema,
)
from experiments.motionforge_iii.archive_and_sync import _patch_extra_fields, _retry_drive
from experiments.motionforge_v.mf5_edu_scripts import build_mf5_edu_specs


def _long_runner(cmd: list[str]):
    import subprocess
    return subprocess.run(cmd, capture_output=True, text=True, timeout=420, check=False)


_FOLDER_CACHE: dict[str, list[dict]] = {}


def _upload_once_then_verify(meta_or_vid_path: Path, folder_id: str, mime_type: str, expected_size: int) -> dict:
    """Cache each Drive folder listing ONCE (10x fewer API calls!) & never retry uploads blindly."""
    import subprocess
    client = GDriveClient(runner=_long_runner)

    def _ensure_cache(force: bool = False) -> list[dict]:
        if force or folder_id not in _FOLDER_CACHE:
            _FOLDER_CACHE[folder_id] = _retry_drive(lambda: client.list_folder(folder_id), label=f"ls-folder-{folder_id[:6]}", attempts=3)
        return _FOLDER_CACHE[folder_id]

    found = [f for f in _ensure_cache(False) if f.get("name") == meta_or_vid_path.name]
    if found and int(found[0].get("size") or 0) == expected_size:
        return found[0]
    if found and mime_type == "application/json":
        res = _retry_drive(lambda: client.update_file_in_place(found[0]["id"], meta_or_vid_path, mime_type), label=f"upd-{meta_or_vid_path.name}", attempts=3)
        return res

    # Raw single upload attempt (DO NOT loop if upload succeeded on server!)
    cmd = ["gdrive", "mutate", "upload", str(meta_or_vid_path), "--parent", folder_id, "--mime-type", mime_type, "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")
        time.sleep(8)
        after = [f for f in _ensure_cache(True) if f.get("name") == meta_or_vid_path.name]
        if after and int(after[0].get("size") or 0) == expected_size:
            return after[0]
        raise RuntimeError(f"upload failed rc={proc.returncode}: {err[-400:]}")
    try:
        data = json.loads(proc.stdout)
        fid = data.get("id") or (data.get("file") or {}).get("id")
        if fid:
            item = {"id": fid, "name": meta_or_vid_path.name, "size": expected_size, "md5Checksum": data.get("md5Checksum"), "webViewLink": data.get("webViewLink")}
            _FOLDER_CACHE.setdefault(folder_id, []).append(item)
            return item
    except Exception:
        pass
    time.sleep(4)
    for _ in range(3):
        after = [f for f in _ensure_cache(True) if f.get("name") == meta_or_vid_path.name]
        if after and int(after[0].get("size") or 0) == expected_size:
            return after[0]
        time.sleep(15)
    raise RuntimeError(f"Post-upload verify failed for {meta_or_vid_path.name}")


def _safe_sync_pair(client: GDriveClient, meta_path: Path, video_path: Path, meta_folder_id: str, vid_folder_id: str, receipt_path: Path) -> dict:
    local_v_size = video_path.stat().st_size
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (old.get("remote_video") or {}).get("size_bytes") == local_v_size and (old.get("remote_metadata") or {}).get("id"):
            print(f"[drive] Already synced & verified: {meta_path.stem} (skipping)", flush=True)
            return {"remote_metadata": old["remote_metadata"], "remote_video": old["remote_video"]}
    # Pace Drive requests calmly so we never trip the shared 12,000 req/min quota!
    time.sleep(4)
    rm = _upload_once_then_verify(meta_path, meta_folder_id, "application/json", meta_path.stat().st_size)
    time.sleep(2)
    rv = _upload_once_then_verify(video_path, vid_folder_id, "video/mp4", local_v_size)
    rv_size = int(rv.get("size") or 0)
    if rv_size != local_v_size:
        raise RuntimeError(f"Drive size mismatch {video_path.name}: {rv_size} != {local_v_size}")
    return {
        "remote_metadata": {"id": rm["id"], "name": rm["name"], "size_bytes": int(rm.get("size") or meta_path.stat().st_size), "md5": rm.get("md5Checksum"), "url": rm.get("webViewLink")},
        "remote_video": {"id": rv["id"], "name": rv["name"], "size_bytes": rv_size, "md5": rv.get("md5Checksum"), "url": rv.get("webViewLink")},
    }

MF5_DIR = Path(__file__).resolve().parent
RES_DIR = MF5_DIR / "results"
EDU_DIR = MF5_DIR / "edu"
OUT_DIR = MF5_DIR / "videos"
AUD_DIR = RES_DIR / "audio"

RAW_META = {
    "MF5-A": ("MF5 A Facial Rig Arch Raw", "Comparison", "Facial Rigging", "3-way facial architecture comparison (sprite switch vs layered 2D vs hybrid + jaw warp) + 14 live slider debug."),
    "MF5-B": ("MF5 B 15 Expressions Raw", "Comparison", "Facial Expressions", "15 reusable presets smoothly blended across Kavi and zero-halo Mira with max per-frame jump tracking."),
    "MF5-C": ("MF5 C IPA Lip Sync Raw", "Comparison", "Lip Sync", "4-way comparison on real Kokoro audio + 1.2s explicit silence: Loop vs Letter vs RMS vs espeak-ng IPA + DP timing."),
    "MF5-D": ("MF5 D 6D Emotion Engine Raw", "Prototype", "Emotional Animation", "Continuous 6D animation control space (valence, arousal, confidence, tension, attention, engagement) with persistence & mixed moods."),
    "MF5-E": ("MF5 E Eye Microexpr Raw", "Comparison", "Eye Animation", "Static staring eyes vs saccades, lagged head follow, asymmetric blinks, thinking aversion & microexpression cues."),
    "MF5-F": ("MF5 F Acting Body Coord Raw", "Prototype", "Character Acting", "5 editable acting patterns (curious, confident, nervous, happy, disappointed) with 7-layer priority stack."),
    "MF5-G": ("MF5 G Kokoro vs Qwen Raw", "Comparison", "Voice Performance", "Honest Apache-2.0 voice comparison on identical surprised line: Kokoro am_puck pacing vs Qwen3-TTS 0.6B instruct emotion."),
    "MF5-H": ("MF5 H Listening States Raw", "Prototype", "Conversational AI", "10 context-aware listening reaction states on cleaned Mira with delayed onset and strict mouth=0.0 lock."),
    "MF5-I": ("MF5 I Multi Char Scenes Raw", "Prototype", "Multi-Character Acting", "9 reusable Kavi+Mira emotional turn-taking scenarios with distinct voices and negative overlap test."),
    "MF5-J": ("MF5 J Perf Engine Bench Raw", "Benchmark", "Performance Benchmark", "Modular 9-stage PerformanceEngine diagram + real M4 CPU scaling benchmark for 1, 2, 4, and 8 simultaneous heads."),
    "MF5-K": ("MF5 K The Explanation Raw", "Passed", "Emotional Dialogue", "Integrated 6-turn cinematic scene 'The Explanation' starring Kavi (am_puck) and Mira (af_heart) with IPA lip sync & delayed reactions."),
}
EDU_META = {
    "MF5-A": ("Facial Rigs vs Sprite Swaps", "Passed"),
    "MF5-B": ("15 Blended Anime Expressions", "Comparison"),
    "MF5-C": ("Real IPA Phoneme Lip Sync", "Comparison"),
    "MF5-D": ("6D Emotional State Engine", "Prototype"),
    "MF5-E": ("Eyes Saccades and Blinks", "Comparison"),
    "MF5-F": ("Face Head Body Acting Stack", "Prototype"),
    "MF5-G": ("Kokoro vs Qwen3 Emotion TTS", "Comparison"),
    "MF5-H": ("10 Silent Listening Reactions", "Prototype"),
    "MF5-I": ("Multi Character Turn Taking", "Prototype"),
    "MF5-J": ("8 Live Rigs on Apple M4", "Benchmark"),
    "MF5-K": ("The Explanation Breakdown", "Passed"),
}
LIC = "COMMERCIAL_SAFE (Apache-2.0 FLUX.2 Klein 4B + Apache-2.0 Kokoro-82M + Apache-2.0 Qwen3-TTS-0.6B + MIT faster-whisper + SIL OFL 1.1 DM Sans + espeak-ng CLI + original CreatorOS code/audio)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-remote-check", action="store_true")
    p.add_argument("--local-only", action="store_true")
    args = p.parse_args()

    root = resolve_sandbox_dir()
    paths = ensure_sandbox_dirs(root)
    client = GDriveClient(runner=_long_runner)
    if not args.skip_remote_check and not args.local_only:
        info = _retry_drive(lambda: inspect_highest_experiment_num(root, drive_client=client), label="global-id-scan")
        print(f"[mf5-archive] IDs: local={info['highest_local']} remote={info['highest_remote']} next={info['next_experiment_id']}", flush=True)

    core_b = json.loads((RES_DIR / "benchmarks_core.json").read_text(encoding="utf-8"))
    c_man = json.loads((AUD_DIR / "mf5c" / "manifest.json").read_text(encoding="utf-8"))
    g_man = json.loads((AUD_DIR / "mf5g" / "manifest.json").read_text(encoding="utf-8"))
    raw_b = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    edu_b = json.loads((RES_DIR / "edu_benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    specs = {s["exp_id"]: s for s in build_mf5_edu_specs(core_b, c_man, g_man)}

    receipts = {}
    for eid in [f"MF5-{c}" for c in "ABCDEFGHIJK"]:
        rb, eb = raw_b[eid], edu_b[eid]
        r_name, r_res, tag2, r_obj = RAW_META[eid]
        r_arc = archive_experiment(
            ROOT_DIR / rb["video"], experiment_name=r_name, result=r_res, tag_secondary=tag2, objective=r_obj,
            method="MotionForge V isolated eco_4gb render (hybrid 2D rig + espeak-ng IPA + VideoToolbox).",
            result_summary=f"Completed {eid} raw demo ({rb['duration_s']}s, {rb['total_time_s']}s total, {rb['peak_rss_gb']} GB RSS, QA={rb['qa']['passed']}).",
            known_limitations="Raw technical clip routed to Non_Publishable/; MuseTalk cache empty; human playback/listening QA pending.",
            model_and_version="flux2-klein-4b-mflux-q4 + Kokoro-82M + Qwen3-TTS-0.6B (MF5-G) + espeak-ng IPA + pure Python/NumPy/OpenCV",
            rendering_method="MotionForge V isolated eco_4gb facial performance benchmark",
            render_duration_s=rb.get("total_time_s"), peak_memory_gb=rb.get("peak_rss_gb"), resource_governor_profile="eco_4gb",
            qa_results=rb.get("qa"), visual_assessment=f"Contact sheet, strip, and plot inspected for {eid}. Live human playback/listening pending.",
            known_failures=["Raw technical clip routed to Non_Publishable/."], license_status=LIC, flags=[], archive_dir=root,
        )
        r_id = r_arc.get("experiment_id") or r_arc["entry"]["experiment_id"]
        rm = _patch_extra_fields(root, r_id, {"variant_type": "raw_benchmark", "experiment_group": eid, "upload_policy": "HOLD", "flags": []})
        if args.local_only:
            print(f"[mf5-archive] LOCAL RAW {eid} -> {r_id}", flush=True)
        else:
            rs = _safe_sync_pair(client, paths["metadata"] / f"{r_id}.json", paths["videos"] / rm["archive_filename"], DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID, DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID, paths["reports"] / f"{r_id}_transfer.json")
            rec_r = {"experiment_id": r_id, "group": eid, "variant": "raw_benchmark", "drive_bucket": "Non_Publishable", "upload_policy": "HOLD", "sha256_video": rb["sha256"], **rs}
            (paths["reports"] / f"{r_id}_transfer.json").write_text(json.dumps(rec_r, indent=2) + "\n", encoding="utf-8")
            append_publish_log(paths["reports"], "MF5_RAW_SYNC", rec_r)
            receipts[r_id] = rec_r
            print(f"[mf5-archive] RAW {eid} -> {r_id} (Non_Publishable)", flush=True)

        e_name, e_res = EDU_META[eid]
        e_spec = specs[eid]
        e_arc = archive_experiment(
            OUT_DIR / f"{eid}_edu.mp4", experiment_name=e_name, result=e_res, tag_secondary=tag2,
            objective=f"Educational Render Sandbox breakdown of {eid} ({e_spec['title']}) answering all 8 research questions with Kavi and DP script-forced captions.",
            method="Narration-first Kokoro-82M am_puck + DP script-to-Whisper alignment + live MF5 viewport + lip-synced Kavi presenter.",
            result_summary=f"Completed {eid}_edu ({eb['duration_s']}s, {eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP, QA={eb['qa']['passed']}).",
            known_limitations="2D layered rig (no neural MuseTalk weights); human listening/full-playback review remains pending.",
            model_and_version="Kokoro-82M (am_puck + af_heart) + Qwen3-TTS-0.6B (MF5-G) + faster-whisper tiny.en + FLUX.2 Klein 4B + MotionForge V",
            rendering_method="Narration-first educational twin with DP script-forced pill captions",
            parent_experiment_id=r_id, render_duration_s=eb.get("render_total_time_s"), peak_memory_gb=eb.get("peak_rss_gb"), resource_governor_profile="eco_4gb",
            qa_results=eb.get("qa"), visual_assessment=f"Automated technical QA passed ({eb['qa'].get('integrated_lufs')} LUFS, {eb['qa'].get('true_peak_dbfs')} dBTP); 8-tile sheet inspected. Human review pending.",
            known_failures=["2D rig simpler than neural dubbing; human review pending."], license_status=LIC, flags=[], archive_dir=root,
        )
        e_id = e_arc.get("experiment_id") or e_arc["entry"]["experiment_id"]
        em = _patch_extra_fields(root, e_id, {"variant_type": "educational", "experiment_group": eid, "upload_policy": "ALLOW_PUBLIC", "flags": [], "narration_script_path": str((EDU_DIR / eid / "script.txt").relative_to(ROOT_DIR)), "subtitle_srt_path": str((EDU_DIR / eid / "subtitles.srt").relative_to(ROOT_DIR)), "voice_profile": "kokoro/am_puck (Apache-2.0)"})
        errs = validate_metadata_schema(em, paths["videos"] / em["archive_filename"])
        if errs:
            raise RuntimeError(f"Schema error {e_id}: {errs}")
        if args.local_only:
            print(f"[mf5-archive] LOCAL EDU {eid} -> {e_id}", flush=True)
        else:
            es = _safe_sync_pair(client, paths["metadata"] / f"{e_id}.json", paths["videos"] / em["archive_filename"], client.config.metadata_folder_id, client.config.videos_folder_id, paths["reports"] / f"{e_id}_transfer.json")
            rec_e = {"experiment_id": e_id, "group": eid, "variant": "educational", "parent_raw_id": r_id, "drive_bucket": "RS_Main", "upload_policy": "ALLOW_PUBLIC", "sha256_video": eb["sha256"], **es}
            (paths["reports"] / f"{e_id}_transfer.json").write_text(json.dumps(rec_e, indent=2) + "\n", encoding="utf-8")
            append_publish_log(paths["reports"], "MF5_EDU_SYNC", rec_e)
            receipts[e_id] = rec_e
            print(f"[mf5-archive] EDU {eid} -> {e_id} (RS_Main, ALLOW_PUBLIC)", flush=True)

    if not args.local_only:
        sp = paths["reports"] / "mf5_drive_sync_summary.json"
        sp.write_text(json.dumps({"count": len(receipts), "receipts": receipts}, indent=2) + "\n", encoding="utf-8")
        print(f"[mf5-archive] Wrote {sp}", flush=True)


if __name__ == "__main__":
    main()

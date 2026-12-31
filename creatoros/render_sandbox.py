"""CreatorOS Render Sandbox Archive Protocol (`render_sandbox.py`).

Offline, zero-cost, Eco-Cap-compatible experimental video archive.
Preserves both successful and failed renders, intermediate artifacts, and comparisons
without modifying or deleting original assets.

Directory structure (default: `<repo>/Render Sandbox`, overridable via `CREATOROS_SANDBOX_DIR`):
    Render Sandbox/
    ├── Videos/
    ├── Metadata/
    ├── Reports/
    ├── archive_index.json
    └── archive_index.csv

Hard guarantees:
- Atomic monotonic ID allocation (`RS-0001`, `RS-0002`, ...) protected by `fcntl.flock`.
- SHA-256 duplicate protection (never archives identical video bytes twice).
- Never overwrites an existing archived MP4 or metadata JSON.
- Strictly enforces YouTube title format (`RS-XXXX | Experiment Name | Result`, <= 100 chars),
  local filename format (`RS-XXXX - Experiment Name - Result.mp4`), allowed result labels,
  and EXACTLY two tags (`["CreatorOS", "<Primary Model/Technique>"]`).
- Excludes dedicated WitLap/Pip and Ash & Thunder brand content and flags third-party /
  non-commercial / unclear-license / corrupted files as HOLD (never auto-publishes).
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from creatoros.config import OUTPUT_DIR, ROOT_DIR, resolve_ffprobe

ALLOWED_RESULTS = frozenset({
    "Passed",
    "Failed",
    "Partial",
    "Prototype",
    "Comparison",
    "Benchmark",
    "Inconclusive",
})

EXCLUDED_BRAND_PREFIXES = (
    "witlap",
    "pip-check",
    "ash-and-thunder",
)

INDEX_VERSION = 1
CSV_FIELDS = (
    "experiment_id",
    "youtube_title",
    "result",
    "tag_1",
    "tag_2",
    "archive_filename",
    "original_filename",
    "parent_experiment_id",
    "model_and_version",
    "rendering_method",
    "video_duration_s",
    "render_duration_s",
    "peak_memory_gb",
    "resource_governor_profile",
    "qa_passed",
    "license_status",
    "upload_policy",
    "upload_status",
    "youtube_video_id",
    "file_size_bytes",
    "sha256",
    "created_at",
)


def resolve_sandbox_dir(archive_dir: Path | str | None = None) -> Path:
    if archive_dir:
        return Path(archive_dir).expanduser().resolve()
    env_dir = os.environ.get("CREATOROS_SANDBOX_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (ROOT_DIR / "Render Sandbox").resolve()


def ensure_sandbox_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "root": root,
        "videos": root / "Videos",
        "metadata": root / "Metadata",
        "reports": root / "Reports",
        "index_json": root / "archive_index.json",
        "index_csv": root / "archive_index.csv",
        "lock": root / ".sandbox.lock",
    }
    for key in ("root", "videos", "metadata", "reports"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


@contextmanager
def _sandbox_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_segment(text: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|]+", " ", str(text or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "Unnamed Experiment"


def validate_result(result: str) -> str:
    if result not in ALLOWED_RESULTS:
        raise ValueError(f"Invalid result label {result!r}. Allowed: {sorted(ALLOWED_RESULTS)}")
    return result


def validate_tags(tags: list[str] | tuple[str, ...]) -> list[str]:
    clean = [str(t).strip() for t in tags if str(t).strip()]
    if len(clean) != 2:
        raise ValueError(f"Exactly two tags required, got {len(clean)}: {clean}")
    if clean[0] != "CreatorOS":
        raise ValueError(f"Tag 1 must be 'CreatorOS', got {clean[0]!r}")
    if clean[1].lower() == "creatoros":
        raise ValueError("Tag 2 must describe the primary model, technique, or experiment category.")
    return clean


def format_youtube_title(experiment_id: str, experiment_name: str, result: str) -> str:
    res = validate_result(result)
    name = _sanitize_segment(experiment_name)
    title = f"{experiment_id} | {name} | {res}"
    if len(title) > 100:
        # Trim experiment name cleanly to stay within YouTube's 100-char limit
        budget = 100 - len(f"{experiment_id} |  | {res}") - 1
        if budget < 4:
            raise ValueError(f"Title exceeds 100 chars: {title}")
        name = name[:budget].rstrip() + "…"
        title = f"{experiment_id} | {name} | {res}"
    return title


def format_archive_filename(experiment_id: str, experiment_name: str, result: str) -> str:
    res = validate_result(result)
    name = _sanitize_segment(experiment_name)
    return f"{experiment_id} - {name} - {res}.mp4"


def build_description(
    experiment_id: str,
    objective: str,
    method: str,
    result_summary: str,
    known_limitations: str,
) -> str:
    return (
        f"Experiment: {experiment_id}\n\n"
        f"Objective: {objective.strip()}\n\n"
        f"Method: {method.strip()}\n\n"
        f"Result: {result_summary.strip()}\n\n"
        f"Known limitations: {known_limitations.strip()}\n\n"
        "Generated using CreatorOS, an open-source, local-first AI video production system.\n\n"
        "Source code:\n"
        "https://github.com/pushp314/creatoros\n\n"
        "Render Sandbox — Build. Render. Break. Repeat."
    )


def is_excluded_brand_path(path: Path) -> bool:
    low = path.as_posix().lower()
    parts = [p.lower() for p in path.parts]
    for pref in EXCLUDED_BRAND_PREFIXES:
        if any(p.startswith(pref) for p in parts):
            return True
        if pref in low and ("witlap" in pref or "ash-and-thunder" in pref):
            return True
    return False


def get_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        val = proc.stdout.strip()
        return val if proc.returncode == 0 and val else None
    except Exception:
        return None


def probe_video_info(video_path: Path) -> dict:
    """Inspect MP4 container safely via ffprobe; returns corruption flag & real duration."""
    try:
        ffprobe = resolve_ffprobe()
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "corrupted": True, "duration_s": None, "width": None, "height": None, "video_codec": None, "audio_codec": None}
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if not v_stream:
            return {"ok": False, "corrupted": True, "duration_s": None, "width": None, "height": None, "video_codec": None, "audio_codec": None}
        dur_raw = (data.get("format") or {}).get("duration") or v_stream.get("duration")
        dur = round(float(dur_raw), 3) if dur_raw is not None else None
        return {
            "ok": True,
            "corrupted": False,
            "duration_s": dur,
            "width": int(v_stream["width"]) if v_stream.get("width") else None,
            "height": int(v_stream["height"]) if v_stream.get("height") else None,
            "video_codec": v_stream.get("codec_name"),
            "audio_codec": a_stream.get("codec_name") if a_stream else None,
        }
    except Exception:
        return {"ok": False, "corrupted": True, "duration_s": None, "width": None, "height": None, "video_codec": None, "audio_codec": None}


def _load_index(index_json: Path) -> dict:
    if not index_json.is_file():
        return {"version": INDEX_VERSION, "next_id_num": 1, "entries": []}
    return json.loads(index_json.read_text(encoding="utf-8"))


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _save_index(paths: dict[str, Path], index: dict) -> None:
    _atomic_write_text(paths["index_json"], json.dumps(index, indent=2) + "\n")
    tmp_csv = paths["index_csv"].with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for e in index["entries"]:
            tags = e.get("tags") or ["", ""]
            qa = e.get("qa_results")
            qa_passed = qa.get("passed") if isinstance(qa, dict) else None
            w.writerow({
                "experiment_id": e.get("experiment_id"),
                "youtube_title": e.get("youtube_title"),
                "result": e.get("result"),
                "tag_1": tags[0] if len(tags) > 0 else "",
                "tag_2": tags[1] if len(tags) > 1 else "",
                "archive_filename": e.get("archive_filename"),
                "original_filename": e.get("original_filename"),
                "parent_experiment_id": e.get("parent_experiment_id") or "",
                "model_and_version": e.get("model_and_version") or "",
                "rendering_method": e.get("rendering_method") or "",
                "video_duration_s": "" if e.get("video_duration_s") is None else e.get("video_duration_s"),
                "render_duration_s": "" if e.get("render_duration_s") is None else e.get("render_duration_s"),
                "peak_memory_gb": "" if e.get("peak_memory_gb") is None else e.get("peak_memory_gb"),
                "resource_governor_profile": e.get("resource_governor_profile") or "",
                "qa_passed": "" if qa_passed is None else qa_passed,
                "license_status": e.get("license_status") or "",
                "upload_policy": e.get("upload_policy") or "HOLD",
                "upload_status": e.get("upload_status") or "not_uploaded",
                "youtube_video_id": "" if e.get("youtube_video_id") is None else e.get("youtube_video_id"),
                "file_size_bytes": e.get("file_size_bytes"),
                "sha256": e.get("sha256"),
                "created_at": e.get("created_at"),
            })
    os.replace(tmp_csv, paths["index_csv"])


def _determine_upload_policy(license_status: str, flags: list[str]) -> str:
    low = (license_status or "").lower()
    if any(f in flags for f in ("corrupted", "private_info", "credentials", "third_party_unauthorized", "non_commercial", "unclear_license")):
        return "HOLD"
    if any(k in low for k in ("non_commercial", "non-commercial", "nc", "unclear", "unknown", "custom", "verify", "hold")):
        return "HOLD"
    return "HOLD"  # Always HOLD until founder explicitly authorizes upload


def archive_experiment(
    source_video: Path | str,
    *,
    experiment_name: str,
    result: str,
    tag_secondary: str,
    objective: str,
    method: str,
    result_summary: str,
    known_limitations: str = "None documented.",
    model_and_version: str | None = None,
    rendering_method: str | None = None,
    git_commit: str | None = None,
    render_duration_s: float | None = None,
    peak_memory_gb: float | None = None,
    resource_governor_profile: str | None = None,
    qa_results: dict | None = None,
    visual_assessment: str | None = None,
    known_failures: list[str] | None = None,
    license_status: str = "HOLD_UNCLEAR_LICENSE",
    parent_experiment_id: str | None = None,
    flags: list[str] | None = None,
    archive_dir: Path | str | None = None,
    allow_excluded_brand: bool = False,
    created_at: str | None = None,
) -> dict:
    """Copy one eligible experimental video into Render Sandbox with atomic ID + SHA-256 dedup."""
    src = Path(source_video).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")

    if not allow_excluded_brand and is_excluded_brand_path(src):
        return {
            "status": "excluded_brand",
            "source": str(src),
            "reason": "Excluded brand-specific WitLap/Pip or Ash & Thunder asset.",
        }

    res_label = validate_result(result)
    tags = validate_tags(["CreatorOS", tag_secondary])
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)

    digest = sha256_file(src)
    file_size = src.stat().st_size
    probe = probe_video_info(src)
    eff_flags = list(dict.fromkeys(flags or []))
    if probe["corrupted"]:
        eff_flags.append("corrupted")
    if any(k in (license_status or "").lower() for k in ("non_commercial", "non-commercial", "nc")):
        if "non_commercial" not in eff_flags:
            eff_flags.append("non_commercial")
    if any(k in (license_status or "").lower() for k in ("unclear", "unknown", "custom", "verify")):
        if "unclear_license" not in eff_flags:
            eff_flags.append("unclear_license")

    with _sandbox_lock(paths["lock"]):
        index = _load_index(paths["index_json"])
        for existing in index["entries"]:
            if existing.get("sha256") == digest:
                return {
                    "status": "duplicate_skipped",
                    "experiment_id": existing["experiment_id"],
                    "archive_filename": existing["archive_filename"],
                    "sha256": digest,
                    "source": str(src),
                }

        # Validate parent ID exists if provided
        if parent_experiment_id is not None:
            known_ids = {e["experiment_id"] for e in index["entries"]}
            if parent_experiment_id not in known_ids:
                raise ValueError(f"Unknown parent_experiment_id: {parent_experiment_id!r}")

        # Strictly monotonic ID allocation (never reuses an ID!)
        id_num = int(index.get("next_id_num", 1))
        existing_nums = [
            int(m.group(1))
            for e in index["entries"]
            if (m := re.fullmatch(r"RS-(\d+)", str(e.get("experiment_id", ""))))
        ]
        if existing_nums:
            id_num = max(id_num, max(existing_nums) + 1)

        exp_id = f"RS-{id_num:04d}"
        yt_title = format_youtube_title(exp_id, experiment_name, res_label)
        arc_filename = format_archive_filename(exp_id, experiment_name, res_label)
        dest_video = paths["videos"] / arc_filename
        dest_meta = paths["metadata"] / f"{exp_id}.json"

        # Never overwrite existing archived files!
        if dest_video.exists() or dest_meta.exists():
            raise FileExistsError(f"Refusing to overwrite existing archive file for {exp_id}: {dest_video}")

        # Safe copy (never moves/deletes original!) via temp file + atomic replace
        tmp_video = dest_video.with_suffix(".mp4.tmp")
        shutil.copy2(src, tmp_video)
        if sha256_file(tmp_video) != digest:
            tmp_video.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 verification failed after copy for {src}")
        os.replace(tmp_video, dest_video)

        ts = created_at or datetime.fromtimestamp(src.stat().st_mtime, tz=timezone.utc).isoformat()
        vid_dur = (
            qa_results.get("format_duration_s")
            if isinstance(qa_results, dict) and qa_results.get("format_duration_s") is not None
            else probe["duration_s"]
        )
        description = build_description(exp_id, objective, method, result_summary, known_limitations)
        upload_policy = _determine_upload_policy(license_status, eff_flags)

        meta = {
            "experiment_id": exp_id,
            "youtube_title": yt_title,
            "result": res_label,
            "original_filename": src.name,
            "original_path": str(src),
            "archive_filename": arc_filename,
            "parent_experiment_id": parent_experiment_id,
            "experiment_objective": objective,
            "tags": tags,
            "technical_description": method,
            "youtube_description": description,
            "model_and_version": model_and_version,
            "rendering_method": rendering_method,
            "git_commit": git_commit,
            "render_duration_s": render_duration_s,
            "video_duration_s": vid_dur,
            "peak_memory_gb": peak_memory_gb,
            "resource_governor_profile": resource_governor_profile,
            "qa_results": qa_results,
            "visual_assessment": visual_assessment,
            "known_failures": known_failures if known_failures is not None else [],
            "license_status": license_status,
            "upload_policy": upload_policy,
            "flags": eff_flags,
            "sha256": digest,
            "file_size_bytes": file_size,
            "created_at": ts,
            "upload_status": "not_uploaded",
            "youtube_video_id": None,
        }

        _atomic_write_text(dest_meta, json.dumps(meta, indent=2) + "\n")
        index["entries"].append(meta)
        index["next_id_num"] = id_num + 1
        _save_index(paths, index)

    return {"status": "archived", "experiment_id": exp_id, "metadata": meta}


def get_sandbox_summary(archive_dir: Path | str | None = None) -> dict:
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)
    index = _load_index(paths["index_json"])
    total_bytes = sum(int(e.get("file_size_bytes") or 0) for e in index["entries"])
    return {
        "archive_dir": str(root),
        "count": len(index["entries"]),
        "next_id": f"RS-{int(index.get('next_id_num', 1)):04d}",
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "entries": index["entries"],
    }


def _read_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def archive_project_output(
    project_name: str,
    *,
    result: str = "Prototype",
    tag_secondary: str = "Story Cut",
    objective: str | None = None,
    method: str | None = None,
    archive_dir: Path | str | None = None,
) -> dict:
    """Convenience helper to archive `output/<project_name>/final.mp4` automatically."""
    proj_dir = OUTPUT_DIR / project_name
    mp4 = proj_dir / "final.mp4"
    meta = _read_json_safe(proj_dir / "render_metadata.json") or {}
    qa = meta.get("qa")
    render_dur = meta.get("total_pipeline_seconds")
    model = meta.get("image_model") or meta.get("model") or None
    lic = meta.get("license_status") or ("HOLD_UNCLEAR_LICENSE" if not model else "VERIFY_LICENSE")
    return archive_experiment(
        mp4,
        experiment_name=_sanitize_segment(project_name.replace("-", " ").title()),
        result=result,
        tag_secondary=tag_secondary,
        objective=objective or f"Experimental CreatorOS render for project '{project_name}'.",
        method=method or "CreatorOS local M4 pipeline (see project render_metadata.json).",
        result_summary=f"Automated QA passed={qa.get('passed')}" if isinstance(qa, dict) else "QA results unavailable.",
        known_limitations="Review visual quality, audio sync, and license clearance before any public release.",
        model_and_version=model,
        rendering_method=meta.get("engine") or "CreatorOS local pipeline",
        git_commit=get_git_commit(),
        render_duration_s=render_dur,
        peak_memory_gb=meta.get("peak_memory_gb"),
        resource_governor_profile=meta.get("eco_profile"),
        qa_results=qa,
        visual_assessment=None,
        known_failures=[],
        license_status=lic,
        archive_dir=archive_dir,
    )


def run_initial_migration(archive_dir: Path | str | None = None) -> dict:
    """Scan all existing CreatorOS outputs and migrate eligible experiments factually."""
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)
    out = OUTPUT_DIR

    # Factual catalog mapped directly to verified project render_metadata.json, SAVED_VIDEOS.md,
    # git history, and inspected contact sheets. Unknown metrics remain None (null).
    curated: list[dict] = [
        {
            "path": out / "midnight-mirror-001" / "final.mp4",
            "meta_path": out / "midnight-mirror-001" / "render_metadata.json",
            "experiment_name": "Midnight Mirror v1 Stills",
            "result": "Prototype",
            "tag_secondary": "Kokoro TTS",
            "objective": "Validate end-to-end local TTS, procedural horror visuals, Whisper alignment, and FFmpeg zoompan mastering.",
            "method": "Procedural Pillow dark-horror scenes, FFmpeg zoompan, Kokoro-82M (am_michael), Faster-Whisper tiny.en, sidechain ducking, -14 LUFS mastering.",
            "result_summary": "11/11 automated QA passed (47.9s, 20.92 MB, -14.9 LUFS) in 59.63s total pipeline runtime.",
            "known_limitations": "Static illustrated stills with linear zoompan only; no character movement or lip-sync.",
            "model_and_version": "hexgrad/Kokoro-82M (am_michael) + Systran/faster-whisper-tiny.en",
            "rendering_method": "Procedural Pillow stills + FFmpeg zoompan",
            "git_commit": "a4c8364",
            "resource_governor_profile": None,
            "visual_assessment": "Approved v1 baseline; atmospheric horror stills and readable captions.",
            "known_failures": [],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0 Kokoro/Whisper + procedural art)",
            "parent_ref": None,
        },
        {
            "path": out / "midnight-mirror-002-animated" / "final.mp4",
            "meta_path": out / "midnight-mirror-002-animated" / "render_metadata.json",
            "experiment_name": "Midnight Mirror v2 Lip Sync",
            "result": "Passed",
            "tag_secondary": "Lip Sync",
            "objective": "Add 2D audio-driven talking narrator, blinking, and frozen twist timing over v1 baseline.",
            "method": "2D vector animated narrator synced to Kokoro-82M (am_michael) audio envelope, blinking, frozen twist, 3:14 caption fix.",
            "result_summary": "11/11 automated QA passed (47.9s, 15.39 MB, -14.9 LUFS); approved v2 baseline.",
            "known_limitations": "Simple 2D narrator pose; limited background motion.",
            "model_and_version": "hexgrad/Kokoro-82M (am_michael) + Systran/faster-whisper-tiny.en",
            "rendering_method": "2D audio-driven character animation + FFmpeg",
            "git_commit": "a4c8364",
            "resource_governor_profile": None,
            "visual_assessment": "Approved in SAVED_VIDEOS.md; smooth lip-sync and crisp twist hold.",
            "known_failures": [],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0 Kokoro/Whisper + original 2D vector art)",
            "parent_ref": "midnight-mirror-001",
        },
        {
            "path": out / "last-signal-001" / "final.mp4",
            "meta_path": out / "last-signal-001" / "render_metadata.json",
            "experiment_name": "Last Signal FLUX1 Story Cut",
            "result": "Prototype",
            "tag_secondary": "FLUX1 Schnell",
            "objective": "Test rapid multi-cut storytelling mixing local MLX FLUX.1 Schnell stills with animated smartphone UI.",
            "method": "5 local MLX FLUX.1 Schnell q4 dark-anime stills + 4 animated smartphone UI scenes + rain/shake/flicker FX + synthesized SFX + Kokoro-82M (am_michael).",
            "result_summary": "11/11 automated QA passed (29.9s, 8.12 MB, -15.0 LUFS) in 28.68s assembly time.",
            "known_limitations": "Character face/outfit varies slightly across FLUX.1 Schnell shots without edit-reference locking.",
            "model_and_version": "mflux-community/flux-1-schnell-mflux-q4 + hexgrad/Kokoro-82M",
            "rendering_method": "Story-Cut engine (MLX FLUX.1 + animated UI + FFmpeg FX)",
            "git_commit": "a4c8364",
            "resource_governor_profile": None,
            "visual_assessment": "Fast moody cuts and readable phone UI; weaker cross-shot character consistency than FLUX.2 edit.",
            "known_failures": ["Cross-shot character drift (resolved later in Red Door via flux2-edit)"],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
            "parent_ref": None,
        },
        {
            "path": out / "sleep-kiosk-001" / "final.mp4",
            "meta_path": out / "sleep-kiosk-001" / "render_metadata.json",
            "experiment_name": "Sleep Kiosk Cartoon Fable",
            "result": "Prototype",
            "tag_secondary": "Cartoon Engine",
            "objective": "Evaluate hybrid photoreal MLX night backgrounds paired with a 30 FPS vector character (Mina) and neon kiosk UI.",
            "method": "3 FLUX.1 Schnell q4 night backgrounds (512x896) + procedural vector character Mina with lip-sync + neon Sleep Pawn kiosk + Kokoro-82M (af_heart).",
            "result_summary": "11/11 automated QA passed (24.67s, 13.36 MB, -14.2 LUFS) in 59.69s assembly time.",
            "known_limitations": "Vector character style contrasts sharply with photorealistic AI backgrounds.",
            "model_and_version": "mflux-community/flux-1-schnell-mflux-q4 + hexgrad/Kokoro-82M (af_heart)",
            "rendering_method": "Cartoon-Fable engine (vector lip-sync + MLX bgs + FFmpeg)",
            "git_commit": "a4c8364",
            "resource_governor_profile": None,
            "visual_assessment": "Clean lip-sync and punchy neon fable styling; 10 rapid cuts.",
            "known_failures": [],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
            "parent_ref": None,
        },
        {
            "path": out / "_parallax_demo" / "compare_flat_vs_25d.mp4",
            "meta_path": None,
            "experiment_name": "Depth Parallax vs Flat Zoom",
            "result": "Comparison",
            "tag_secondary": "Depth Parallax",
            "objective": "Compare legacy flat 2D zoompan against Depth-Anything-V2-Small 2.5D parallax with depth-split rain.",
            "method": "Side-by-side 1080x960 render: left = flat 2D zoom, right = Depth-Anything-V2-Small-hf MPS depth map + OpenCV remap + rain behind/front of subject.",
            "result_summary": "Clear visible foreground/background separation and depth-layered rain on right panel.",
            "known_limitations": "No audio stream; slight edge stretching at extreme depth discontinuities.",
            "model_and_version": "depth-anything/Depth-Anything-V2-Small-hf",
            "rendering_method": "MPS depth estimation + OpenCV sub-pixel remap",
            "git_commit": "7dcb164",
            "resource_governor_profile": None,
            "visual_assessment": "Demonstrates measurable 3D shift vs flat zoom.",
            "known_failures": [],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0 Depth-Anything-V2-Small)",
            "parent_ref": None,
        },
        {
            "path": out / "red-door-001" / "final.mp4",
            "meta_path": out / "red-door-001" / "render_metadata.json",
            "experiment_name": "Red Door FLUX2 Consistency",
            "result": "Passed",
            "tag_secondary": "FLUX2",
            "objective": "Prove multi-shot anime character consistency using FLUX.2 Klein 4B + flux2-edit combined with 2.5D parallax.",
            "method": "5 consistent Hero Ren shots (flux2-klein-4b q4 + flux2-edit) with Depth-Anything-V2 parallax, depth-split rain, 3 UI cuts, Kokoro-82M (am_michael).",
            "result_summary": "11/11 automated QA passed (31.7s, 7.04 MB, -14.4 LUFS, 88/100 seamless loop) in 45.07s assembly time.",
            "known_limitations": "Camera motion limited to 2.5D parallax; no full-body locomotion.",
            "model_and_version": "mflux-community/flux2-klein-4b-mflux-q4 + Depth-Anything-V2-Small-hf + Kokoro-82M",
            "rendering_method": "Story-Cut + flux2-edit consistency + 2.5D parallax",
            "git_commit": "12a4e4e",
            "resource_governor_profile": None,
            "visual_assessment": "Consistent Hero Ren design across shots, readable pill captions, strong seamless loop.",
            "known_failures": [],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
            "parent_ref": "last-signal-001",
        },
        {
            "path": out / "midnight-platform-001" / "final.mp4",
            "meta_path": out / "midnight-platform-001" / "render_metadata.json",
            "experiment_name": "Midnight Platform Cutout Loop",
            "result": "Passed",
            "tag_secondary": "Cutout Compositing",
            "objective": "Validate offline Depth-Anything cutout text-behind-hero compositing, IR hallway reverb SFX, and seamless loop verification.",
            "method": "7 cuts with flux2-edit Hero Ren, multi-plane kinetic title behind foreground cutout (Depth-Anything MPS fallback), hallway_hum IR reverb + 7 SFX cues.",
            "result_summary": "11/11 automated QA passed (26.57s, 6.70 MB, -14.5 LUFS, 94/100 SEAMLESS loop) in 228.38s.",
            "known_limitations": "BiRefNet ONNX was only partially cached (10 MB), so cutout used Depth-Anything fallback.",
            "model_and_version": "mflux-community/flux2-klein-4b-mflux-q4 + Depth-Anything-V2-Small-hf + Kokoro-82M",
            "rendering_method": "Story-Cut + offline cutout text-behind-hero + procedural IR SFX",
            "git_commit": "3de0002",
            "resource_governor_profile": None,
            "visual_assessment": "Crisp foreground separation, strong 94/100 loop, clean cover hook.",
            "known_failures": ["BiRefNet_lite-ONNX slow download forced Depth-Anything fallback"],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
            "parent_ref": "red-door-001",
        },
        {
            "path": out / "anime-physics-demo-001" / "raw_kaggle" / "shot01_rooftop_leap.mp4",
            "meta_path": None,
            "experiment_name": "LTX 095 Rooftop Leap Raw",
            "result": "Failed",
            "tag_secondary": "LTX Video",
            "objective": "Test open-weight image-to-video anime jumping/sprinting physics on free Kaggle Tesla T4 GPU.",
            "method": "Lightricks/LTX-Video-0.9.5 (2B DiT, bfloat16, enable_model_cpu_offload, 24 steps, 512x832, 49 frames @ 24fps) from waist-up Hero Ren portrait.",
            "result_summary": "Kernel completed with zero OOM/NaN after fixing generator device='cuda', but character melted after ~0.4s.",
            "known_limitations": "Severe temporal warping/smearing; 2B model cannot invent legs/full-body vaulting from a static portrait.",
            "model_and_version": "Lightricks/LTX-Video-0.9.5 (2B)",
            "rendering_method": "Kaggle Tesla T4 headless diffusers LTXImageToVideoPipeline",
            "git_commit": "1f00859",
            "resource_governor_profile": None,
            "visual_assessment": "Failed visual QA: frames collapse into abstract paint smears after ~0.4s.",
            "known_failures": ["Character anatomy melted after ~0.4s", "Static portrait lacked legs for vaulting prompt"],
            "license_status": "HOLD_CUSTOM_LICENSE (Lightricks custom open-weights license)",
            "parent_ref": None,
            "flags": ["unclear_license"],
        },
        {
            "path": out / "anime-physics-demo-001" / "raw_kaggle" / "shot02_landing_punch.mp4",
            "meta_path": None,
            "experiment_name": "LTX 095 Landing Punch Raw",
            "result": "Failed",
            "tag_secondary": "LTX Video",
            "objective": "Test crouched landing + spinning punch anime combat physics on free Kaggle Tesla T4 GPU.",
            "method": "Lightricks/LTX-Video-0.9.5 (2B DiT, bfloat16, 24 steps, 512x832, 49 frames @ 24fps) from waist-up Hero Ren portrait.",
            "result_summary": "Rendered without OOM/NaN, but combat motion collapsed into abstract smears within ~0.35s.",
            "known_limitations": "Severe warping under extreme multi-action combat prompt.",
            "model_and_version": "Lightricks/LTX-Video-0.9.5 (2B)",
            "rendering_method": "Kaggle Tesla T4 headless diffusers LTXImageToVideoPipeline",
            "git_commit": "1f00859",
            "resource_governor_profile": None,
            "visual_assessment": "Failed visual QA: unrecognizable mid-action frames.",
            "known_failures": ["Severe anime anatomy collapse under high-motion combat prompt"],
            "license_status": "HOLD_CUSTOM_LICENSE (Lightricks custom open-weights license)",
            "parent_ref": "anime-physics-demo-001/raw_kaggle/shot01_rooftop_leap.mp4",
            "flags": ["unclear_license"],
        },
        {
            "path": out / "anime-physics-demo-001" / "fx_clips" / "shot01_rooftop_leap_fx.mp4",
            "meta_path": None,
            "experiment_name": "LTX 095 Leap Anime FX Pass",
            "result": "Partial",
            "tag_secondary": "Anime FX",
            "objective": "Verify local anime_fx.py finishing pass (animate-on-twos, speed lines, impact flash, SFX) on real I2V clip.",
            "method": "creatoros/anime_fx.py (12 FPS stepped holds -> 30 FPS, radial speed lines, 2-frame flash, letterbox, LEAP! stamp, procedural SFX).",
            "result_summary": "FX finishing pipeline succeeded cleanly (2.03s, 4.9 MB, 1080x1920), but source LTX clip remains melted.",
            "known_limitations": "Radial speed lines in v1 were too thick/continuous (later tightened); underlying LTX frames remain warped.",
            "model_and_version": "Lightricks/LTX-Video-0.9.5 + creatoros/anime_fx.py",
            "rendering_method": "Kaggle LTX-Video I2V + local NumPy/Pillow/FFmpeg anime_fx",
            "git_commit": "1f00859",
            "resource_governor_profile": "balanced_6gb",
            "visual_assessment": "FX overlays/timing crisp; source character animation remains melted.",
            "known_failures": ["Source LTX frames melted", "v1 speed lines too dense"],
            "license_status": "HOLD_CUSTOM_LICENSE (Lightricks custom open-weights license)",
            "parent_ref": "anime-physics-demo-001/raw_kaggle/shot01_rooftop_leap.mp4",
            "flags": ["unclear_license"],
        },
        {
            "path": out / "anime-physics-demo-001" / "fx_clips" / "shot02_landing_punch_fx.mp4",
            "meta_path": None,
            "experiment_name": "LTX 095 Punch Anime FX Pass",
            "result": "Partial",
            "tag_secondary": "Anime FX",
            "objective": "Verify anime_fx.py combat impact flashes, shake, and BAM! burst stamp on Kaggle I2V punch clip.",
            "method": "creatoros/anime_fx.py (12 FPS stepped holds -> 30 FPS, radial speed lines, double impact flash, letterbox, BAM! stamp, procedural SFX).",
            "result_summary": "FX finishing succeeded cleanly (2.03s, 5.23 MB, 1080x1920), but source LTX clip remains melted.",
            "known_limitations": "Underlying LTX combat motion unusable; thick v1 speed lines.",
            "model_and_version": "Lightricks/LTX-Video-0.9.5 + creatoros/anime_fx.py",
            "rendering_method": "Kaggle LTX-Video I2V + local NumPy/Pillow/FFmpeg anime_fx",
            "git_commit": "1f00859",
            "resource_governor_profile": "balanced_6gb",
            "visual_assessment": "Impact flash and audio timing work; underlying visuals fail quality bar.",
            "known_failures": ["Source LTX frames melted", "v1 speed lines too dense"],
            "license_status": "HOLD_CUSTOM_LICENSE (Lightricks custom open-weights license)",
            "parent_ref": "anime-physics-demo-001/raw_kaggle/shot02_landing_punch.mp4",
            "flags": ["unclear_license"],
        },
        {
            "path": out / "anime-physics-demo-001" / "final.mp4",
            "meta_path": out / "anime-physics-demo-001" / "render_metadata.json",
            "experiment_name": "LTX 2B Anime Combat Test",
            "result": "Failed",
            "tag_secondary": "LTX Video",
            "objective": "Prove end-to-end zero-cost Kaggle T4 I2V -> local anime_fx.py stitching pipeline for anime combat.",
            "method": "Concatenated shot01 + shot02 finished via anime_fx.py after Kaggle LTX-Video-0.9.5 (2B) T4 inference.",
            "result_summary": "Technical pipeline passed 11/11 QA (4.1s, 8.41 MB, -17.1 LUFS), but visual quality FAILED due to LTX 2B melting.",
            "known_limitations": "Not shippable visually; led to hybrid Kling/Google Flow First+Last-Frame workflow. LTX-0.9.7-distilled (13B) also OOM'd on single T4 by 128 MB.",
            "model_and_version": "Lightricks/LTX-Video-0.9.5 (2B)",
            "rendering_method": "Kaggle Tesla T4 I2V + local anime_fx.py + FFmpeg concat",
            "git_commit": "1f00859",
            "resource_governor_profile": "balanced_6gb",
            "visual_assessment": "Failed visual QA: character melts into abstract smears after ~0.4s in both shots.",
            "known_failures": ["LTX 2B melts fast 2D anime combat", "Prior LTX 13B attempt OOM'd single T4 by 128 MB", "v1 NaN in audio env fixed via np.maximum"],
            "license_status": "HOLD_CUSTOM_LICENSE (Lightricks custom open-weights license)",
            "parent_ref": "anime-physics-demo-001/raw_kaggle/shot01_rooftop_leap.mp4",
            "flags": ["unclear_license"],
        },
        {
            "path": out / "one-hour-ring-001" / "final.mp4",
            "meta_path": out / "one-hour-ring-001" / "render_metadata.json",
            "experiment_name": "One Hour Ring Cosmic Anime",
            "result": "Prototype",
            "tag_secondary": "Eco Cap",
            "objective": "Validate full overnight 100%-local eco_4gb pipeline (cool/silent M4) with 3 distinct Kokoro voices, radio EQ, custom score, and Twin-Clock HUD.",
            "method": "8 consistent Makoto Shinkai cosmic anime stills (flux2-klein-4b + flux2-edit under eco_4gb 4.0 GB cap), Depth-Anything-V2 parallax, 3 Kokoro voices (af_heart, am_puck, bm_george), radio EQ, FFT-reverb organ/clock score, Twin-Clock HUD, Whisper captions.",
            "result_summary": "11/11 QA passed (50.83s, 15.8 MB, -14.4 LUFS, 75/100 GOOD loop w/ 0.986 visual match). Stayed thermal=cool, mem_pressure=1 throughout.",
            "known_limitations": "Whisper tiny.en initially misread 'Mira' as 'Myra' (patched & remuxed); total render/assembly time not written to metadata JSON (observed ~19m48s across logs).",
            "model_and_version": "mflux-community/flux2-klein-4b-mflux-q4 + Depth-Anything-V2-Small-hf + hexgrad/Kokoro-82M",
            "rendering_method": "eco_4gb local M4 FLUX.2 edit + 2.5D parallax + Twin-Clock HUD + multi-voice score",
            "git_commit": "1f00859",
            "resource_governor_profile": "eco_4gb",
            "visual_assessment": "Strong cross-shot character/window continuity, crisp golden-amber aesthetics, clean HUD and fixed 'Mira' captions.",
            "known_failures": ["Whisper 'Myra' transcription typo fixed via post-replace remux"],
            "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
            "parent_ref": "midnight-platform-001",
        },
    ]

    archived_ids_by_path: dict[str, str] = {}
    archived: list[dict] = []
    duplicates: list[dict] = []
    missing_sources: list[str] = []
    missing_metadata_notes: list[dict] = []
    licensing_holds: list[dict] = []

    for item in curated:
        p = item["path"]
        if not p.is_file():
            missing_sources.append(str(p))
            continue
        meta_json = _read_json_safe(item["meta_path"]) if item.get("meta_path") else None
        qa = meta_json.get("qa") if isinstance(meta_json, dict) else None
        render_dur = meta_json.get("total_pipeline_seconds") if isinstance(meta_json, dict) else None
        parent_id = archived_ids_by_path.get(item["parent_ref"]) if item.get("parent_ref") else None
        if item.get("parent_ref") and parent_id is None:
            # Handle project-name shorthand
            parent_id = archived_ids_by_path.get(str(out / item["parent_ref"] / "final.mp4"))

        res = archive_experiment(
            p,
            experiment_name=item["experiment_name"],
            result=item["result"],
            tag_secondary=item["tag_secondary"],
            objective=item["objective"],
            method=item["method"],
            result_summary=item["result_summary"],
            known_limitations=item["known_limitations"],
            model_and_version=item["model_and_version"],
            rendering_method=item["rendering_method"],
            git_commit=item["git_commit"],
            render_duration_s=render_dur,
            peak_memory_gb=None,  # Not measured in saved metadata -> strictly null!
            resource_governor_profile=item["resource_governor_profile"],
            qa_results=qa,
            visual_assessment=item["visual_assessment"],
            known_failures=item["known_failures"],
            license_status=item["license_status"],
            parent_experiment_id=parent_id,
            flags=item.get("flags"),
            archive_dir=root,
        )
        if res["status"] == "archived":
            eid = res["experiment_id"]
            archived_ids_by_path[str(p.relative_to(out))] = eid
            archived_ids_by_path[str(p)] = eid
            m = res["metadata"]
            archived.append(m)
            missing_fields = [k for k in ("render_duration_s", "peak_memory_gb", "resource_governor_profile", "qa_results") if m.get(k) is None]
            if missing_fields:
                missing_metadata_notes.append({"experiment_id": eid, "missing": missing_fields})
            if "unclear_license" in m["flags"] or "non_commercial" in m["flags"]:
                licensing_holds.append({"experiment_id": eid, "title": m["youtube_title"], "license_status": m["license_status"]})
        elif res["status"] == "duplicate_skipped":
            duplicates.append(res)

    # Scan ALL MP4s under output/ + repo root to report duplicates, excluded brands, third-party refs & fragments
    excluded_brand: list[str] = []
    third_party_flagged: list[str] = []
    fragment_skipped: list[str] = []
    discovered_all: list[str] = []

    known_hashes = {e["sha256"]: e["experiment_id"] for e in _load_index(paths["index_json"])["entries"]}
    curated_paths = {str(it["path"].resolve()) for it in curated}

    for mp4 in sorted(ROOT_DIR.glob("*.mp4")):
        discovered_all.append(str(mp4.relative_to(ROOT_DIR)))
        third_party_flagged.append(f"{mp4.name} (repo-root reference video — origin/license unverified, flagged & excluded)")

    for mp4 in sorted(out.rglob("*.mp4")):
        rel = mp4.relative_to(out).as_posix()
        discovered_all.append(f"output/{rel}")
        if str(mp4.resolve()) in curated_paths:
            continue
        if is_excluded_brand_path(mp4):
            excluded_brand.append(f"output/{rel}")
            continue
        dig = sha256_file(mp4)
        if dig in known_hashes:
            duplicates.append({"source": f"output/{rel}", "duplicate_of": known_hashes[dig], "sha256": dig})
            continue
        fragment_skipped.append(f"output/{rel}")

    summary = get_sandbox_summary(root)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "archive_dir": str(root),
        "videos_discovered_total": len(discovered_all),
        "videos_archived_new": len(archived),
        "videos_in_archive_total": summary["count"],
        "duplicates_skipped": duplicates,
        "excluded_brand_content": excluded_brand,
        "excluded_brand_count": len(excluded_brand),
        "third_party_flagged": third_party_flagged,
        "intermediate_fragments_not_archived": len(fragment_skipped),
        "intermediate_fragments_sample": fragment_skipped[:15],
        "licensing_restrictions": licensing_holds,
        "missing_metadata": missing_metadata_notes,
        "missing_curated_sources": missing_sources,
        "total_archive_size_mb": summary["total_size_mb"],
    }

    _atomic_write_text(paths["reports"] / "migration_report.json", json.dumps(report, indent=2) + "\n")

    md = [
        "# Render Sandbox — Initial Migration Report",
        "",
        f"- **Archive location:** `{root}`",
        f"- **Generated at (UTC):** `{report['generated_at']}`",
        f"- **Videos discovered (output/ + repo root):** **{report['videos_discovered_total']}**",
        f"- **Videos archived (new this run):** **{report['videos_archived_new']}** (total in index: **{report['videos_in_archive_total']}**)",
        f"- **Duplicate videos skipped (SHA-256 match):** **{len(duplicates)}**",
        f"- **Excluded brand-specific content (WitLap / Pip / Ash & Thunder):** **{len(excluded_brand)}**",
        f"- **Flagged third-party / unverified root videos (NOT archived):** **{len(third_party_flagged)}**",
        f"- **Per-shot build fragments / `.cache` clips skipped:** **{len(fragment_skipped)}**",
        f"- **Total archive size:** **{summary['total_size_mb']} MB**",
        "",
        "## Archived Experiments",
        "",
        "| ID | YouTube Title | Tags | Duration | Size | License | Upload Policy |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for e in _load_index(paths["index_json"])["entries"]:
        dur_s = f"{e['video_duration_s']}s" if e.get("video_duration_s") is not None else "null"
        sz_mb = round((e.get("file_size_bytes") or 0) / (1024 * 1024), 2)
        md.append(f"| `{e['experiment_id']}` | {e['youtube_title']} | `{', '.join(e['tags'])}` | {dur_s} | {sz_mb} MB | {e['license_status']} | **{e['upload_policy']}** |")

    md.extend([
        "",
        "## Duplicate Videos Skipped (SHA-256)",
        "",
    ])
    for d in duplicates:
        md.append(f"- `{d.get('source')}` → matches `{d.get('duplicate_of') or d.get('experiment_id')}` (`{str(d.get('sha256'))[:12]}…`)")
    if not duplicates:
        md.append("- None")

    md.extend(["", "## Flagged Third-Party / Root Reference Videos (Not Archived)", ""])
    for t in third_party_flagged:
        md.append(f"- {t}")

    md.extend(["", "## Licensing Restrictions (Marked HOLD)", ""])
    for lh in licensing_holds:
        md.append(f"- `{lh['experiment_id']}` — {lh['title']} (`{lh['license_status']}`)")
    if not licensing_holds:
        md.append("- None")

    md.extend(["", "## Missing Metadata Fields (Stored as `null`)", ""])
    for mm in missing_metadata_notes:
        md.append(f"- `{mm['experiment_id']}`: `{', '.join(mm['missing'])}`")

    md.extend(["", "## Excluded Brand-Specific Content", ""])
    for ex in excluded_brand:
        md.append(f"- `{ex}`")

    _atomic_write_text(paths["reports"] / "migration_report.md", "\n".join(md) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="CreatorOS Render Sandbox Archive CLI")
    p.add_argument("--archive-dir", default=None, help="Override Render Sandbox directory path.")
    p.add_argument("--migrate", action="store_true", help="Run initial scan & migration of existing outputs.")
    p.add_argument("--status", action="store_true", help="Print archive summary JSON.")
    args = p.parse_args()

    if args.migrate:
        rep = run_initial_migration(args.archive_dir)
        print(json.dumps({
            "archive_dir": rep["archive_dir"],
            "discovered": rep["videos_discovered_total"],
            "archived_new": rep["videos_archived_new"],
            "duplicates_skipped": len(rep["duplicates_skipped"]),
            "excluded_brand": rep["excluded_brand_count"],
            "third_party_flagged": len(rep["third_party_flagged"]),
            "fragments_skipped": rep["intermediate_fragments_not_archived"],
            "total_size_mb": rep["total_archive_size_mb"],
        }, indent=2))
        return
    print(json.dumps(get_sandbox_summary(args.archive_dir), indent=2)[:2000])


if __name__ == "__main__":
    main()

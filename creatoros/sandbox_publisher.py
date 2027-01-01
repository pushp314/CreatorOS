"""CreatorOS — Render Sandbox Automated Publication Adapter (`sandbox_publisher.py`).

Bridges local CreatorOS experimental renders to the verified Google Drive archive consumed by
the existing Google Apps Script (`codev1.gs`) automation WITHOUT touching YouTube APIs,
Apps Script triggers, OAuth tokens, or unrelated brand pipelines.

Verified Google Drive destinations (checked live against `codev1.gs` & Drive API):
    Parent (Render Sandbox): 1pCM0cB8GeD6gcdmR_F96fUX0Q9zrczcF
    Videos/:                 1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-
    Metadata/:               1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl

Expected YouTube channel (handled strictly by Apps Script, NEVER by this module):
    Render Sandbox (UCH8nXynqz5PSXkJ3hi_JsUg)

Lifecycle states reported explicitly (never conflates Drive sync with YouTube publication):
    GENERATED -> VALIDATED -> SYNCED -> QUEUED -> PUBLISHED | HELD
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from creatoros.qa import run_qa
from creatoros.render_sandbox import (
    _atomic_write_text,
    _load_index,
    _sandbox_lock,
    _save_index,
    archive_experiment,
    ensure_sandbox_dirs,
    get_git_commit,
    get_sandbox_summary,
    is_excluded_brand_path,
    probe_video_info,
    resolve_sandbox_dir,
    sha256_file,
    validate_result,
    validate_tags,
)

DEFAULT_DRIVE_PARENT_ID = "1pCM0cB8GeD6gcdmR_F96fUX0Q9zrczcF"
DEFAULT_DRIVE_VIDEOS_FOLDER_ID = "1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-"
DEFAULT_DRIVE_METADATA_FOLDER_ID = "1bkPF3rKnOkmptDXOHOZU5frK5gLYqRbl"
DEFAULT_NON_PUBLISHABLE_ROOT_ID = "1EU4jNMlWmjVLDYp2yexYhwi5g7viXfF4"
DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID = "11vqPUCIUjAbG-LSOxtlHLYn4iHdMuoAe"
DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID = "1HFfHaxElR__4rNNkN-rh0BSC7ZSymyle"
EXPECTED_YOUTUBE_CHANNEL_ID = "UCH8nXynqz5PSXkJ3hi_JsUg"
EXPECTED_REPO_URL = "https://github.com/pushp314/creatoros"
EXPECTED_TAGLINE = "Render Sandbox — Build. Render. Break. Repeat."
SAFE_APPS_SCRIPT_MAX_BYTES = 45 * 1024 * 1024  # codev1.gs testPublicUpload() limit

# Extra brand exclusions beyond render_sandbox.EXCLUDED_BRAND_PREFIXES
EXTRA_EXCLUDED_BRAND_TOKENS = (
    "still-frame-alibi",
    "still_frame_alibi",
    "stillframealibi",
    "witlap",
    "pip-check",
    "ash-and-thunder",
)

# Exact 29 fields expected in RS-XXXX.json (verified against RS-0001..RS-0016 and codev1.gs)
REQUIRED_METADATA_FIELDS = (
    "experiment_id",
    "youtube_title",
    "result",
    "original_filename",
    "original_path",
    "archive_filename",
    "parent_experiment_id",
    "experiment_objective",
    "tags",
    "technical_description",
    "youtube_description",
    "model_and_version",
    "rendering_method",
    "git_commit",
    "render_duration_s",
    "video_duration_s",
    "peak_memory_gb",
    "resource_governor_profile",
    "qa_results",
    "visual_assessment",
    "known_failures",
    "license_status",
    "upload_policy",
    "flags",
    "sha256",
    "file_size_bytes",
    "created_at",
    "upload_status",
    "youtube_video_id",
)

# Verified license prefixes permitted for public Render Sandbox publication.
# NOTE: Non-monetization alone is NEVER proof of licensing compliance — each prefix requires
# verified primary-source license terms, attribution, and compliance with use restrictions.
VERIFIED_PUBLIC_LICENSE_PREFIXES = (
    "COMMERCIAL_SAFE",
    "NON_COMMERCIAL_PUBLIC_SAFE",
    "OPEN_RAIL_M_VERIFIED",
    "PUBLIC_RESEARCH_PERMITTED",
)

# No hardcoded model-ID holds remain after primary-source verification of
# Lightricks/LTX-Video-0.9.5 (`ltx-video-2b-v0.9.5.license.txt`, Open RAIL-M dated 2025-03-05,
# HF commit e58e28c39631af4d1468ee57a853764e11c1d37e). Unclear/unverified licenses remain held
# dynamically via `license_status`, `flags`, and mandatory Attachment A(e) disclosure checks.
POLICY_HELD_EXPERIMENT_IDS: frozenset[str] = frozenset()

VIDEO_ONLY_QA_CHECKS = (
    "has_video_stream",
    "video_codec_h264",
    "pixel_format_yuv420p",
    "resolution_match",
    "fps_match",
    "duration_in_range",
    "no_extended_black_frames",
)

ALLOWED_UPLOAD_POLICIES = frozenset({"ALLOW_PUBLIC", "READY", "HOLD"})

# Patterns that must NEVER appear in public descriptions or metadata payloads
SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ya29\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"(?i)(refresh_token|client_secret|access_token|api_key)\s*[:=]\s*\S+"),
)
PRIVATE_PATH_PATTERN = re.compile(r"(/Users/|/home/|C:\\Users\\)")

RS_ID_RE = re.compile(r"\b(RS-(\d{4,}))\b")

RunnerFn = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_rs_num(text: str) -> int | None:
    m = re.match(r"^RS-(\d+)", str(text).strip())
    return int(m.group(1)) if m else None


def is_excluded_any_brand(path: Path) -> bool:
    if is_excluded_brand_path(path):
        return True
    low = path.as_posix().lower()
    return any(tok in low for tok in EXTRA_EXCLUDED_BRAND_TOKENS)


def scan_public_text_for_leaks(text: str) -> list[str]:
    issues: list[str] = []
    if not text:
        return issues
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            issues.append(f"secret_pattern_match:{pat.pattern[:28]}")
    if PRIVATE_PATH_PATTERN.search(text):
        issues.append("private_filesystem_path_in_public_text")
    return issues


def append_publish_log(reports_dir: Path, event: str, payload: dict[str, Any]) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "publish_log.jsonl"
    record = {"timestamp": _utc_now(), "event": event, **payload}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path


@dataclass(frozen=True)
class DriveConfig:
    parent_id: str = DEFAULT_DRIVE_PARENT_ID
    videos_folder_id: str = DEFAULT_DRIVE_VIDEOS_FOLDER_ID
    metadata_folder_id: str = DEFAULT_DRIVE_METADATA_FOLDER_ID
    non_publishable_videos_folder_id: str = DEFAULT_NON_PUBLISHABLE_VIDEOS_FOLDER_ID
    non_publishable_metadata_folder_id: str = DEFAULT_NON_PUBLISHABLE_METADATA_FOLDER_ID


class GDriveClient:
    """Thin wrapper over bare `gdrive` CLI (no direct OAuth handling or credential reads)."""

    def __init__(self, runner: RunnerFn = _default_runner, config: DriveConfig | None = None) -> None:
        self._runner = runner
        self.config = config or DriveConfig()

    def check_available(self) -> tuple[bool, str]:
        try:
            proc = self._runner(["gdrive", "--version"])
        except FileNotFoundError:
            return False, "gdrive CLI not found on PATH"
        except Exception as exc:
            return False, f"gdrive check failed: {exc}"
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        return True, proc.stdout.strip()

    def _run_json(self, args: list[str]) -> Any:
        proc = self._runner(["gdrive", *args, "--json"])
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"gdrive {' '.join(args[:3])} failed: {msg}")
        return json.loads(proc.stdout)

    def verify_folders(self) -> dict[str, Any]:
        """Verify configured Videos and Metadata folder IDs exist and share the expected parent."""
        videos_info = self._run_json(["readonly", "info", self.config.videos_folder_id])
        meta_info = self._run_json(["readonly", "info", self.config.metadata_folder_id])
        if videos_info.get("mimeType") != "application/vnd.google-apps.folder":
            raise ValueError(f"Videos ID is not a folder: {self.config.videos_folder_id}")
        if meta_info.get("mimeType") != "application/vnd.google-apps.folder":
            raise ValueError(f"Metadata ID is not a folder: {self.config.metadata_folder_id}")
        v_parents = videos_info.get("parents") or []
        m_parents = meta_info.get("parents") or []
        if self.config.parent_id not in v_parents or self.config.parent_id not in m_parents:
            raise ValueError(
                f"Folder parent mismatch: videos_parents={v_parents}, metadata_parents={m_parents}, "
                f"expected={self.config.parent_id}"
            )
        if videos_info.get("name") != "Videos" or meta_info.get("name") != "Metadata":
            raise ValueError(
                f"Unexpected folder names: videos={videos_info.get('name')!r}, metadata={meta_info.get('name')!r}"
            )
        return {
            "parent_id": self.config.parent_id,
            "videos": {"id": videos_info["id"], "name": videos_info["name"], "url": videos_info.get("webViewLink")},
            "metadata": {"id": meta_info["id"], "name": meta_info["name"], "url": meta_info.get("webViewLink")},
        }

    def list_folder(self, folder_id: str, max_items: int = 500) -> list[dict[str, Any]]:
        data = self._run_json(["readonly", "ls", folder_id, "--max", str(max_items)])
        return data if isinstance(data, list) else []

    def upload_file(self, local_path: Path, parent_id: str, mime_type: str) -> dict[str, Any]:
        """Upload one local file to Google Drive and return parsed file metadata."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")
        proc = self._runner([
            "gdrive", "mutate", "upload", str(local_path),
            "--parent", parent_id,
            "--mime-type", mime_type,
            "--json",
        ])
        if proc.returncode != 0:
            raise RuntimeError(f"gdrive upload failed for {local_path.name}: {(proc.stderr or proc.stdout).strip()}")
        out = (proc.stdout or "").strip()
        # Support either JSON output or plain text containing a Drive file ID
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict) and parsed.get("id"):
                return parsed
        except json.JSONDecodeError:
            pass
        # Locate uploaded file explicitly in folder to retrieve verified ID, size, and URL
        matches = [f for f in self.list_folder(parent_id) if f.get("name") == local_path.name]
        if len(matches) != 1:
            raise RuntimeError(f"Post-upload verification expected 1 match for {local_path.name}, found {len(matches)}")
        return matches[0]

    def file_info(self, file_id: str) -> dict[str, Any]:
        return self._run_json(["readonly", "info", file_id])

    def update_file_in_place(self, file_id: str, local_path: Path, mime_type: str) -> dict[str, Any]:
        """Update an existing Google Drive file in-place (preserves ID/link, zero duplicates)."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot update from missing file: {local_path}")
        proc = self._runner([
            "gdrive", "mutate", "update", file_id, str(local_path),
            "--mime-type", mime_type, "--json",
        ])
        if proc.returncode != 0:
            raise RuntimeError(f"gdrive update failed for {file_id} ({local_path.name}): {(proc.stderr or proc.stdout).strip()}")
        return self.file_info(file_id)


def inspect_highest_experiment_num(
    archive_dir: Path | str | None = None,
    *,
    drive_client: GDriveClient | None = None,
) -> dict[str, Any]:
    """Determine highest RS-NNNN across local archive + (optional) Google Drive folders."""
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)
    idx = _load_index(paths["index_json"])

    local_nums: set[int] = set()
    for entry in idx.get("entries", []):
        n = _parse_rs_num(entry.get("experiment_id", ""))
        if n is not None:
            local_nums.add(n)
    for p in paths["videos"].glob("RS-*"):
        n = _parse_rs_num(p.name)
        if n is not None:
            local_nums.add(n)
    for p in paths["metadata"].glob("RS-*.json"):
        n = _parse_rs_num(p.name)
        if n is not None:
            local_nums.add(n)

    index_next = int(idx.get("next_id_num", 1))
    remote_nums: set[int] = set()
    remote_checked = False
    remote_error: str | None = None
    remote_videos: list[dict[str, Any]] = []
    remote_metadata: list[dict[str, Any]] = []

    if drive_client is not None:
        try:
            remote_videos = drive_client.list_folder(drive_client.config.videos_folder_id)
            remote_metadata = drive_client.list_folder(drive_client.config.metadata_folder_id)
            # Also scan Non_Publishable/ so moved RS-NNNN IDs are never reused
            np_items: list[dict[str, Any]] = []
            for fid in (
                drive_client.config.non_publishable_videos_folder_id,
                drive_client.config.non_publishable_metadata_folder_id,
            ):
                if fid:
                    try:
                        np_items.extend(drive_client.list_folder(fid))
                    except Exception:
                        pass
            for item in remote_videos + remote_metadata + np_items:
                n = _parse_rs_num(item.get("name", ""))
                if n is not None:
                    remote_nums.add(n)
            remote_checked = True
        except Exception as exc:
            remote_error = str(exc)

    all_nums = local_nums | remote_nums
    highest = max(all_nums) if all_nums else 0
    next_num = max(highest + 1, index_next)
    return {
        "highest_local": max(local_nums) if local_nums else 0,
        "highest_remote": max(remote_nums) if remote_nums else 0,
        "highest_overall": highest,
        "next_id_num": next_num,
        "next_experiment_id": f"RS-{next_num:04d}",
        "remote_checked": remote_checked,
        "remote_error": remote_error,
        "remote_video_names": [f.get("name") for f in remote_videos],
        "remote_metadata_names": [f.get("name") for f in remote_metadata],
    }


def validate_metadata_schema(meta: dict[str, Any], video_path: Path) -> list[str]:
    """Validate RS-XXXX.json compatibility with `codev1.gs` and Section 7/8/9 rules."""
    errors: list[str] = []
    missing = [k for k in REQUIRED_METADATA_FIELDS if k not in meta]
    if missing:
        errors.append(f"missing_fields:{','.join(missing)}")

    eid = str(meta.get("experiment_id") or "")
    if not re.fullmatch(r"RS-\d{4,}", eid):
        errors.append(f"invalid_experiment_id:{eid}")

    arc_name = str(meta.get("archive_filename") or "")
    if eid and not arc_name.startswith(f"{eid} - "):
        errors.append("archive_filename_id_mismatch")
    if video_path.name != arc_name:
        errors.append(f"video_filename_mismatch:{video_path.name}!={arc_name}")

    try:
        validate_result(str(meta.get("result") or ""))
    except ValueError as exc:
        errors.append(f"invalid_result:{exc}")

    try:
        validate_tags(meta.get("tags") or [])
    except ValueError as exc:
        errors.append(f"invalid_tags:{exc}")

    title = str(meta.get("youtube_title") or "")
    if not title.startswith(f"{eid} | ") or len(title) > 100:
        errors.append("invalid_youtube_title")

    desc = str(meta.get("youtube_description") or "")
    if EXPECTED_REPO_URL not in desc:
        errors.append("missing_repo_url_in_description")
    if EXPECTED_TAGLINE not in desc:
        errors.append("missing_tagline_in_description")

    for leak in scan_public_text_for_leaks(desc):
        errors.append(f"description_leak:{leak}")
    for leak in scan_public_text_for_leaks(json.dumps(meta.get("technical_description") or "")):
        errors.append(f"technical_description_leak:{leak}")

    policy = str(meta.get("upload_policy") or "")
    if policy not in ALLOWED_UPLOAD_POLICIES:
        errors.append(f"unsupported_upload_policy:{policy}")

    if meta.get("upload_status") != "not_uploaded" and meta.get("youtube_video_id") is None:
        errors.append(f"inconsistent_upload_status:{meta.get('upload_status')}")
    if meta.get("youtube_video_id") is not None and not re.fullmatch(r"[A-Za-z0-9_-]{11}", str(meta.get("youtube_video_id"))):
        errors.append("invalid_youtube_video_id_format")

    if not video_path.is_file():
        errors.append("missing_video_file")
        return errors

    actual_size = video_path.stat().st_size
    if actual_size <= 0:
        errors.append("empty_video_file")
    elif meta.get("file_size_bytes") != actual_size:
        errors.append(f"file_size_mismatch:meta={meta.get('file_size_bytes')}!=actual={actual_size}")

    actual_sha = sha256_file(video_path)
    if meta.get("sha256") != actual_sha:
        errors.append("sha256_mismatch")

    return errors


def evaluate_publication_eligibility(
    meta: dict[str, Any],
    video_path: Path,
    *,
    non_commercial_channel: bool = True,
    allow_silent_video_only: bool = True,
) -> tuple[bool, str, list[str]]:
    """Determine exact `upload_policy` (`READY` or `HOLD`) using verified license & QA rules.

    Allows verified public non-commercial licenses when `non_commercial_channel=True` without
    demanding commercial rights, while strictly refusing unclear/unverified/prohibited licenses
    (non-monetization alone is never accepted as proof of rights). Allows legitimately silent
    video-only model outputs when all 7 video checks pass and `allow_silent_video_only=True`.
    """
    reasons: list[str] = []

    schema_errors = validate_metadata_schema(meta, video_path)
    reasons.extend([e for e in schema_errors if not e.startswith("unsupported_upload_policy")])

    eid = str(meta.get("experiment_id") or "")
    if eid in POLICY_HELD_EXPERIMENT_IDS:
        reasons.append("explicit_policy_hold_list")

    if is_excluded_any_brand(video_path) or is_excluded_any_brand(Path(str(meta.get("original_path") or ""))):
        reasons.append("excluded_brand_content")

    lic = str(meta.get("license_status") or "").strip()
    if not any(lic.startswith(pref) for pref in VERIFIED_PUBLIC_LICENSE_PREFIXES):
        reasons.append(f"license_not_verified_for_public_release:{lic or 'EMPTY'}")
    if lic.startswith("NON_COMMERCIAL_PUBLIC_SAFE") and not non_commercial_channel:
        reasons.append("non_commercial_license_on_commercial_channel")

    # Open RAIL-M Attachment A(e) mandates express, intelligible machine-generated disclosure.
    if "open rail-m" in lic.lower() or "rail-m" in lic.lower():
        desc_low = str(meta.get("youtube_description") or "").lower()
        if not any(tok in desc_low for tok in ("ai-generated", "machine-generated", "machine generated", "synthetically generated")):
            reasons.append("missing_mandatory_machine_generated_disclosure")

    flags = meta.get("flags")
    if not isinstance(flags, list) or len(flags) > 0:
        reasons.append(f"unresolved_flags:{flags}")

    if video_path.is_file():
        size_bytes = video_path.stat().st_size
        if size_bytes > SAFE_APPS_SCRIPT_MAX_BYTES:
            reasons.append(f"exceeds_apps_script_45mb_limit:{size_bytes}")
        probe = probe_video_info(video_path)
        if probe["corrupted"]:
            reasons.append("ffprobe_corrupted_video")
    else:
        reasons.append("video_file_missing")

    qa = meta.get("qa_results")
    if not isinstance(qa, dict):
        reasons.append("qa_results_missing")
    elif qa.get("passed") is not True:
        checks = qa.get("checks") or {}
        has_audio = bool(checks.get("has_audio_stream"))
        video_only_ok = (
            allow_silent_video_only
            and not has_audio
            and all(bool(checks.get(k)) for k in VIDEO_ONLY_QA_CHECKS)
        )
        if not video_only_ok:
            failed_checks = [k for k, v in checks.items() if not v]
            reasons.append(f"qa_not_passed:{','.join(failed_checks) or 'false'}")

    if not str(meta.get("visual_assessment") or "").strip():
        reasons.append("visual_assessment_missing")

    eligible = len(reasons) == 0
    return eligible, ("READY" if eligible else "HOLD"), reasons


def _set_experiment_upload_policy(
    root: Path,
    experiment_id: str,
    new_policy: str,
    *,
    qa_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if new_policy not in ALLOWED_UPLOAD_POLICIES:
        raise ValueError(f"Unsupported upload_policy: {new_policy!r}")
    paths = ensure_sandbox_dirs(root)
    with _sandbox_lock(paths["lock"]):
        index = _load_index(paths["index_json"])
        target = next((e for e in index["entries"] if e.get("experiment_id") == experiment_id), None)
        if target is None:
            raise KeyError(f"Experiment not found in index: {experiment_id}")
        target["upload_policy"] = new_policy
        if qa_results is not None:
            target["qa_results"] = qa_results
        _atomic_write_text(paths["metadata"] / f"{experiment_id}.json", json.dumps(target, indent=2) + "\n")
        _save_index(paths, index)
        return target


def sync_experiment_to_drive(
    experiment_id: str,
    *,
    archive_dir: Path | str | None = None,
    drive_client: GDriveClient | None = None,
    dry_run: bool = True,
    allow_hold_sync: bool = False,
) -> dict[str, Any]:
    """Validate and safely transfer one experiment (`Metadata` FIRST, `Videos` SECOND) to Google Drive.

    Never uploads directly to YouTube, never overwrites existing remote files, and never
    transfers partially rendered or policy-held experiments unless `allow_hold_sync=True`.
    """
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)
    client = drive_client or GDriveClient()
    meta_path = paths["metadata"] / f"{experiment_id}.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    video_path = paths["videos"] / meta["archive_filename"]

    # Always re-evaluate eligibility live before exposing anything to Drive discovery
    eligible, computed_policy, reasons = evaluate_publication_eligibility(meta, video_path)
    meta_policy = str(meta.get("upload_policy") or "HOLD")
    effective_policy = meta_policy if (eligible and meta_policy in ("ALLOW_PUBLIC", "READY")) else "HOLD"
    if not eligible:
        reasons = list(dict.fromkeys(reasons))
    elif meta_policy not in ("ALLOW_PUBLIC", "READY"):
        reasons.append(f"metadata_upload_policy_is_{meta_policy}")

    status_stage = "VALIDATED" if eligible else "HELD"
    if effective_policy == "HOLD" and not allow_hold_sync:
        result = {
            "experiment_id": experiment_id,
            "lifecycle_state": "HELD",
            "eligible": eligible,
            "upload_policy": effective_policy,
            "reasons": reasons,
            "dry_run": dry_run,
            "synced": False,
            "local_video": str(video_path),
            "local_metadata": str(meta_path),
        }
        append_publish_log(paths["reports"], "sync_blocked_hold", result)
        return result

    ok, version_or_err = client.check_available()
    if not ok:
        result = {
            "experiment_id": experiment_id,
            "lifecycle_state": status_stage,
            "eligible": eligible,
            "upload_policy": effective_policy,
            "reasons": [f"drive_cli_unavailable:{version_or_err}"],
            "dry_run": dry_run,
            "synced": False,
            "local_video": str(video_path),
            "local_metadata": str(meta_path),
        }
        append_publish_log(paths["reports"], "sync_blocker", result)
        return result

    folder_info = client.verify_folders()
    remote_videos = client.list_folder(client.config.videos_folder_id)
    remote_meta = client.list_folder(client.config.metadata_folder_id)

    # Duplicate protection: refuse to overwrite any existing remote archive ID!
    dup_meta = [f for f in remote_meta if _parse_rs_num(f.get("name", "")) == _parse_rs_num(experiment_id)]
    dup_vid = [f for f in remote_videos if _parse_rs_num(f.get("name", "")) == _parse_rs_num(experiment_id)]
    if dup_meta or dup_vid:
        result = {
            "experiment_id": experiment_id,
            "lifecycle_state": "SYNCED" if (dup_meta and dup_vid) else "HELD",
            "eligible": eligible,
            "upload_policy": effective_policy,
            "reasons": ["remote_experiment_id_already_exists"],
            "existing_remote_metadata": [f.get("name") for f in dup_meta],
            "existing_remote_videos": [f.get("name") for f in dup_vid],
            "dry_run": dry_run,
            "synced": False,
            "local_video": str(video_path),
            "local_metadata": str(meta_path),
        }
        append_publish_log(paths["reports"], "sync_duplicate_skipped", result)
        return result

    if dry_run:
        result = {
            "experiment_id": experiment_id,
            "lifecycle_state": status_stage,
            "eligible": eligible,
            "upload_policy": effective_policy,
            "reasons": reasons,
            "dry_run": True,
            "synced": False,
            "planned_actions": [
                {"step": 1, "action": "upload_metadata", "file": meta_path.name, "parent_id": client.config.metadata_folder_id, "size_bytes": meta_path.stat().st_size},
                {"step": 2, "action": "upload_video", "file": video_path.name, "parent_id": client.config.videos_folder_id, "size_bytes": video_path.stat().st_size},
            ],
            "drive_folders": folder_info,
            "local_video": str(video_path),
            "local_metadata": str(meta_path),
        }
        append_publish_log(paths["reports"], "sync_dry_run", result)
        return result

    # Section 10 required order: Metadata JSON FIRST, then MP4 Video!
    meta_uploaded = client.upload_file(meta_path, client.config.metadata_folder_id, "application/json")
    meta_verified = client.file_info(meta_uploaded["id"])
    expected_meta_size = meta_path.stat().st_size
    if int(meta_verified.get("size", -1)) != expected_meta_size:
        raise RuntimeError(
            f"Remote metadata size mismatch for {meta_path.name}: "
            f"remote={meta_verified.get('size')} local={expected_meta_size}"
        )

    vid_uploaded = client.upload_file(video_path, client.config.videos_folder_id, "video/mp4")
    vid_verified = client.file_info(vid_uploaded["id"])
    expected_vid_size = video_path.stat().st_size
    if int(vid_verified.get("size", -1)) != expected_vid_size:
        raise RuntimeError(
            f"Remote video size mismatch for {video_path.name}: "
            f"remote={vid_verified.get('size')} local={expected_vid_size}"
        )

    receipt = {
        "experiment_id": experiment_id,
        "lifecycle_state": "SYNCED",
        "eligible": eligible,
        "upload_policy": effective_policy,
        "dry_run": False,
        "synced": True,
        "synced_at": _utc_now(),
        "local_video": str(video_path),
        "local_metadata": str(meta_path),
        "sha256_video": meta["sha256"],
        "remote_metadata": {
            "id": meta_verified["id"],
            "name": meta_verified.get("name"),
            "size_bytes": int(meta_verified["size"]),
            "md5Checksum": meta_verified.get("md5Checksum"),
            "url": meta_verified.get("webViewLink"),
        },
        "remote_video": {
            "id": vid_verified["id"],
            "name": vid_verified.get("name"),
            "size_bytes": int(vid_verified["size"]),
            "md5Checksum": vid_verified.get("md5Checksum"),
            "url": vid_verified.get("webViewLink"),
        },
        "expected_youtube_channel_id": EXPECTED_YOUTUBE_CHANNEL_ID,
        "youtube_upload_note": (
            "Apps Script handles discovery, Upload Manager queueing, and public YouTube upload. "
            "SYNCED does NOT mean QUEUED or PUBLISHED."
        ),
    }
    _atomic_write_text(paths["reports"] / f"{experiment_id}_transfer.json", json.dumps(receipt, indent=2) + "\n")
    append_publish_log(paths["reports"], "sync_completed", receipt)
    return receipt


def publish_experiment(
    source_video: Path | str,
    *,
    experiment_name: str,
    result: str,
    tag_secondary: str,
    objective: str,
    method: str,
    result_summary: str,
    known_limitations: str,
    model_and_version: str | None,
    rendering_method: str | None,
    license_status: str,
    visual_assessment: str | None,
    known_failures: list[str] | None = None,
    render_duration_s: float | None = None,
    peak_memory_gb: float | None = None,
    resource_governor_profile: str | None = None,
    parent_experiment_id: str | None = None,
    flags: list[str] | None = None,
    qa_results: dict[str, Any] | None = None,
    min_duration: float = 5.0,
    max_duration: float = 90.0,
    archive_dir: Path | str | None = None,
    drive_client: GDriveClient | None = None,
    dry_run: bool = True,
    sync_to_drive: bool = False,
) -> dict[str, Any]:
    """End-to-end post-render adapter: QA -> archive -> eligibility -> optional Drive sync."""
    src = Path(source_video).expanduser().resolve()
    if is_excluded_any_brand(src):
        return {
            "lifecycle_state": "HELD",
            "status": "excluded_brand",
            "source": str(src),
            "reason": "Excluded brand-specific content (WitLap/Pip/Ash & Thunder/Still Frame Alibi).",
        }
    root = resolve_sandbox_dir(archive_dir)
    paths = ensure_sandbox_dirs(root)
    client = drive_client or GDriveClient()

    # Check global highest ID across local + Drive before allocating
    id_info = inspect_highest_experiment_num(root, drive_client=client if (sync_to_drive or not dry_run) else None)
    if qa_results is None:
        qa_results = run_qa(src, min_duration=min_duration, max_duration=max_duration)

    if dry_run and not sync_to_drive:
        # Pure preview: do not mutate local archive
        preview_id = id_info["next_experiment_id"]
        append_publish_log(paths["reports"], "publish_dry_run_preview", {
            "preview_experiment_id": preview_id,
            "source": str(src),
            "qa_passed": qa_results.get("passed"),
            "license_status": license_status,
            "id_check": id_info,
        })
        return {
            "lifecycle_state": "VALIDATED" if qa_results.get("passed") else "GENERATED",
            "dry_run": True,
            "preview_experiment_id": preview_id,
            "id_check": id_info,
            "qa_results": qa_results,
        }

    # Ensure monotonic next_id_num reflects remote Drive too so we NEVER collide
    with _sandbox_lock(paths["lock"]):
        idx = _load_index(paths["index_json"])
        if id_info["next_id_num"] > int(idx.get("next_id_num", 1)):
            idx["next_id_num"] = id_info["next_id_num"]
            _save_index(paths, idx)

    arc = archive_experiment(
        src,
        experiment_name=experiment_name,
        result=result,
        tag_secondary=tag_secondary,
        objective=objective,
        method=method,
        result_summary=result_summary,
        known_limitations=known_limitations,
        model_and_version=model_and_version,
        rendering_method=rendering_method,
        git_commit=get_git_commit(),
        render_duration_s=render_duration_s,
        peak_memory_gb=peak_memory_gb,
        resource_governor_profile=resource_governor_profile,
        qa_results=qa_results,
        visual_assessment=visual_assessment,
        known_failures=known_failures,
        license_status=license_status,
        parent_experiment_id=parent_experiment_id,
        flags=flags,
        archive_dir=root,
    )
    if arc["status"] != "archived":
        append_publish_log(paths["reports"], "publish_archive_skipped", arc)
        return {"lifecycle_state": "HELD", **arc}

    eid = arc["experiment_id"]
    meta = arc["metadata"]
    video_path = paths["videos"] / meta["archive_filename"]
    eligible, policy, reasons = evaluate_publication_eligibility(meta, video_path)
    meta = _set_experiment_upload_policy(root, eid, policy)

    out: dict[str, Any] = {
        "experiment_id": eid,
        "lifecycle_state": "VALIDATED" if eligible else "HELD",
        "eligible": eligible,
        "upload_policy": policy,
        "reasons": reasons,
        "local_video": str(video_path),
        "local_metadata": str(paths["metadata"] / f"{eid}.json"),
        "metadata": meta,
    }
    if sync_to_drive:
        out["drive_sync"] = sync_experiment_to_drive(
            eid, archive_dir=root, drive_client=client, dry_run=dry_run
        )
        out["lifecycle_state"] = out["drive_sync"]["lifecycle_state"]
    append_publish_log(paths["reports"], "publish_completed", {
        "experiment_id": eid,
        "lifecycle_state": out["lifecycle_state"],
        "upload_policy": policy,
        "eligible": eligible,
        "reasons": reasons,
    })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="CreatorOS Render Sandbox Google Drive Publication Adapter")
    p.add_argument("--archive-dir", default=None, help="Override Render Sandbox directory.")
    p.add_argument("--inspect-ids", action="store_true", help="Inspect highest RS-NNNN across local & Drive.")
    p.add_argument("--validate", default="", metavar="RS-XXXX", help="Validate metadata & eligibility for one ID.")
    p.add_argument("--sync", default="", metavar="RS-XXXX", help="Sync one experiment to Google Drive (metadata first).")
    p.add_argument("--dry-run", action="store_true", help="Do not perform any mutating Drive uploads.")
    p.add_argument("--allow-hold-sync", action="store_true", help="Permit syncing HOLD-policy archive items.")
    args = p.parse_args()

    client = GDriveClient()
    if args.inspect_ids:
        print(json.dumps(inspect_highest_experiment_num(args.archive_dir, drive_client=client), indent=2))
        return
    if args.validate:
        root = resolve_sandbox_dir(args.archive_dir)
        paths = ensure_sandbox_dirs(root)
        mp = paths["metadata"] / f"{args.validate}.json"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        vp = paths["videos"] / meta["archive_filename"]
        ok, pol, reasons = evaluate_publication_eligibility(meta, vp)
        print(json.dumps({"experiment_id": args.validate, "eligible": ok, "computed_policy": pol, "current_policy": meta.get("upload_policy"), "reasons": reasons}, indent=2))
        return
    if args.sync:
        print(json.dumps(sync_experiment_to_drive(
            args.sync,
            archive_dir=args.archive_dir,
            drive_client=client,
            dry_run=args.dry_run,
            allow_hold_sync=args.allow_hold_sync,
        ), indent=2))
        return
    print(json.dumps(get_sandbox_summary(args.archive_dir), indent=2)[:2000])


if __name__ == "__main__":
    main()

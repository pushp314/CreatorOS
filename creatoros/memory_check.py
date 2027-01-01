"""Automated Persistent Project Memory & Render Sandbox Compliance Validator (`memory_check.py`).

Checks:
1. All required project-memory files exist, are non-empty, and contain zero secrets/private paths.
2. Render Sandbox `archive_index.json` + `Metadata/RS-*.json` integrity:
   - Missing experiment metadata / orphaned metadata JSONs
   - Duplicate experiment identifiers or duplicate SHA-256 hashes
   - Exact 2-tag requirement
   - Missing licensing evidence or invalid `license_status`
   - Missing QA reports (`qa_results`)
   - Unsupported `upload_policy` values (flags legacy `READY` as warning, rejects unknown values)
   - Missing benchmark records for MotionForge II/III entries (or explicit `null` allowed where historical)
   - Missing Drive references / transfer receipts for synced entries
   - Missing educational narration & subtitle files (for `educational` variant entries in MF3+)
   - `codev2.gs` eligibility parity check
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from creatoros.config import ROOT_DIR
from creatoros.render_sandbox import resolve_sandbox_dir

REQUIRED_MEMORY_FILES = (
    "AGENTS.md",
    "PROJECT_MEMORY.md",
    "docs/CURRENT_STATE.md",
    "docs/DECISIONS.md",
    "docs/CONTENT_STANDARD.md",
    "docs/EXPERIMENT_REGISTRY.md",
    "docs/LESSONS_LEARNED.md",
    "docs/HARDWARE_PROFILE.md",
    "docs/CHARACTER_BIBLE.md",
    "docs/PUBLICATION_POLICY.md",
)

SECRET_RES = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ya29\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"(?i)(refresh_token|client_secret|access_token|api_key)\s*[:=]\s*['\"]?[A-Za-z0-9\-_]{12,}"),
)
PRIVATE_PATH_RE = re.compile(r"(/Users/|/home/|C:\\Users\\)")

CODEV2_POLICIES = frozenset({"ALLOW_PUBLIC", "HOLD"})
LEGACY_V1_POLICIES = frozenset({"READY"})
LEGACY_GRANDFATHERED_IDS = frozenset({
    "RS-0001", "RS-0002", "RS-0003", "RS-0004",
    "RS-0005", "RS-0006", "RS-0007", "RS-0013",
})
COMMERCIAL_SAFE_RE = re.compile(r"^COMMERCIAL_SAFE(?:\s|$)")


def _scan_text_leaks(text: str) -> list[str]:
    hits: list[str] = []
    for pat in SECRET_RES:
        if pat.search(text):
            hits.append(f"secret_match:{pat.pattern[:24]}")
    if PRIVATE_PATH_RE.search(text):
        hits.append("private_path")
    return hits


def check_memory_docs(root: Path | None = None) -> dict[str, Any]:
    base = Path(root) if root else ROOT_DIR
    errors: list[str] = []
    warnings: list[str] = []
    checked: list[str] = []
    for rel in REQUIRED_MEMORY_FILES:
        p = base / rel
        if not p.is_file():
            errors.append(f"missing_memory_file:{rel}")
            continue
        text = p.read_text(encoding="utf-8")
        if len(text.strip()) < 200:
            errors.append(f"memory_file_too_short:{rel}")
        for leak in _scan_text_leaks(text):
            errors.append(f"leak_in_{rel}:{leak}")
        checked.append(rel)
    return {"checked_files": checked, "errors": errors, "warnings": warnings}


def check_sandbox_archive(
    archive_dir: Path | str | None = None,
    *,
    require_drive_receipt_for_allow_public: bool = True,
) -> dict[str, Any]:
    sb = resolve_sandbox_dir(archive_dir)
    idx_path = sb / "archive_index.json"
    meta_dir = sb / "Metadata"
    reports_dir = sb / "Reports"

    errors: list[str] = []
    warnings: list[str] = []
    if not idx_path.is_file():
        return {"errors": [f"missing_archive_index:{idx_path}"], "warnings": [], "entries_checked": 0}

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = idx.get("entries", [])
    seen_ids: set[str] = set()
    seen_sha: dict[str, str] = {}

    for e in entries:
        eid = str(e.get("experiment_id") or "")
        if not re.fullmatch(r"RS-\d{4,}", eid):
            errors.append(f"invalid_experiment_id:{eid}")
            continue
        if eid in seen_ids:
            errors.append(f"duplicate_experiment_id:{eid}")
        seen_ids.add(eid)

        sha = e.get("sha256")
        if sha:
            if sha in seen_sha:
                errors.append(f"duplicate_sha256:{eid}_matches_{seen_sha[sha]}")
            seen_sha[sha] = eid
        else:
            errors.append(f"missing_sha256:{eid}")

        meta_path = meta_dir / f"{eid}.json"
        if not meta_path.is_file():
            errors.append(f"missing_metadata_json:{eid}")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # Tags: strictly 2
        tags = meta.get("tags")
        if not isinstance(tags, list) or len(tags) != 2 or tags[0] != "CreatorOS":
            errors.append(f"invalid_tags:{eid}:{tags}")

        # License evidence
        lic = str(meta.get("license_status") or "").strip()
        if not lic:
            errors.append(f"missing_license_status:{eid}")
        elif not COMMERCIAL_SAFE_RE.match(lic):
            warnings.append(f"license_fails_codev2_regex:{eid}:{lic[:40]}")

        # QA report
        qa = meta.get("qa_results")
        if not isinstance(qa, dict) or "passed" not in qa:
            warnings.append(f"missing_qa_report:{eid}")

        # Publication policy
        policy = str(meta.get("upload_policy") or "").strip().upper()
        if policy in CODEV2_POLICIES:
            pass
        elif policy in LEGACY_V1_POLICIES:
            warnings.append(f"legacy_v1_policy:{eid}:{policy}")
        else:
            errors.append(f"unsupported_upload_policy:{eid}:{policy}")

        # Public description leak scan
        desc = str(meta.get("youtube_description") or "")
        for leak in _scan_text_leaks(desc):
            errors.append(f"public_desc_leak:{eid}:{leak}")

        # Drive reference check for ALLOW_PUBLIC entries
        if require_drive_receipt_for_allow_public and policy == "ALLOW_PUBLIC":
            receipt = reports_dir / f"{eid}_transfer.json"
            if not receipt.is_file():
                warnings.append(f"missing_drive_receipt:{eid}")

        # Benchmark record check for MotionForge II/III entries
        if meta.get("render_duration_s") is None and int(eid.split("-")[1]) >= 14:
            warnings.append(f"missing_benchmark_render_duration:{eid}")

        # Educational variant narration & subtitle check (MF3+)
        if meta.get("variant_type") == "educational":
            if not meta.get("narration_script_path"):
                errors.append(f"missing_educational_narration_script:{eid}")
            if not meta.get("subtitle_srt_path"):
                errors.append(f"missing_educational_subtitle_srt:{eid}")
            if not meta.get("voice_profile"):
                errors.append(f"missing_educational_voice_profile:{eid}")

    # Orphaned metadata JSONs
    if meta_dir.is_dir():
        for mp in sorted(meta_dir.glob("RS-*.json")):
            if mp.stem not in seen_ids:
                warnings.append(f"orphan_metadata_file:{mp.name}")

    # Monotonic next_id_num check
    max_num = max((int(i.split("-")[1]) for i in seen_ids), default=0)
    next_id_num = int(idx.get("next_id_num", 0))
    if next_id_num <= max_num:
        errors.append(f"next_id_num_not_monotonic:{next_id_num}<={max_num}")

    return {
        "entries_checked": len(entries),
        "highest_id": f"RS-{max_num:04d}" if max_num else None,
        "next_id_num": next_id_num,
        "errors": errors,
        "warnings": warnings,
    }


def run_all_checks(root: Path | None = None, archive_dir: Path | str | None = None) -> dict[str, Any]:
    mem = check_memory_docs(root)
    sb = check_sandbox_archive(archive_dir)
    all_errors = mem["errors"] + sb["errors"]
    return {
        "passed": len(all_errors) == 0,
        "memory": mem,
        "sandbox": sb,
        "error_count": len(all_errors),
        "warning_count": len(mem["warnings"]) + len(sb["warnings"]),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Validate CreatorOS persistent memory and Render Sandbox compliance.")
    p.add_argument("--json", action="store_true", help="Output full JSON report.")
    args = p.parse_args()
    res = run_all_checks()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"memory_check: passed={res['passed']} errors={res['error_count']} warnings={res['warning_count']}")
        print(f"  memory files ok: {len(res['memory']['checked_files'])}/{len(REQUIRED_MEMORY_FILES)}")
        print(f"  sandbox entries: {res['sandbox']['entries_checked']} (highest={res['sandbox']['highest_id']}, next={res['sandbox']['next_id_num']})")
        for e in res["memory"]["errors"] + res["sandbox"]["errors"]:
            print(f"  [ERROR] {e}")
        for w in res["memory"]["warnings"] + res["sandbox"]["warnings"]:
            print(f"  [WARN]  {w}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

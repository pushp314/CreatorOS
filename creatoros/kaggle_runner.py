"""Automated zero-cost Kaggle CLI GPU runner for CreatorOS (no browser clicking!).

Workflow:
  1. Ensure private dataset (<username>/creatoros-level2-bundle) exists/is updated.
  2. Push kernel (notebooks/kaggle_level2_portrait_musetalk.ipynb) onto free T4 x2 GPU.
  3. Poll `kaggle kernels status` until complete / error / timeout.
  4. Download level2_clips.zip via `kaggle kernels output`.
  5. Feed directly into `creatoros.level2_ingest` to render final.mp4 + 11/11 QA.

Uses only the official Kaggle API (<=30 free GPU hrs/week, NO credit card required).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from loguru import logger

from creatoros.config import ROOT_DIR
from creatoros.level2_ingest import ingest_and_render

KAGGLE_BIN = ROOT_DIR / ".venv-core" / "bin" / "kaggle"
DEFAULT_USERNAME = "pushp314"
DATASET_SLUG = "creatoros-level2-bundle"
KERNEL_SLUG = "creatoros-level2-musetalk"


class KaggleRunnerError(RuntimeError):
    def __init__(self, message: str, category: str = "generation_error"):
        super().__init__(message)
        self.category = category


def _kaggle_cmd(args: list[str], *, timeout: float = 180.0, check: bool = True) -> subprocess.CompletedProcess:
    exe = str(KAGGLE_BIN if KAGGLE_BIN.is_file() else (shutil.which("kaggle") or "kaggle"))
    proc = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, check=False)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if check and proc.returncode != 0:
        low = combined.lower()
        if "401" in low or "unauthorized" in low or "forbidden" in low:
            raise KaggleRunnerError(combined[-800:], category="auth_error")
        if "quota" in low or "limit" in low or "429" in low:
            raise KaggleRunnerError(combined[-800:], category="quota_exhausted")
        raise KaggleRunnerError(combined[-800:], category="unavailable")
    return proc


def check_credentials() -> dict:
    token_file = Path.home() / ".kaggle" / "access_token"
    legacy_file = Path.home() / ".kaggle" / "kaggle.json"
    has_token = token_file.is_file()
    has_legacy = legacy_file.is_file()
    if not (has_token or has_legacy):
        return {"ok": False, "reason": "missing ~/.kaggle/access_token or ~/.kaggle/kaggle.json"}
    proc = _kaggle_cmd(["datasets", "list", "-s", "mnist", "--page", "1"], check=False, timeout=30)
    ok = proc.returncode == 0
    return {
        "ok": ok,
        "auth_mode": "access_token" if has_token else "kaggle.json",
        "detail": (proc.stdout or proc.stderr).splitlines()[0] if (proc.stdout or proc.stderr) else "",
    }


def upload_or_update_dataset(bundle_dir: Path, username: str, slug: str = DATASET_SLUG) -> str:
    dataset_id = f"{username}/{slug}"
    meta_path = bundle_dir / "dataset-metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "title": "CreatorOS Level 2 Audio Bundle",
                "id": dataset_id,
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    exists = _kaggle_cmd(["datasets", "status", dataset_id], check=False, timeout=30)
    if exists.returncode == 0 and "not found" not in (exists.stdout + exists.stderr).lower():
        logger.info(f"Updating existing private Kaggle dataset: {dataset_id}")
        _kaggle_cmd(["datasets", "version", "-p", str(bundle_dir), "-m", "CreatorOS auto-update", "--dir-mode", "zip"], timeout=180)
    else:
        logger.info(f"Creating new private Kaggle dataset: {dataset_id}")
        _kaggle_cmd(["datasets", "create", "-p", str(bundle_dir), "--dir-mode", "zip"], timeout=180)
    return dataset_id


def prepare_kernel_dir(
    notebook_src: Path,
    work_dir: Path,
    username: str,
    dataset_id: str,
    kernel_slug: str = KERNEL_SLUG,
    accelerator: str = "NvidiaTeslaT4",
) -> str:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(notebook_src, work_dir / "notebook.ipynb")
    kernel_id = f"{username}/{kernel_slug}"
    (work_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_id,
                "title": kernel_slug,
                "code_file": "notebook.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "machine_shape": accelerator,
                "dataset_sources": [dataset_id],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return kernel_id


def run_level2_on_kaggle(
    *,
    username: str = DEFAULT_USERNAME,
    bundle_dir: Path = ROOT_DIR / "assets" / "level2_bundle",
    notebook_path: Path = ROOT_DIR / "notebooks" / "kaggle_level2_portrait_musetalk.ipynb",
    base_project: str = "midnight-mirror-001",
    out_project: str = "midnight-mirror-003-photoreal",
    poll_seconds: float = 20.0,
    max_wait_seconds: float = 2400.0,
    dry_run: bool = False,
) -> dict:
    staging = ROOT_DIR / "output" / "_kaggle_staging" / out_project
    kernel_dir = staging / "kernel"
    dl_dir = staging / "downloads"
    dataset_id = f"{username}/{DATASET_SLUG}"
    kernel_id = f"{username}/{KERNEL_SLUG}"

    if dry_run:
        prepare_kernel_dir(notebook_path, kernel_dir, username, dataset_id)
        return {
            "dry_run": True,
            "username": username,
            "dataset_id": dataset_id,
            "kernel_id": kernel_id,
            "bundle_dir": str(bundle_dir),
            "kernel_dir": str(kernel_dir),
            "auth": check_credentials(),
        }

    dataset_id = upload_or_update_dataset(bundle_dir, username)
    kernel_id = prepare_kernel_dir(notebook_path, kernel_dir, username, dataset_id)
    logger.info(f"Pushing kernel {kernel_id} to free Kaggle GPU (T4 x2)...")
    _kaggle_cmd(["kernels", "push", "-p", str(kernel_dir)], timeout=120)

    deadline = time.monotonic() + max_wait_seconds
    last_status = ""
    while time.monotonic() < deadline:
        proc = _kaggle_cmd(["kernels", "status", kernel_id], check=False, timeout=30)
        status_line = (proc.stdout + " " + proc.stderr).strip()
        if status_line != last_status:
            logger.info(f"Kaggle status: {status_line}")
            last_status = status_line
        low = status_line.lower()
        if "complete" in low:
            break
        if "error" in low or "cancel" in low or "failed" in low:
            raise KaggleRunnerError(f"Kernel terminated: {status_line}", category="generation_error")
        time.sleep(poll_seconds)
    else:
        raise KaggleRunnerError(f"Kernel timed out after {max_wait_seconds}s", category="timeout")

    dl_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading outputs to {dl_dir}...")
    _kaggle_cmd(["kernels", "output", kernel_id, "-p", str(dl_dir)], timeout=300)

    zip_path = dl_dir / "level2_clips.zip"
    if not zip_path.is_file():
        matches = sorted(dl_dir.glob("*.zip"))
        if not matches:
            raise KaggleRunnerError(f"level2_clips.zip not found in {dl_dir}", category="generation_error")
        zip_path = matches[0]

    return ingest_and_render(zip_path, base_project, out_project)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default=DEFAULT_USERNAME)
    parser.add_argument("--base-project", default="midnight-mirror-001")
    parser.add_argument("--out-project", default="midnight-mirror-003-photoreal")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-auth", action="store_true")
    args = parser.parse_args()

    if args.check_auth:
        print(json.dumps(check_credentials(), indent=2))
        return
    result = run_level2_on_kaggle(
        username=args.username,
        base_project=args.base_project,
        out_project=args.out_project,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

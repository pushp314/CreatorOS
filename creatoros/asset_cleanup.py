"""Reusable Asset Library promotion & safe leftover cleanup for CreatorOS.

Keeps permanent outputs (final.mp4, thumbnail.jpg, subtitles.srt, render_metadata.json,
project.json, SAVED_VIDEOS.md) 100% untouched. Promotes great generated MLX plates/backgrounds
into assets/library/ so future Shorts can reuse them in 0 seconds. Purges only safe disposable
build leftovers (clips/, intermediate wavs, staging dirs, and explicitly approved dead caches).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from loguru import logger

from creatoros.config import OUTPUT_DIR, ROOT_DIR

LIBRARY_DIR = ROOT_DIR / "assets" / "library"
LIBRARY_INDEX = LIBRARY_DIR / "index.json"

# Protected files inside every output/<project>/ folder
PROTECTED_FILENAMES = {
    "final.mp4",
    "thumbnail.jpg",
    "subtitles.srt",
    "subtitles.ass",
    "alignment.json",
    "render_metadata.json",
    "project.json",
    "script.txt",
}

# Known optional abandoned/unused caches from earlier rejected experiments (safe opt-in delete)
DEAD_EXPERIMENT_PATHS = [
    ("research", ROOT_DIR / "research", "Temporary upstream research clones (not needed at runtime)"),
    (".venv-mlx", ROOT_DIR / ".venv-mlx", "Unused MuseTalk/LivePortrait MLX venv"),
    ("hf:FasterLivePortrait-MLX", Path.home() / ".cache/huggingface/hub/models--ivanfioravanti--FasterLivePortrait-MLX-weights", "Unused Chinese-trained lip-sync weights"),
    ("output/m1_benchmark", OUTPUT_DIR / "m1_benchmark", "Old M1 voice benchmark clips"),
    ("output/_kaggle_staging", OUTPUT_DIR / "_kaggle_staging", "Empty old Kaggle staging dir"),
]


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _fmt_mb(n_bytes: int) -> float:
    return round(n_bytes / (1024 * 1024), 2)


def _load_index() -> list[dict]:
    if not LIBRARY_INDEX.is_file():
        return []
    try:
        return json.loads(LIBRARY_INDEX.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_index(items: list[dict]) -> None:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_INDEX.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def list_library_assets() -> list[dict]:
    items = _load_index()
    valid = [it for it in items if (ROOT_DIR / it["rel_path"]).is_file()]
    if len(valid) != len(items):
        _save_index(valid)
    return valid


def promote_project_visuals(project_name: str, *, category: str = "auto") -> list[dict]:
    """Copy generated MLX images/backgrounds from output/<project>/ into reusable assets/library/."""
    proj_dir = OUTPUT_DIR / project_name
    if not proj_dir.is_dir():
        return []
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    known_hashes = {it["sha1"] for it in index}
    added: list[dict] = []

    candidates: list[tuple[Path, str]] = []
    for sub, kind in (("backgrounds", "background"), ("visuals", "story_still")):
        d = proj_dir / sub
        if d.is_dir():
            for p in sorted(d.glob("*.png")):
                candidates.append((p, kind))

    for src, kind in candidates:
        raw = src.read_bytes()
        sha1 = hashlib.sha1(raw).hexdigest()[:12]
        if sha1 in known_hashes:
            continue
        dest_name = f"{project_name}__{src.stem}_{sha1}.png"
        dest = LIBRARY_DIR / dest_name
        shutil.copy2(src, dest)

        meta_file = src.with_suffix(".meta.json")
        prompt = ""
        if meta_file.is_file():
            try:
                prompt = str(json.loads(meta_file.read_text(encoding="utf-8")).get("prompt", ""))
            except Exception:
                pass

        entry = {
            "id": f"{src.stem}_{sha1[:6]}",
            "name": f"{project_name} / {src.stem}",
            "kind": kind if category == "auto" else category,
            "source_project": project_name,
            "rel_path": str(dest.relative_to(ROOT_DIR)),
            "url": f"/library/{dest_name}",
            "size_kb": round(len(raw) / 1024, 1),
            "sha1": sha1,
            "prompt": prompt[:320],
            "added_at": round(time.time(), 1),
        }
        index.append(entry)
        known_hashes.add(sha1)
        added.append(entry)

    if added:
        _save_index(index)
        logger.success(f"Promoted {len(added)} reusable asset(s) from '{project_name}' into assets/library/")
    return added


def scan_cleanup_candidates() -> dict:
    """Dry-run scan of safe disposable leftovers inside output/* plus dead experiment caches."""
    project_leftovers: list[dict] = []
    total_project_bytes = 0

    for proj_dir in sorted(OUTPUT_DIR.iterdir()):
        if not proj_dir.is_dir() or proj_dir.name.startswith("_") or proj_dir.name == "m1_benchmark":
            continue
        # Only mark leftovers safe to purge if final.mp4 exists!
        has_final = (proj_dir / "final.mp4").is_file()
        if not has_final:
            continue
        disposable: list[str] = []
        p_bytes = 0
        for sub_name in ("clips", "audio", "logs", "ui_preview"):
            sub = proj_dir / sub_name
            if sub.exists():
                sz = _dir_size_bytes(sub)
                if sz > 0:
                    disposable.append(sub_name)
                    p_bytes += sz
        # Stale suffixed mflux images (*_1.png, *_2.png)
        for sub_name in ("visuals", "backgrounds"):
            sub = proj_dir / sub_name
            if sub.is_dir():
                for stale in sub.glob("*_[0-9].png"):
                    sz = stale.stat().st_size
                    disposable.append(str(stale.relative_to(proj_dir)))
                    p_bytes += sz
        if disposable and p_bytes > 0:
            total_project_bytes += p_bytes
            project_leftovers.append({
                "project_name": proj_dir.name,
                "items": disposable,
                "reclaim_mb": _fmt_mb(p_bytes),
            })

    dead_items: list[dict] = []
    total_dead_bytes = 0
    for key, path, label in DEAD_EXPERIMENT_PATHS:
        if path.exists():
            sz = _dir_size_bytes(path)
            if sz > 0:
                total_dead_bytes += sz
                dead_items.append({
                    "key": key,
                    "path": str(path),
                    "label": label,
                    "reclaim_mb": _fmt_mb(sz),
                })

    return {
        "project_leftovers": project_leftovers,
        "project_reclaim_mb": _fmt_mb(total_project_bytes),
        "dead_experiments": dead_items,
        "dead_reclaim_mb": _fmt_mb(total_dead_bytes),
        "total_reclaim_mb": _fmt_mb(total_project_bytes + total_dead_bytes),
    }


def cleanup_project_leftovers(project_name: str, *, promote_first: bool = True) -> dict:
    """Safely remove clips/audio/logs after final.mp4 is verified, optionally saving visuals to library."""
    proj_dir = OUTPUT_DIR / project_name
    if not proj_dir.is_dir() or not (proj_dir / "final.mp4").is_file():
        return {"project_name": project_name, "freed_mb": 0.0, "promoted": 0, "skipped": "no final.mp4"}

    promoted = len(promote_project_visuals(project_name)) if promote_first else 0
    freed = 0
    removed: list[str] = []
    for sub_name in ("clips", "audio", "logs", "ui_preview"):
        sub = proj_dir / sub_name
        if sub.exists():
            freed += _dir_size_bytes(sub)
            shutil.rmtree(sub, ignore_errors=True)
            removed.append(sub_name)
    for sub_name in ("visuals", "backgrounds"):
        sub = proj_dir / sub_name
        if sub.is_dir():
            for stale in sub.glob("*_[0-9].png"):
                freed += stale.stat().st_size
                stale.unlink(missing_ok=True)
                removed.append(str(stale.relative_to(proj_dir)))
    return {"project_name": project_name, "freed_mb": _fmt_mb(freed), "promoted": promoted, "removed": removed}


def cleanup_dead_experiments(keys: list[str] | None = None) -> dict:
    """Remove approved dead experiment caches/venvs by key (never touches model weights we use!)."""
    allowed = {k: (p, lbl) for k, p, lbl in DEAD_EXPERIMENT_PATHS}
    target_keys = list(allowed.keys()) if keys is None else [k for k in keys if k in allowed]
    freed = 0
    removed: list[str] = []
    for k in target_keys:
        path, _ = allowed[k]
        if path.exists():
            sz = _dir_size_bytes(path)
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            freed += sz
            removed.append(k)
            logger.info(f"Removed dead experiment '{k}' ({_fmt_mb(sz)} MB)")
    return {"removed": removed, "freed_mb": _fmt_mb(freed)}

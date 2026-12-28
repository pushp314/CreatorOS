"""Standalone CreatorOS Local Studio (FastAPI + single-heavy-job queue + thermal guard).

Run directly with zero Antigravity dependency:
    .venv-core/bin/python -m creatoros.studio_app
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import base64
import hashlib
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

from creatoros.asset_cleanup import (
    LIBRARY_DIR,
    cleanup_dead_experiments,
    cleanup_project_leftovers,
    list_library_assets,
    promote_project_visuals,
    scan_cleanup_candidates,
)
from creatoros.cartoon_engine import run_cartoon_project
from creatoros.config import MLX_MODEL_LICENSES, OUTPUT_DIR, PROJECTS_DIR, ROOT_DIR, VOICE_PROFILES, resolve_model_license
from creatoros.director import generate_storyboard_ollama, list_ollama_models, normalize_project
from creatoros.story_cut import run_story_cut
from creatoros.system_monitor import get_mac_stats, unload_ollama_models, wait_for_thermal_cooldown
from creatoros.web_assets import REFS_DIR, download_reference_image, list_reference_images, search_open_images

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
REFS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CreatorOS Local Studio", version="1.1.0")
app.mount("/videos", StaticFiles(directory=str(OUTPUT_DIR)), name="videos")
app.mount("/library", StaticFiles(directory=str(LIBRARY_DIR)), name="library")
app.mount("/references", StaticFiles(directory=str(REFS_DIR)), name="references")

# --- Single-heavy-job queue (protects 16 GB unified RAM & fanless M4 thermals!) ---
_job_queue: queue.Queue[str] = queue.Queue()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_worker_started = False


def _log_job(job_id: str, msg: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job["message"] = msg
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        job["logs"] = job["logs"][-40:]
        job["updated_at"] = round(time.time(), 2)


def _detect_engine(proj: dict) -> str:
    eng = str(proj.get("engine", "")).lower()
    if eng == "cartoon_fable" or "backgrounds" in proj:
        return "cartoon_fable"
    return "story_cut"


def _worker_loop() -> None:
    while True:
        job_id = _job_queue.get()
        with _jobs_lock:
            job = _jobs.get(job_id)
            if not job:
                _job_queue.task_done()
                continue
            job["status"] = "running"
            job["started_at"] = round(time.time(), 2)

        try:
            proj_path = Path(job["project_path"])
            proj = json.loads(proj_path.read_text(encoding="utf-8"))
            engine = job["engine"]
            auto_clean = bool(job.get("auto_clean", False))
            promote_lib = bool(job.get("promote_library", True))

            _log_job(job_id, "Freeing RAM: unloading warm Ollama models...")
            unloaded = unload_ollama_models()
            if unloaded:
                _log_job(job_id, f"Unloaded: {', '.join(unloaded)}")

            _log_job(job_id, "Checking Mac thermal & memory headroom...")
            wait_for_thermal_cooldown(progress_cb=lambda m: _log_job(job_id, m))

            _log_job(job_id, f"Running {engine} pipeline for '{proj['project_name']}'...")
            if engine == "cartoon_fable":
                meta = run_cartoon_project(proj_path, device=job.get("device", "mps"))
            else:
                meta = run_story_cut(proj_path, device=job.get("device", "mps"))

            qa_ok = bool(meta.get("qa", {}).get("passed", False))
            if promote_lib:
                added = promote_project_visuals(proj["project_name"])
                if added:
                    _log_job(job_id, f"Saved {len(added)} reusable visual(s) to Asset Library")

            freed_mb = 0.0
            if auto_clean and qa_ok:
                res = cleanup_project_leftovers(proj["project_name"], promote_first=False)
                freed_mb = res.get("freed_mb", 0.0)
                _log_job(job_id, f"Auto-cleanup freed {freed_mb} MB of disposable build files")

            with _jobs_lock:
                job["status"] = "done"
                job["finished_at"] = round(time.time(), 2)
                job["result"] = {
                    "project_name": proj["project_name"],
                    "qa_passed": qa_ok,
                    "duration_s": meta.get("qa", {}).get("format_duration_s"),
                    "size_mb": meta.get("qa", {}).get("file_size_mb"),
                    "total_seconds": meta.get("total_pipeline_seconds"),
                    "freed_mb": freed_mb,
                    "video_url": f"/videos/{proj['project_name']}/final.mp4",
                    "thumb_url": f"/videos/{proj['project_name']}/thumbnail.jpg",
                }
            _log_job(job_id, f"Finished in {meta.get('total_pipeline_seconds')}s (QA={'PASS' if qa_ok else 'CHECK'})")
        except Exception as exc:
            logger.exception(f"Job {job_id} failed")
            with _jobs_lock:
                job["status"] = "failed"
                job["finished_at"] = round(time.time(), 2)
                job["error"] = str(exc)
            _log_job(job_id, f"ERROR: {exc}")
        finally:
            _job_queue.task_done()


def _ensure_worker() -> None:
    global _worker_started
    if not _worker_started:
        t = threading.Thread(target=_worker_loop, daemon=True, name="creatoros-render-worker")
        t.start()
        _worker_started = True


# --- Request models ---
class GenerateRequest(BaseModel):
    topic: str
    engine: str = "story_cut"
    model: str = "qwen2.5-coder:7b"
    voice_profile: str = ""
    project_name: str = ""
    fast_mode: bool = True
    reuse_library: bool = True


class ImportRequest(BaseModel):
    raw_json: str
    engine: str = "story_cut"
    project_name: str = "imported-short"
    voice_profile: str = ""


class RenderRequest(BaseModel):
    project_name: str
    device: str = "mps"
    auto_clean: bool = False
    promote_library: bool = True


class RerollShotRequest(BaseModel):
    project_name: str
    shot_id: str
    prompt: str | None = None
    narration: str | None = None
    seed: int | None = None
    auto_clean: bool = False


class DeadCleanupRequest(BaseModel):
    keys: list[str] | None = None


class UploadRefRequest(BaseModel):
    filename: str
    data_url: str
    note: str = ""


class WebSearchRequest(BaseModel):
    query: str
    source: str = "both"
    limit: int = 8


class WebDownloadRequest(BaseModel):
    item: dict


# --- Routes ---
@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.is_file():
        raise HTTPException(404, "Studio UI not found")
    return FileResponse(idx)


@app.get("/api/stats")
def api_stats() -> dict:
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "running"))
    return {
        "mac": get_mac_stats(),
        "active_jobs": active,
        "voices": [
            {"id": k, "provider": v.provider, "voice_id": v.voice_id, "speed": v.speed}
            for k, v in VOICE_PROFILES.items()
            if v.provider == "kokoro"
        ],
        "mlx_models": MLX_MODEL_LICENSES,
    }


@app.get("/api/ollama-models")
def api_ollama_models() -> dict:
    return {"models": list_ollama_models()}


@app.post("/api/storyboard/generate")
def api_storyboard_generate(req: GenerateRequest) -> dict:
    if not req.topic.strip():
        raise HTTPException(400, "Topic/prompt cannot be empty")
    try:
        proj = generate_storyboard_ollama(
            req.topic,
            engine=req.engine,
            model=req.model,
            voice_profile=req.voice_profile,
            project_name=req.project_name,
            fast_mode=req.fast_mode,
            reuse_library=req.reuse_library,
        )
        return {"project": proj}
    except Exception as exc:
        raise HTTPException(500, f"Storyboard generation failed: {exc}") from exc


@app.post("/api/storyboard/import")
def api_storyboard_import(req: ImportRequest) -> dict:
    try:
        parsed = json.loads(req.raw_json)
        proj = normalize_project(
            parsed,
            engine=req.engine,
            project_name=req.project_name.strip() or "imported-short",
            voice_profile=req.voice_profile,
        )
        out = PROJECTS_DIR / proj["project_name"] / "project.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
        return {"project": proj}
    except Exception as exc:
        raise HTTPException(400, f"Invalid JSON: {exc}") from exc


@app.get("/api/projects")
def api_list_projects() -> dict:
    items = []
    if PROJECTS_DIR.is_dir():
        for p in sorted(PROJECTS_DIR.glob("*/project.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append({
                    "project_name": data.get("project_name", p.parent.name),
                    "title": data.get("title", p.parent.name),
                    "engine": _detect_engine(data),
                    "shots": len(data.get("scenes", [])),
                    "has_video": (OUTPUT_DIR / p.parent.name / "final.mp4").is_file(),
                })
            except Exception:
                pass
    return {"projects": items}


@app.get("/api/projects/{project_name}")
def api_get_project(project_name: str) -> dict:
    p = PROJECTS_DIR / project_name / "project.json"
    if not p.is_file():
        raise HTTPException(404, f"Project '{project_name}' not found")
    return {"project": json.loads(p.read_text(encoding="utf-8"))}


@app.put("/api/projects/{project_name}")
def api_save_project(project_name: str, payload: dict) -> dict:
    proj = payload.get("project", payload)
    proj["project_name"] = project_name
    p = PROJECTS_DIR / project_name / "project.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    return {"saved": True, "project_name": project_name}


def _enqueue_project(project_name: str, *, device: str = "mps", auto_clean: bool = False, promote_library: bool = True, note: str = "Queued") -> dict:
    _ensure_worker()
    p = PROJECTS_DIR / project_name / "project.json"
    if not p.is_file():
        raise HTTPException(404, f"Project '{project_name}' not found")
    data = json.loads(p.read_text(encoding="utf-8"))
    engine = _detect_engine(data)
    job_id = str(uuid.uuid4())[:8]
    job = {
        "job_id": job_id,
        "project_name": project_name,
        "project_path": str(p),
        "title": data.get("title", project_name),
        "engine": engine,
        "device": device,
        "auto_clean": auto_clean,
        "promote_library": promote_library,
        "status": "queued",
        "message": note,
        "logs": [f"[{time.strftime('%H:%M:%S')}] {note}"],
        "created_at": round(time.time(), 2),
        "updated_at": round(time.time(), 2),
    }
    with _jobs_lock:
        _jobs[job_id] = job
    _job_queue.put(job_id)
    return job


@app.post("/api/render")
def api_render(req: RenderRequest) -> dict:
    job = _enqueue_project(
        req.project_name,
        device=req.device,
        auto_clean=req.auto_clean,
        promote_library=req.promote_library,
        note=f"Queued render for '{req.project_name}'",
    )
    return {"job": job}


@app.post("/api/reroll-shot")
def api_reroll_shot(req: RerollShotRequest) -> dict:
    p = PROJECTS_DIR / req.project_name / "project.json"
    if not p.is_file():
        raise HTTPException(404, f"Project '{req.project_name}' not found")
    data = json.loads(p.read_text(encoding="utf-8"))
    found = False
    for sc in data.get("scenes", []):
        if sc.get("id") == req.shot_id:
            if req.prompt is not None and req.prompt.strip():
                sc["prompt"] = req.prompt.strip()
            if req.narration is not None and req.narration.strip():
                sc["narration"] = req.narration.strip()
            if req.seed is not None:
                sc["seed"] = int(req.seed)
            else:
                sc["seed"] = int(sc.get("seed", 4100)) + 17
            found = True
            break
    if not found:
        raise HTTPException(404, f"Shot '{req.shot_id}' not found")
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    job = _enqueue_project(
        req.project_name,
        auto_clean=req.auto_clean,
        note=f"Re-rolling {req.shot_id} (all other shots cached)",
    )
    return {"job": job, "project": data}


@app.get("/api/jobs")
def api_list_jobs() -> dict:
    with _jobs_lock:
        items = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)[:15]
    return {"jobs": items}


@app.get("/api/videos")
def api_list_videos() -> dict:
    videos = []
    if OUTPUT_DIR.is_dir():
        for d in sorted(OUTPUT_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            mp4 = d / "final.mp4"
            if not d.is_dir() or not mp4.is_file():
                continue
            meta = {}
            mp = d / "render_metadata.json"
            if mp.is_file():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            qa = meta.get("qa", {})
            thumb = d / "thumbnail.jpg"
            lic_mode = meta.get("license_mode")
            lic_label = meta.get("license_label")
            if not lic_mode:
                if "midnight-mirror" in d.name:
                    lic_mode, lic_label = "commercial", "COMMERCIAL SAFE"
                else:
                    lic = resolve_model_license(meta.get("mlx_model", "schnell"))
                    lic_mode, lic_label = lic["mode"], lic["label"]
            videos.append({
                "project_name": d.name,
                "title": meta.get("title", d.name),
                "engine": meta.get("engine", "legacy"),
                "mlx_model": meta.get("mlx_model", "schnell"),
                "license_mode": lic_mode,
                "license_label": lic_label,
                "video_url": f"/videos/{d.name}/final.mp4?t={int(mp4.stat().st_mtime)}",
                "thumb_url": f"/videos/{d.name}/thumbnail.jpg?t={int(thumb.stat().st_mtime)}" if thumb.is_file() else "",
                "srt_url": f"/videos/{d.name}/subtitles.srt" if (d / "subtitles.srt").is_file() else "",
                "duration_s": qa.get("format_duration_s"),
                "size_mb": qa.get("file_size_mb") or round(mp4.stat().st_size / (1024 * 1024), 2),
                "lufs": qa.get("integrated_lufs"),
                "qa_passed": qa.get("passed", False),
                "total_seconds": meta.get("total_pipeline_seconds"),
            })
    return {"videos": videos}


@app.get("/api/library")
def api_list_library() -> dict:
    return {"assets": list_library_assets()}


@app.post("/api/library/promote/{project_name}")
def api_promote(project_name: str) -> dict:
    added = promote_project_visuals(project_name)
    return {"promoted": len(added), "assets": added}


@app.get("/api/cleanup/scan")
def api_cleanup_scan() -> dict:
    return scan_cleanup_candidates()


@app.post("/api/cleanup/project/{project_name}")
def api_cleanup_project(project_name: str) -> dict:
    return cleanup_project_leftovers(project_name, promote_first=True)


@app.post("/api/cleanup/dead")
def api_cleanup_dead(req: DeadCleanupRequest) -> dict:
    return cleanup_dead_experiments(req.keys)


# --- Reference Image Upload & Safe Open-License Web Image Search ---
@app.get("/api/references")
def api_list_references() -> dict:
    return {"references": list_reference_images()}


@app.post("/api/references/upload")
def api_upload_reference(req: UploadRefRequest) -> dict:
    """Zero-dependency base64 image upload (no python-multipart required)."""
    raw_b64 = req.data_url.split(",", 1)[1] if "," in req.data_url else req.data_url
    try:
        data = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(400, f"Invalid base64 image: {exc}") from exc
    if not data or len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "Image must be non-empty and under 20 MB")
    ext = Path(req.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    stem = re.sub(r"[^a-z0-9]+", "-", Path(req.filename).stem.lower()).strip("-")[:32] or "upload"
    sha1 = hashlib.sha1(data).hexdigest()[:10]
    fname = f"ref_{stem}_{sha1}{ext}"
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    dest = REFS_DIR / fname
    dest.write_bytes(data)
    meta = {
        "filename": fname,
        "rel_path": str(dest.relative_to(ROOT_DIR)),
        "url": f"/references/{fname}",
        "origin": "uploaded",
        "title": Path(req.filename).stem[:60],
        "license": "User provided",
        "note": req.note[:180],
        "size_kb": round(len(data) / 1024, 1),
        "added_at": round(time.time(), 1),
    }
    dest.with_suffix(dest.suffix + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"reference": meta}


@app.post("/api/web-images/search")
def api_web_images_search(req: WebSearchRequest) -> dict:
    if not req.query.strip():
        raise HTTPException(400, "Search query cannot be empty")
    return {"results": search_open_images(req.query, source=req.source, limit=req.limit)}


@app.post("/api/web-images/download")
def api_web_images_download(req: WebDownloadRequest) -> dict:
    try:
        meta = download_reference_image(req.item)
        return {"reference": meta}
    except Exception as exc:
        raise HTTPException(400, f"Download failed: {exc}") from exc


def main() -> None:
    import uvicorn

    _ensure_worker()
    print(f"\n  CreatorOS Local Studio running at: http://127.0.0.1:7860  (root: {ROOT_DIR})\n")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    main()

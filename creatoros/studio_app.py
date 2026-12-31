"""Standalone CreatorOS Local Studio v2.0 (FastAPI + telemetry + models + character edit lab).

Run directly with zero Antigravity dependency:
    .venv-core/bin/python -m creatoros.studio_app
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import re
import subprocess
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
from creatoros.cutout import CUTOUT_CACHE_DIR, is_birefnet_cached, is_cutout_ready, render_cutout_preview
from creatoros.director import generate_storyboard_ollama, list_ollama_models, normalize_project
from creatoros.eco_train_runner import inspect_dataset_readiness, list_loras_and_checkpoints, write_dataset_train_config
from creatoros.packager import generate_packaging
from creatoros.render_sandbox import archive_project_output, get_sandbox_summary
from creatoros.resource_guard import (
    build_eco_env,
    get_eco_status_payload,
    load_active_eco_profile,
    save_active_eco_profile,
    wrap_command,
)
from creatoros.sfx_engine import (
    AMBIENCE_PRESETS,
    SFX_CACHE_DIR,
    SFX_CUE_PROMPTS,
    generate_ambience_preview_wav,
    generate_sfx_cue_wav,
    get_sfx_backends_status,
)
from creatoros.story_cut import run_story_cut
from creatoros.studio_telemetry import (
    MODEL_CATALOG,
    TRAINING_DIR,
    create_training_dataset,
    delete_hf_model,
    get_levels_readiness,
    get_models_status,
    get_storage_breakdown,
    get_telemetry_history,
    list_training_datasets,
    start_telemetry_sampler,
)
from creatoros.system_monitor import get_mac_stats, unload_ollama_models, wait_for_thermal_cooldown
from creatoros.web_assets import REFS_DIR, download_reference_image, list_reference_images, search_open_images

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
REFS_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_DIR.mkdir(parents=True, exist_ok=True)
SFX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
CUTOUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

MFLUX_PYTHON = ROOT_DIR / ".venv-mflux" / "bin" / "python"
MFLUX_FLUX2_EDIT = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate-flux2-edit"

app = FastAPI(title="CreatorOS Local Studio", version="2.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/videos", StaticFiles(directory=str(OUTPUT_DIR)), name="videos")
app.mount("/library", StaticFiles(directory=str(LIBRARY_DIR)), name="library")
app.mount("/references", StaticFiles(directory=str(REFS_DIR)), name="references")
app.mount("/training", StaticFiles(directory=str(TRAINING_DIR)), name="training")
app.mount("/sfx", StaticFiles(directory=str(SFX_CACHE_DIR)), name="sfx")
app.mount("/cutouts", StaticFiles(directory=str(CUTOUT_CACHE_DIR)), name="cutouts")

# --- Single-heavy-job queue (protects 16 GB unified RAM & fanless M4 thermals) ---
_job_queue: queue.Queue[str] = queue.Queue()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_worker_started = False


def _set_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated_at"] = round(time.time(), 2)


def _log_job(job_id: str, msg: str, stage: str | None = None) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job["message"] = msg
        if stage:
            job["stage"] = stage
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        job["logs"] = job["logs"][-60:]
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
            job_type = job.get("job_type", "render")
            job["status"] = "running"
            job["started_at"] = round(time.time(), 2)

        try:
            if job_type == "model_download":
                repo = job["repo"]
                _log_job(job_id, f"Downloading {repo} (HF_HUB_DISABLE_XET=1)...", stage="download")
                env = {**os.environ, "HF_HUB_DISABLE_XET": "1"}
                proc = subprocess.run(
                    [str(MFLUX_PYTHON), "-c", f"from huggingface_hub import snapshot_download; print(snapshot_download('{repo}', max_workers=4))"],
                    env=env, capture_output=True, text=True, timeout=1800, check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr[-800:] or f"Exit {proc.returncode}")
                _set_job(job_id, status="done", finished_at=round(time.time(), 2), result={"repo": repo})
                _log_job(job_id, f"Downloaded {repo} successfully!", stage="done")

            elif job_type == "eco_lora_train":
                eco = load_active_eco_profile(job.get("eco_profile"))
                stop_file = Path(job["stop_file"])
                stop_file.unlink(missing_ok=True)
                _log_job(job_id, f"Freeing RAM: unloading warm Ollama models (Eco={eco.label}, cap={eco.memory_limit_gb} GB)...", stage="prep")
                unload_ollama_models()
                wait_for_thermal_cooldown(progress_cb=lambda m: _log_job(job_id, m, stage="thermal"))
                cmd = [
                    str(MFLUX_PYTHON), "-u", "-m", "creatoros.eco_train_runner",
                    "--profile", eco.id,
                    "--stop-file", str(stop_file),
                ]
                if job.get("resume_path"):
                    cmd.extend(["--resume", str(job["resume_path"])])
                else:
                    cmd.extend(["--config", str(job["config_path"])])
                _log_job(job_id, f"Launching Eco-Cap LoRA training ({eco.id}, E-cores={eco.e_cores_only}, threads={eco.cpu_threads})...", stage="train")
                proc = subprocess.Popen(
                    wrap_command(cmd, eco),
                    cwd=str(ROOT_DIR),
                    env=build_eco_env(eco),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                last_done = {}
                assert proc.stdout is not None
                for line in proc.stdout:
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("[eco-train] DONE "):
                        try:
                            last_done = json.loads(s[len("[eco-train] DONE "):])
                        except Exception:
                            pass
                    if "[eco-train]" in s or "[eco-guard]" in s or "ERROR" in s or "Exception" in s:
                        _log_job(job_id, s[:220], stage="train")
                rc = proc.wait()
                stop_file.unlink(missing_ok=True)
                if rc != 0:
                    raise RuntimeError(f"eco_lora_train exited with code {rc}")
                msg = (
                    f"Paused safely with checkpoint: {last_done.get('stop_reason', '')}"
                    if last_done.get("stopped_gracefully")
                    else f"Training complete in {last_done.get('elapsed_s', '?')}s (peak {last_done.get('peak_mlx_gb', '?')} GB)"
                )
                _set_job(job_id, status="done", finished_at=round(time.time(), 2), result=last_done)
                _log_job(job_id, msg, stage="done")

            elif job_type == "flux2_edit":
                eco = load_active_eco_profile()
                _log_job(job_id, f"Freeing RAM: unloading warm Ollama models (Eco={eco.label})...", stage="prep")
                unloaded = unload_ollama_models()
                wait_for_thermal_cooldown(progress_cb=lambda m: _log_job(job_id, m, stage="thermal"))
                out_dir = REFS_DIR / "_edit_lab"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"edit_{int(time.time())}.png"
                out_path = out_dir / out_name
                _log_job(job_id, f"Running FLUX.2 Klein 4B Edit ({eco.label}, cap={eco.memory_limit_gb} GB)...", stage="generate")
                cmd = [
                    str(MFLUX_FLUX2_EDIT),
                    "--model", "flux2-klein-4b",
                    "--quantize", "4",
                    "--low-ram",
                    "--vae-tiling",
                    "--vae-tile-size", str(eco.vae_tile_size),
                    "--mlx-cache-limit-gb", str(eco.cache_limit_gb),
                    "--steps", "4",
                    "--width", str(job.get("width", 576)),
                    "--height", str(job.get("height", 1024)),
                    "--seed", str(job.get("seed", 777)),
                    "--image-paths", *job["image_paths"],
                    "--prompt", job["prompt"],
                    "--output", str(out_path),
                ]
                t0 = time.perf_counter()
                proc = subprocess.run(wrap_command(cmd, eco), env=build_eco_env(eco), capture_output=True, text=True, timeout=600, check=False)
                if proc.returncode != 0 or not out_path.is_file():
                    raise RuntimeError(proc.stderr[-900:] or f"Exit {proc.returncode}")
                elapsed = round(time.perf_counter() - t0, 1)
                _set_job(
                    job_id,
                    status="done",
                    finished_at=round(time.time(), 2),
                    result={
                        "output_url": f"/references/_edit_lab/{out_name}",
                        "source_url": job.get("source_url", ""),
                        "elapsed_s": elapsed,
                        "prompt": job["prompt"],
                        "license_label": "COMMERCIAL SAFE · Apache-2.0",
                    },
                )
                _log_job(job_id, f"Character edit complete in {elapsed}s!", stage="done")

            else:
                proj_path = Path(job["project_path"])
                proj = json.loads(proj_path.read_text(encoding="utf-8"))
                engine = job["engine"]
                auto_clean = bool(job.get("auto_clean", False))
                promote_lib = bool(job.get("promote_library", True))

                _log_job(job_id, "Freeing RAM: unloading warm Ollama models...", stage="prep")
                unloaded = unload_ollama_models()
                if unloaded:
                    _log_job(job_id, f"Unloaded: {', '.join(unloaded)}")

                _log_job(job_id, "Checking Mac thermal & memory headroom...", stage="thermal")
                wait_for_thermal_cooldown(progress_cb=lambda m: _log_job(job_id, m, stage="thermal"))

                _log_job(job_id, f"Running {engine} pipeline (Voice → MLX → Sync → Render → QA)...", stage="render")
                if engine == "cartoon_fable":
                    meta = run_cartoon_project(proj_path, device=job.get("device", "mps"))
                else:
                    meta = run_story_cut(proj_path, device=job.get("device", "mps"), progress_cb=lambda m, st: _log_job(job_id, m, stage=st))

                qa_ok = bool(meta.get("qa", {}).get("passed", False))
                if promote_lib:
                    added = promote_project_visuals(proj["project_name"])
                    if added:
                        _log_job(job_id, f"Saved {len(added)} reusable visual(s) to Asset Library", stage="qa")

                freed_mb = 0.0
                if auto_clean and qa_ok:
                    res = cleanup_project_leftovers(proj["project_name"], promote_first=False)
                    freed_mb = res.get("freed_mb", 0.0)
                    _log_job(job_id, f"Auto-cleanup freed {freed_mb} MB", stage="qa")

                if job.get("archive_to_sandbox"):
                    try:
                        sb = archive_project_output(
                            proj["project_name"],
                            result="Passed" if qa_ok else "Failed",
                            tag_secondary="Story Cut" if engine != "cartoon_fable" else "Cartoon Engine",
                        )
                        _log_job(job_id, f"Render Sandbox: {sb.get('status')} ({sb.get('experiment_id', '-')})", stage="qa")
                    except Exception as exc:
                        _log_job(job_id, f"Render Sandbox skipped: {exc}", stage="qa")

                _set_job(
                    job_id,
                    status="done",
                    finished_at=round(time.time(), 2),
                    result={
                        "project_name": proj["project_name"],
                        "qa_passed": qa_ok,
                        "duration_s": meta.get("qa", {}).get("format_duration_s"),
                        "size_mb": meta.get("qa", {}).get("file_size_mb"),
                        "total_seconds": meta.get("total_pipeline_seconds"),
                        "freed_mb": freed_mb,
                        "video_url": f"/videos/{proj['project_name']}/final.mp4",
                        "thumb_url": f"/videos/{proj['project_name']}/thumbnail.jpg",
                        "license_label": meta.get("license_label", "COMMERCIAL SAFE"),
                    },
                )
                _log_job(job_id, f"Finished in {meta.get('total_pipeline_seconds')}s (QA={'PASS' if qa_ok else 'CHECK'})", stage="done")
        except Exception as exc:
            logger.exception(f"Job {job_id} failed")
            _set_job(job_id, status="failed", finished_at=round(time.time(), 2), error=str(exc))
            _log_job(job_id, f"ERROR: {exc}", stage="failed")
        finally:
            _job_queue.task_done()


def _ensure_worker() -> None:
    global _worker_started
    if not _worker_started:
        threading.Thread(target=_worker_loop, daemon=True, name="creatoros-render-worker").start()
        _worker_started = True


def _enqueue_job(job: dict) -> dict:
    _ensure_worker()
    job_id = str(uuid.uuid4())[:8]
    now = round(time.time(), 2)
    full = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "logs": [f"[{time.strftime('%H:%M:%S')}] {job.get('message', 'Queued')}"],
        "created_at": now,
        "updated_at": now,
        **job,
    }
    with _jobs_lock:
        _jobs[job_id] = full
    _job_queue.put(job_id)
    return full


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
    archive_to_sandbox: bool = False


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


class ModelActionRequest(BaseModel):
    model_id: str


class Flux2EditRequest(BaseModel):
    image_rel_paths: list[str]
    prompt: str
    seed: int = 777
    width: int = 576
    height: int = 1024


class CreateDatasetRequest(BaseModel):
    name: str
    trigger_word: str = ""
    base_model: str = "flux2-klein-4b"


class DatasetUploadRequest(BaseModel):
    filename: str
    data_url: str
    caption: str = ""


class EcoProfileRequest(BaseModel):
    profile_id: str
    overrides: dict | None = None


class TrainConfigureRequest(BaseModel):
    base_model: str = "flux2-klein-4b"
    num_epochs: int = 20
    learning_rate: float = 1e-4
    lora_rank: int | None = None
    max_resolution: int | None = None
    save_frequency: int = 25


class StartTrainRequest(BaseModel):
    profile_id: str | None = None
    resume_path: str | None = None


class PackagingRequest(BaseModel):
    use_llm: bool = False
    hook_override: str = ""


class SfxPreviewRequest(BaseModel):
    kind: str = "sting"
    mode: str = "cue"  # "cue" | "ambience"
    sfx_engine: str = "auto"


class CutoutPreviewRequest(BaseModel):
    image_rel_path: str
    title_behind: str = "3:04 AM"
    title_color: str = "#38bdf8"


# --- Core UI & Overview Routes ---
@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/stats")
def api_stats() -> dict:
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "running"))
    return {
        "mac": get_mac_stats(),
        "eco": get_eco_status_payload(),
        "history": get_telemetry_history(),
        "active_jobs": active,
        "voices": [
            {"id": k, "provider": v.provider, "voice_id": v.voice_id, "speed": v.speed}
            for k, v in VOICE_PROFILES.items()
            if v.provider == "kokoro"
        ],
        "mlx_models": MLX_MODEL_LICENSES,
    }


@app.get("/api/eco")
def api_get_eco() -> dict:
    return get_eco_status_payload()


@app.put("/api/eco")
def api_set_eco(req: EcoProfileRequest) -> dict:
    try:
        save_active_eco_profile(req.profile_id, req.overrides)
        return get_eco_status_payload()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/jobs/{job_id}/stop")
def api_stop_job(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found")
    stop_file = job.get("stop_file")
    if not stop_file:
        raise HTTPException(400, "Only cooperative Eco-Cap training jobs support checkpoint-safe stop.")
    Path(stop_file).parent.mkdir(parents=True, exist_ok=True)
    Path(stop_file).write_text("stop\n", encoding="utf-8")
    _log_job(job_id, "Stop signal sent — finishing current step and saving resumable checkpoint...")
    return {"stopping": True, "job_id": job_id}


@app.get("/api/training/loras")
def api_list_loras() -> dict:
    return list_loras_and_checkpoints()


@app.post("/api/training/datasets/{name}/configure")
def api_configure_dataset(name: str, req: TrainConfigureRequest) -> dict:
    d = TRAINING_DIR / re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    if not d.is_dir():
        raise HTTPException(404, "Dataset not found")
    prof = load_active_eco_profile()
    cfg_p = write_dataset_train_config(
        d,
        slug=d.name,
        base_model=req.base_model,
        profile=prof,
        num_epochs=req.num_epochs,
        learning_rate=req.learning_rate,
        lora_rank=req.lora_rank,
        max_resolution=req.max_resolution,
        save_frequency=req.save_frequency,
    )
    return {
        "saved": True,
        "config_path": str(cfg_p.relative_to(ROOT_DIR)),
        "eco_profile": prof.id,
        "config": json.loads(cfg_p.read_text(encoding="utf-8")),
    }


@app.post("/api/training/datasets/{name}/dry-run")
def api_dry_run_dataset(name: str) -> dict:
    d = TRAINING_DIR / re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    if not d.is_dir():
        raise HTTPException(404, "Dataset not found")
    ready = inspect_dataset_readiness(d)
    if not ready["ready_for_dry_run"]:
        raise HTTPException(
            400,
            f"Dataset not ready ({ready['image_count']} images, {len(ready['missing_captions'])} missing captions).",
        )
    cfg_p = d / "train_config.json"
    if not cfg_p.is_file():
        write_dataset_train_config(d, slug=d.name, profile=load_active_eco_profile())
    eco = load_active_eco_profile()
    cmd = [str(MFLUX_PYTHON), "-u", "-m", "creatoros.eco_train_runner", "--config", str(cfg_p), "--profile", eco.id, "--dry-run"]
    proc = subprocess.run(wrap_command(cmd, eco), cwd=str(ROOT_DIR), env=build_eco_env(eco), capture_output=True, text=True, timeout=60, check=False)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise HTTPException(400, f"Dry-run failed: {out[-800:]}")
    summary = {}
    for ln in out.splitlines():
        if ln.startswith("[eco-train] DRY_RUN_OK "):
            try:
                summary = json.loads(ln[len("[eco-train] DRY_RUN_OK "):])
            except Exception:
                pass
    return {"ok": True, "summary": summary, "output": out[-1000:]}


@app.post("/api/training/datasets/{name}/train")
def api_start_dataset_train(name: str, req: StartTrainRequest) -> dict:
    d = TRAINING_DIR / re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    if not d.is_dir():
        raise HTTPException(404, "Dataset not found")
    resume_path = None
    if req.resume_path:
        rp = Path(req.resume_path).resolve()
        if not str(rp).startswith(str(ROOT_DIR.resolve())) or not rp.is_file():
            raise HTTPException(400, f"Invalid checkpoint path: {req.resume_path}")
        resume_path = str(rp)
    else:
        ready = inspect_dataset_readiness(d)
        if not ready["ready_for_dry_run"]:
            raise HTTPException(400, "Upload at least 1 captioned image before training.")
    cfg_p = d / "train_config.json"
    if not resume_path and not cfg_p.is_file():
        write_dataset_train_config(d, slug=d.name, profile=load_active_eco_profile(req.profile_id))
    eco = load_active_eco_profile(req.profile_id)
    stop_file = d / ".stop_requested"
    job = _enqueue_job({
        "job_type": "eco_lora_train",
        "project_name": f"lora:{d.name}",
        "engine": eco.id,
        "eco_profile": eco.id,
        "config_path": str(cfg_p),
        "resume_path": resume_path,
        "stop_file": str(stop_file),
        "message": f"Queued Eco-Cap LoRA training ({eco.label}, cap={eco.memory_limit_gb} GB)",
    })
    return {"job": job}


@app.get("/api/overview")
def api_overview() -> dict:
    with _jobs_lock:
        active = [j for j in _jobs.values() if j["status"] in ("queued", "running")]
        recent_jobs = sorted(_jobs.values(), key=lambda x: x["created_at"], reverse=True)[:5]
    return {
        "mac": get_mac_stats(),
        "history": get_telemetry_history(),
        "storage": get_storage_breakdown(),
        "levels": get_levels_readiness(),
        "ollama_models": list_ollama_models(),
        "active_jobs": len(active),
        "recent_jobs": recent_jobs,
        "video_count": len(api_list_videos()["videos"]),
        "library_count": len(list_library_assets()),
        "ref_count": len(list_reference_images()),
    }


@app.get("/api/ollama-models")
def api_ollama_models() -> dict:
    return {"models": list_ollama_models()}


@app.get("/api/models")
def api_models() -> dict:
    return {"models": get_models_status(), "ollama_models": list_ollama_models()}


@app.post("/api/models/download")
def api_model_download(req: ModelActionRequest) -> dict:
    m = next((x for x in MODEL_CATALOG if x["id"] == req.model_id), None)
    if not m:
        raise HTTPException(404, f"Unknown model '{req.model_id}'")
    job = _enqueue_job({
        "job_type": "model_download",
        "project_name": f"download:{m['id']}",
        "engine": m["license_mode"],
        "repo": m["repo"],
        "message": f"Queued download: {m['name']} ({m['download_gb']} GB)",
    })
    return {"job": job}


@app.post("/api/models/delete")
def api_model_delete(req: ModelActionRequest) -> dict:
    try:
        return delete_hf_model(req.model_id)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


# --- Storyboard & Render Routes ---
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


def _enqueue_render(
    project_name: str,
    *,
    device: str = "mps",
    auto_clean: bool = False,
    promote_library: bool = True,
    archive_to_sandbox: bool = False,
    note: str = "Queued",
) -> dict:
    p = PROJECTS_DIR / project_name / "project.json"
    if not p.is_file():
        raise HTTPException(404, f"Project '{project_name}' not found")
    data = json.loads(p.read_text(encoding="utf-8"))
    return _enqueue_job({
        "job_type": "render",
        "project_name": project_name,
        "project_path": str(p),
        "title": data.get("title", project_name),
        "engine": _detect_engine(data),
        "device": device,
        "auto_clean": auto_clean,
        "promote_library": promote_library,
        "archive_to_sandbox": archive_to_sandbox,
        "message": note,
    })


@app.post("/api/render")
def api_render(req: RenderRequest) -> dict:
    return {
        "job": _enqueue_render(
            req.project_name,
            device=req.device,
            auto_clean=req.auto_clean,
            promote_library=req.promote_library,
            archive_to_sandbox=req.archive_to_sandbox,
            note=f"Queued render for '{req.project_name}'",
        )
    }


@app.get("/api/sandbox")
def api_sandbox_status() -> dict:
    return get_sandbox_summary()


@app.post("/api/sandbox/archive/{project_name}")
def api_sandbox_archive(project_name: str, result: str = "Prototype", tag_secondary: str = "Story Cut") -> dict:
    if not (OUTPUT_DIR / project_name / "final.mp4").is_file():
        raise HTTPException(404, f"Rendered final.mp4 not found for '{project_name}'")
    try:
        return archive_project_output(project_name, result=result, tag_secondary=tag_secondary)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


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
            sc["seed"] = int(req.seed) if req.seed is not None else int(sc.get("seed", 4100)) + 17
            found = True
            break
    if not found:
        raise HTTPException(404, f"Shot '{req.shot_id}' not found")
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {"job": _enqueue_render(req.project_name, auto_clean=req.auto_clean, note=f"Re-rolling {req.shot_id} (cached)"), "project": data}


@app.get("/api/jobs")
def api_list_jobs() -> dict:
    with _jobs_lock:
        items = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)[:15]
    return {"jobs": items}


# --- Videos & QA Detail ---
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
                "qa_checks": qa.get("checks", {}),
                "total_seconds": meta.get("total_pipeline_seconds"),
            })
    return {"videos": videos}


@app.get("/api/videos/{project_name}/detail")
def api_video_detail(project_name: str) -> dict:
    d = OUTPUT_DIR / project_name
    if not d.is_dir():
        raise HTTPException(404, "Video not found")
    mp = d / "render_metadata.json"
    sp = d / "script.txt"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    script = sp.read_text(encoding="utf-8") if sp.is_file() else ""
    return {"project_name": project_name, "meta": meta, "script": script}


# --- Character Consistency & Training Lab ---
@app.post("/api/character/edit-preview")
def api_flux2_edit_preview(req: Flux2EditRequest) -> dict:
    if not req.image_rel_paths or not req.prompt.strip():
        raise HTTPException(400, "Select at least one reference image and enter an edit prompt")
    resolved = []
    first_url = ""
    for rel in req.image_rel_paths[:2]:
        p = (ROOT_DIR / rel).resolve()
        if not str(p).startswith(str(ROOT_DIR.resolve())) or not p.is_file():
            raise HTTPException(400, f"Invalid reference path: {rel}")
        resolved.append(str(p))
        if not first_url:
            if rel.startswith("assets/library/"):
                first_url = "/library/" + p.name
            elif rel.startswith("assets/references/"):
                first_url = "/references/" + p.name
    job = _enqueue_job({
        "job_type": "flux2_edit",
        "project_name": "character-edit-lab",
        "engine": "flux2-klein-4b",
        "image_paths": resolved,
        "source_url": first_url,
        "prompt": req.prompt.strip(),
        "seed": req.seed,
        "width": req.width,
        "height": req.height,
        "message": f"Queued multi-ref character edit ({len(resolved)} ref image)",
    })
    return {"job": job}


@app.get("/api/training/datasets")
def api_list_datasets() -> dict:
    return {"datasets": list_training_datasets()}


@app.post("/api/training/datasets")
def api_create_dataset(req: CreateDatasetRequest) -> dict:
    if not req.name.strip():
        raise HTTPException(400, "Dataset name required")
    return {"dataset": create_training_dataset(req.name, req.trigger_word, req.base_model)}


@app.post("/api/training/datasets/{name}/add-image")
def api_add_dataset_image(name: str, req: DatasetUploadRequest) -> dict:
    d = TRAINING_DIR / re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    if not d.is_dir():
        raise HTTPException(404, "Dataset not found")
    raw_b64 = req.data_url.split(",", 1)[1] if "," in req.data_url else req.data_url
    data = base64.b64decode(raw_b64)
    ext = Path(req.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    stem = re.sub(r"[^a-z0-9_-]+", "-", Path(req.filename).stem.lower()).strip("-")[:28] or "img"
    fname = f"{stem}_{hashlib.sha1(data).hexdigest()[:6]}{ext}"
    (d / fname).write_bytes(data)
    if req.caption.strip():
        (d / Path(fname).with_suffix(".txt")).write_text(req.caption.strip() + "\n", encoding="utf-8")
    return {"saved": fname, "url": f"/training/{d.name}/{fname}"}


# --- Asset Library, References & Cleanup ---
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


@app.get("/api/references")
def api_list_references() -> dict:
    return {"references": list_reference_images()}


@app.post("/api/references/upload")
def api_upload_reference(req: UploadRefRequest) -> dict:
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
        return {"reference": download_reference_image(req.item)}
    except Exception as exc:
        raise HTTPException(400, f"Download failed: {exc}") from exc


# --- Packaging & Loop Verifier ---
@app.get("/api/packaging/{project_name}")
def api_get_packaging(project_name: str) -> dict:
    p = OUTPUT_DIR / project_name / "packaging.json"
    if p.is_file():
        return {"packaging": json.loads(p.read_text(encoding="utf-8"))}
    mp4 = OUTPUT_DIR / project_name / "final.mp4"
    if not mp4.is_file():
        raise HTTPException(404, f"Video '{project_name}' not found")
    return {"packaging": generate_packaging(project_name, use_llm=False)}


@app.post("/api/packaging/{project_name}")
def api_generate_packaging(project_name: str, req: PackagingRequest) -> dict:
    try:
        return {"packaging": generate_packaging(project_name, use_llm=req.use_llm, hook_override=req.hook_override)}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Packaging failed: {exc}") from exc


# --- Local SFX & Ambience Engine ---
@app.get("/api/sfx/status")
def api_sfx_status() -> dict:
    return get_sfx_backends_status()


@app.post("/api/sfx/preview")
def api_sfx_preview(req: SfxPreviewRequest) -> dict:
    try:
        if req.mode == "ambience":
            wav_p, info = generate_ambience_preview_wav(req.kind)
        else:
            cue = req.kind if req.kind in SFX_CUE_PROMPTS else "sting"
            wav_p, info = generate_sfx_cue_wav(cue, sfx_engine=req.sfx_engine)
        return {"audio_url": f"/sfx/{wav_p.name}", "info": info}
    except Exception as exc:
        raise HTTPException(500, f"SFX preview failed: {exc}") from exc


# --- BiRefNet Cutout & Text-Behind-Hero Lab ---
@app.get("/api/cutout/status")
def api_cutout_status() -> dict:
    return {
        "ready": is_cutout_ready(),
        "birefnet_cached": is_birefnet_cached(),
        "active_backend": "birefnet_lite_onnx" if is_birefnet_cached() else "depth_anything_v2_mps",
        "license": "MIT" if is_birefnet_cached() else "Apache-2.0 (Depth fallback)",
        "repo": "onnx-community/BiRefNet_lite-ONNX",
    }


@app.post("/api/cutout/preview")
def api_cutout_preview(req: CutoutPreviewRequest) -> dict:
    p = (ROOT_DIR / req.image_rel_path).resolve()
    if not str(p).startswith(str(ROOT_DIR.resolve())) or not p.is_file():
        raise HTTPException(400, f"Invalid image path: {req.image_rel_path}")
    if not is_cutout_ready():
        raise HTTPException(400, "No local cutout model cached. Download BiRefNet-lite ONNX or Depth-Anything-V2-Small via System → Models.")
    try:
        out_name = f"preview_{p.stem}_{abs(hash(req.title_behind + req.title_color)) % 99999}.jpg"
        out_jpg = CUTOUT_CACHE_DIR / out_name
        res = render_cutout_preview(p, out_jpg, title_behind=req.title_behind, title_color=req.title_color)
        cut_name = Path(res["cutout_png"]).name
        return {
            "composite_url": f"/cutouts/{out_name}?t={int(time.time())}",
            "cutout_url": f"/cutouts/{cut_name}",
            "title_behind": req.title_behind,
            "license": res["license"],
        }
    except Exception as exc:
        logger.exception("Cutout preview failed")
        raise HTTPException(500, f"Cutout failed: {exc}") from exc


def main() -> None:
    import uvicorn

    start_telemetry_sampler(4.0)
    _ensure_worker()
    print(f"\n  CreatorOS Local Studio v2.0 running at: http://127.0.0.1:7860  (root: {ROOT_DIR})\n")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    main()

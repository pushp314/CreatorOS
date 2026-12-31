"""Free Kaggle GPU Anime Physics I2V Runner (LTX-Video-0.9.7-distilled -> Local anime_fx.py).

Sends anime keyframe(s) + dynamic physics motion prompts (jump, sprint, slide, punch, cloth/rain)
to a private Kaggle GPU kernel (zero credit card, <=30 hrs/wk free quota), polls until complete,
downloads raw physics-animated MP4 clips, applies `creatoros.anime_fx` locally (animate-on-twos
12 FPS stepping, speed lines, 2-frame impact flashes, rim bloom, letterbox bars, synced SFX),
and concatenates them into a single vertical 1080x1920 30 FPS showcase Short.

Usage:
    .venv-core/bin/python -m creatoros.anime_action_runner --username sausha314 --dry-run
    .venv-core/bin/python -m creatoros.anime_action_runner --username sausha314
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from loguru import logger

from creatoros.anime_fx import apply_anime_fx
from creatoros.config import AUDIO_SAMPLE_RATE, OUTPUT_DIR, ROOT_DIR, resolve_ffmpeg
from creatoros.kaggle_runner import KaggleRunnerError, _kaggle_cmd, check_credentials
from creatoros.qa import run_qa
from creatoros.resource_guard import build_eco_env, ffmpeg_thread_args, load_active_eco_profile, wrap_command

DEFAULT_USERNAME = "sausha314"
ANIME_DATASET_SLUG = "creatoros-anime-i2v-bundle"
ANIME_KERNEL_SLUG = "creatoros-anime-i2v-ltx"
NOTEBOOK_SRC = ROOT_DIR / "notebooks" / "kaggle_anime_i2v_ltx.ipynb"


DEFAULT_SHOTS: list[dict] = [
    {
        "id": "shot01_rooftop_leap",
        "image_file": "shot01_ren.png",
        "width": 512,
        "height": 832,
        "num_frames": 49,  # 8*6 + 1 (~2.04s @ 24fps, crisp anime action beat)
        "fps": 24,
        "steps": 24,
        "guidance_scale": 3.5,
        "seed": 4201,
        "prompt": (
            "Dynamic Japanese shonen anime action sequence, cel-shaded 2D animation with crisp black ink linework. "
            "The young man in the dark rust-red oversized hoodie with glowing cyan eyes vaults violently over the wet "
            "rooftop steel railing and sprints forward into a powerful airborne leap toward the camera, hoodie fabric "
            "and drawstrings whipping wildly in the storm wind, rain streaks slashing sideways, dramatic tracking camera, "
            "fluid body physics, high energy anime sakuga motion, night neon Tokyo skyline."
        ),
        "negative_prompt": (
            "static image, frozen body, blurry, deformed limbs, extra arms, extra legs, photorealistic, "
            "3d cgi plastic, watermark, text, speech bubble, low contrast"
        ),
        "fx": {
            "step_fps": 12,
            "speedline_windows_s": [[0.45, 1.95]],
            "impact_times_s": [0.55],
            "letterbox_windows_s": [[0.20, 2.00]],
            "stamps": [[0.52, 0.92, "LEAP!"]],
        },
    },
    {
        "id": "shot02_landing_punch",
        "image_file": "shot02_ren.png",
        "width": 512,
        "height": 832,
        "num_frames": 49,
        "fps": 24,
        "steps": 24,
        "guidance_scale": 3.5,
        "seed": 7712,
        "prompt": (
            "High-impact Japanese anime fight scene, sharp cel-shaded 2D animation with bold ink outlines. "
            "The young man in the dark rust-red oversized hoodie with glowing cyan eyes drops hard into a low crouched "
            "landing splashing rainwater outward, then explodes forward throwing a fierce spinning punch directly toward "
            "the camera with a glowing cyan energy shockwave, wind tearing through his messy black hair and hoodie, "
            "fast handheld anime action camera, dramatic sakuga fighting physics, neon night rain."
        ),
        "negative_prompt": (
            "static image, frozen body, blurry, deformed hands, extra fingers, extra limbs, photorealistic, "
            "3d cgi, watermark, text, speech bubble, muddy colors"
        ),
        "fx": {
            "step_fps": 12,
            "speedline_windows_s": [[0.70, 1.95]],
            "impact_times_s": [0.40, 1.38],
            "letterbox_windows_s": [[0.0, 2.04]],
            "stamps": [[1.35, 1.82, "BAM!"]],
        },
    },
]


def prepare_bundle(bundle_dir: Path, username: str, source_images: list[Path], shots: list[dict]) -> str:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for src, sh in zip(source_images, shots):
        shutil.copy2(src, bundle_dir / sh["image_file"])
    (bundle_dir / "shots.json").write_text(json.dumps({"shots": shots}, indent=2) + "\n", encoding="utf-8")
    dataset_id = f"{username}/{ANIME_DATASET_SLUG}"
    (bundle_dir / "dataset-metadata.json").write_text(
        json.dumps({"title": "CreatorOS Anime I2V Bundle", "id": dataset_id, "licenses": [{"name": "other"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return dataset_id


def upload_bundle(bundle_dir: Path, dataset_id: str) -> None:
    exists = _kaggle_cmd(["datasets", "status", dataset_id], check=False, timeout=30)
    if exists.returncode == 0 and "not found" not in (exists.stdout + exists.stderr).lower():
        logger.info(f"Updating Kaggle dataset {dataset_id}...")
        _kaggle_cmd(["datasets", "version", "-p", str(bundle_dir), "-m", "CreatorOS anime shots update", "--dir-mode", "zip"], timeout=180)
    else:
        logger.info(f"Creating private Kaggle dataset {dataset_id}...")
        _kaggle_cmd(["datasets", "create", "-p", str(bundle_dir), "--dir-mode", "zip"], timeout=180)


def prepare_kernel(work_dir: Path, username: str, dataset_id: str, accelerator: str = "NvidiaTeslaT4") -> str:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NOTEBOOK_SRC, work_dir / "notebook.ipynb")
    kernel_id = f"{username}/{ANIME_KERNEL_SLUG}"
    (work_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_id,
                "title": ANIME_KERNEL_SLUG,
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


def concat_finished_clips(clip_paths: list[Path], out_mp4: Path) -> None:
    eco = load_active_eco_profile()
    ffmpeg = resolve_ffmpeg()
    lst = out_mp4.parent / "concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in clip_paths), encoding="utf-8")
    tmp = out_mp4.with_suffix(".tmp.mp4")
    res = subprocess.run(
        wrap_command([
            ffmpeg, *ffmpeg_thread_args(eco), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "0", "-i", str(lst),
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
            "-movflags", "+faststart", str(tmp),
        ], eco),
        env=build_eco_env(eco), capture_output=True, text=True, timeout=180, check=False,
    )
    lst.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg concat failed: {res.stderr[-800:]}")
    os.replace(tmp, out_mp4)


def run_anime_demo(
    *,
    username: str = DEFAULT_USERNAME,
    out_project: str = "anime-physics-demo-001",
    source_image: Path = OUTPUT_DIR / "red-door-001" / "visuals" / "shot_04.png",
    poll_seconds: float = 20.0,
    max_wait_seconds: float = 1800.0,
    dry_run: bool = False,
    reuse_download_dir: Path | None = None,
) -> dict:
    proj_dir = OUTPUT_DIR / out_project
    raw_dir = proj_dir / "raw_kaggle"
    fx_dir = proj_dir / "fx_clips"
    staging = OUTPUT_DIR / "_kaggle_staging" / out_project
    bundle_dir = staging / "bundle"
    kernel_dir = staging / "kernel"
    dl_dir = reuse_download_dir or (staging / "downloads")

    shots = DEFAULT_SHOTS
    if not reuse_download_dir:
        dataset_id = prepare_bundle(bundle_dir, username, [source_image, source_image], shots)
        kernel_id = prepare_kernel(kernel_dir, username, dataset_id)
        if dry_run:
            return {
                "dry_run": True,
                "dataset_id": dataset_id,
                "kernel_id": kernel_id,
                "auth": check_credentials(),
                "bundle_dir": str(bundle_dir),
                "kernel_dir": str(kernel_dir),
                "shots": [s["id"] for s in shots],
            }
        upload_bundle(bundle_dir, dataset_id)
        # Allow Kaggle dataset indexing briefly
        time.sleep(5)
        logger.info(f"Pushing Kaggle anime I2V kernel {kernel_id} (free T4 GPU)...")
        _kaggle_cmd(["kernels", "push", "-p", str(kernel_dir)], timeout=120)

        deadline = time.monotonic() + max_wait_seconds
        last = ""
        while time.monotonic() < deadline:
            proc = _kaggle_cmd(["kernels", "status", kernel_id], check=False, timeout=30)
            st = (proc.stdout + " " + proc.stderr).strip()
            if st != last:
                logger.info(f"Kaggle status: {st}")
                last = st
            low = st.lower()
            if "complete" in low:
                break
            if any(k in low for k in ("error", "cancel", "failed")):
                raise KaggleRunnerError(f"Kernel terminated: {st}", category="generation_error")
            time.sleep(poll_seconds)
        else:
            raise KaggleRunnerError(f"Timed out after {max_wait_seconds}s", category="timeout")

        dl_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading Kaggle outputs to {dl_dir}...")
        _kaggle_cmd(["kernels", "output", kernel_id, "-p", str(dl_dir)], timeout=300)

    raw_dir.mkdir(parents=True, exist_ok=True)
    zips = sorted(dl_dir.glob("*.zip"))
    if zips:
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(raw_dir)
    for mp4 in sorted(dl_dir.glob("*.mp4")):
        shutil.copy2(mp4, raw_dir / mp4.name)

    fx_dir.mkdir(parents=True, exist_ok=True)
    fx_clips: list[Path] = []
    fx_reports = []
    for sh in shots:
        raw_mp4 = raw_dir / f"{sh['id']}.mp4"
        if not raw_mp4.is_file():
            raise FileNotFoundError(f"Expected Kaggle clip missing: {raw_mp4}")
        fx_mp4 = fx_dir / f"{sh['id']}_fx.mp4"
        cfg = sh["fx"]
        rep = apply_anime_fx(
            raw_mp4,
            fx_mp4,
            width=1080,
            height=1920,
            step_fps=int(cfg.get("step_fps", 12)),
            out_fps=30,
            impact_times_s=list(cfg.get("impact_times_s", [])),
            speedline_windows_s=[tuple(w) for w in cfg.get("speedline_windows_s", [])],
            letterbox_windows_s=[tuple(w) for w in cfg.get("letterbox_windows_s", [])],
            stamps=[(float(a), float(b), str(txt)) for a, b, txt in cfg.get("stamps", [])],
            with_sfx=True,
        )
        fx_clips.append(fx_mp4)
        fx_reports.append(rep)

    final_mp4 = proj_dir / "final.mp4"
    concat_finished_clips(fx_clips, final_mp4)
    qa = run_qa(final_mp4, expected_width=1080, expected_height=1920, expected_fps=30, min_duration=2.5, max_duration=20.0)
    summary = {
        "project": out_project,
        "final_mp4": str(final_mp4),
        "raw_clips": [str(raw_dir / f"{s['id']}.mp4") for s in shots],
        "fx_reports": fx_reports,
        "qa": qa,
    }
    (proj_dir / "render_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.success(f"[anime_runner] FINAL READY: {final_mp4} ({qa['format_duration_s']}s, {qa['file_size_mb']} MB, QA={qa['passed']})")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--username", default=DEFAULT_USERNAME)
    p.add_argument("--out-project", default="anime-physics-demo-001")
    p.add_argument("--source-image", default=str(OUTPUT_DIR / "red-door-001" / "visuals" / "shot_04.png"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reuse-dir", default="")
    args = p.parse_args()
    res = run_anime_demo(
        username=args.username,
        out_project=args.out_project,
        source_image=Path(args.source_image),
        dry_run=args.dry_run,
        reuse_download_dir=Path(args.reuse_dir) if args.reuse_dir else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

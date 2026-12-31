"""Generate Kavi's 5 consistent full-body poses + wide rooftop background under eco_4gb.

Records EXACT kernel peak RSS (`/usr/bin/time -l`), EXACT Metal peak allocation (`mx.get_peak_memory()`),
swap delta, memory pressure, thermal status, and battery level for every single generation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from creatoros.config import ROOT_DIR
from creatoros.resource_guard import (
    build_eco_env,
    load_active_eco_profile,
    save_active_eco_profile,
    wrap_command,
)
from experiments.motionforge.metrics import run_timed_subprocess, sample_system_state, write_json

EXP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXP_DIR / "assets"
RESULTS_DIR = EXP_DIR / "results"
MFLUX_PY = ROOT_DIR / ".venv-mflux" / "bin" / "python"

# Inline shim runs mflux inside .venv-mflux AFTER applying Eco-Cap MLX limits,
# then prints exact Metal peak allocation cleanly!
_SHIM_CODE = """
import sys, json
import mlx.core as mx
from creatoros.resource_guard import apply_mlx_caps, load_active_eco_profile

mode = sys.argv[1]
eco_id = sys.argv[2]
sys.argv = [sys.argv[0]] + sys.argv[3:]
caps = apply_mlx_caps(load_active_eco_profile(eco_id))
print(f"[eco-shim] {json.dumps(caps)}", file=sys.stderr, flush=True)
if mode == "edit":
    from mflux.models.flux2.cli.flux2_edit_generate import main
else:
    from mflux.models.flux2.cli.flux2_generate import main
rc = 0
try:
    res = main()
    if isinstance(res, int):
        rc = res
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else 0
try:
    peak = mx.get_peak_memory()
except Exception:
    peak = mx.metal.get_peak_memory()
print(f"__MOTIONFORGE_MLX_PEAK_GB__={peak / (1024**3):.4f}", flush=True)
sys.exit(rc)
"""


def _cool_wait(label: str, base_s: float) -> None:
    st = sample_system_state()
    print(f"[guard] {label} | thermal={st['thermal_status']} | press={st['memory_pressure_level']} | swap={st['swap_used_mb']}MB | batt={st['battery_percent']}% (AC={st['on_ac']})", flush=True)
    if not st["on_ac"] and st["battery_percent"] is not None and st["battery_percent"] < 30:
        raise RuntimeError(f"Battery safety stop ({st['battery_percent']}% < 30% on battery)")
    sleep_s = 60.0 if st["thermal_status"] == "hot" else (32.0 if st["thermal_status"] == "warm" else base_s)
    if sleep_s > 0:
        time.sleep(sleep_s)


def _run_flux2(
    out_path: Path,
    prompt: str,
    *,
    width: int,
    height: int,
    seed: int,
    steps: int,
    quantize: int,
    tile_size: int,
    eco_id: str,
    ref_path: Path | None = None,
) -> dict:
    eco = load_active_eco_profile(eco_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "edit" if (ref_path and ref_path.is_file()) else "txt2img"
    cli_args = [
        "--model", "flux2-klein-4b",
        "--quantize", str(quantize),
        "--low-ram",
        "--vae-tiling",
        "--vae-tile-size", str(min(tile_size, eco.vae_tile_size)),
        "--mlx-cache-limit-gb", str(eco.cache_limit_gb),
        "--steps", str(steps),
        "--width", str(width),
        "--height", str(height),
        "--seed", str(seed),
        "--prompt", prompt,
        "--output", str(out_path),
    ]
    if mode == "edit":
        cli_args.extend(["--image-paths", str(ref_path)])

    cmd = wrap_command([str(MFLUX_PY), "-c", _SHIM_CODE, mode, eco_id, *cli_args], eco)
    print(f"[gen] {out_path.name} ({mode}, {width}x{height}, eco={eco_id}, cap={eco.memory_limit_gb}GB)...", flush=True)
    stats = run_timed_subprocess(cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=900.0)
    if stats["returncode"] != 0 or not out_path.is_file():
        raise RuntimeError(f"flux2 failed for {out_path.name} (rc={stats['returncode']}): {stats['stderr'][-1000:]}")
    print(
        f"[gen] DONE {out_path.name} in {stats['elapsed_s']}s | "
        f"mlx_peak={stats['peak_mlx_gb']}GB | rss_peak={stats['peak_rss_gb']}GB | "
        f"swap_delta={stats['swap_delta_mb']}MB | thermal={stats['thermal_after']}",
        flush=True,
    )
    return {
        "file": str(out_path),
        "mode": mode,
        "width": width,
        "height": height,
        "seed": seed,
        "elapsed_s": stats["elapsed_s"],
        "peak_mlx_gb": stats["peak_mlx_gb"],
        "peak_rss_gb": stats["peak_rss_gb"],
        "swap_before_mb": stats["swap_before_mb"],
        "swap_after_mb": stats["swap_after_mb"],
        "swap_delta_mb": stats["swap_delta_mb"],
        "thermal_before": stats["thermal_before"],
        "thermal_after": stats["thermal_after"],
        "mem_pressure_before": stats["mem_pressure_before"],
        "mem_pressure_after": stats["mem_pressure_after"],
        "battery_after_pct": stats["battery_after_pct"],
    }


def make_poses_sheet(pose_paths: list[tuple[str, Path]], out_jpg: Path) -> None:
    tw, th = 320, 498
    sheet = Image.new("RGB", (len(pose_paths) * tw, th), (24, 24, 28))
    d = ImageDraw.Draw(sheet)
    for idx, (label, p) in enumerate(pose_paths):
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (idx * tw, 0))
        d.rectangle((idx * tw, 0, idx * tw + tw, 34), fill=(20, 22, 28))
        d.text((idx * tw + 10, 10), label, fill=(255, 200, 96))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=92)


def main() -> None:
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eco_id = cfg["eco_profile"]
    prev_eco = load_active_eco_profile().id
    save_active_eco_profile(eco_id)

    metrics_path = RESULTS_DIR / "gen_metrics.json"
    existing_metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {"assets": {}}
    gen_w, gen_h = cfg["sprite_gen_size"]
    bg_w, bg_h = cfg["background_gen_size"]
    cool_s = float(cfg.get("cooldown_s", 16.0))
    t_total = time.perf_counter()

    try:
        pose_paths: list[tuple[str, Path]] = []
        for idx, pose in enumerate(cfg["poses"]):
            pid = pose["id"]
            out_p = ASSETS_DIR / f"{pid}.png"
            if out_p.is_file() and pid in existing_metrics["assets"]:
                print(f"[gen] Reusing cached {pid}.png", flush=True)
                pose_paths.append((pid, out_p))
                continue
            if idx > 0:
                _cool_wait(f"before {pid}", cool_s)
            ref_p = (ASSETS_DIR / f"{pose['ref']}.png") if pose.get("ref") else None
            full_prompt = f"{cfg['sprite_style']}. Character: {cfg['character_desc']}. Pose: {pose['prompt']}"
            rep = _run_flux2(
                out_p, full_prompt,
                width=gen_w, height=gen_h, seed=pose["seed"],
                steps=cfg["steps"], quantize=cfg["quantize"],
                tile_size=cfg["vae_tile_size"], eco_id=eco_id, ref_path=ref_p,
            )
            existing_metrics["assets"][pid] = rep
            write_json(metrics_path, existing_metrics)
            pose_paths.append((pid, out_p))

        bg = cfg["background"]
        bg_out = ASSETS_DIR / f"{bg['id']}.png"
        if not (bg_out.is_file() and bg["id"] in existing_metrics["assets"]):
            _cool_wait(f"before {bg['id']}", cool_s)
            rep = _run_flux2(
                bg_out, bg["prompt"],
                width=bg_w, height=bg_h, seed=bg["seed"],
                steps=cfg["steps"], quantize=cfg["quantize"],
                tile_size=cfg["vae_tile_size"], eco_id=eco_id, ref_path=None,
            )
            existing_metrics["assets"][bg["id"]] = rep
            write_json(metrics_path, existing_metrics)

        make_poses_sheet(pose_paths, RESULTS_DIR / "poses_sheet.jpg")
        existing_metrics["eco_profile"] = eco_id
        existing_metrics["total_gen_wall_s"] = round(time.perf_counter() - t_total, 2)
        write_json(metrics_path, existing_metrics)
        print(f"[gen] ALL ASSETS READY in {existing_metrics['total_gen_wall_s']}s -> {RESULTS_DIR / 'poses_sheet.jpg'}", flush=True)
    finally:
        save_active_eco_profile(prev_eco)
        print(f"[eco] Restored profile -> {prev_eco}", flush=True)


if __name__ == "__main__":
    main()

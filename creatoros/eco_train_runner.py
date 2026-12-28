"""Eco-Cap `mflux-train` LoRA Runner (fixed RAM + E-cores + duty-cycle + auto-resume).

Generates 100% `mflux 0.25.0`-compliant `train_config.json` files (verified against `mflux-train --dry-run`)
and runs LoRA fine-tuning under strict Eco-Cap governance:
- Calls `mx.set_memory_limit` & `mx.set_cache_limit` BEFORE loading any model weights
- Enables `low_ram: true` (disk-backed latent cache, evicts text encoder after encoding)
- Enables `gradient_checkpointing: true` (constant activation memory)
- Injects a safe per-step hook into `TrainingState.should_save` for:
    * live step/RAM/thermal/battery JSON telemetry
    * inter-step cooling duty-cycle pauses (`mx.clear_cache()` + `time.sleep`)
    * cooperative stop file / battery / critical-pressure -> raises `StopTrainingException` -> auto-saves checkpoint zip!

Config-generation helpers import cleanly inside `.venv-core` (no MLX import required).
Actual training runs inside `.venv-mflux` under `taskpolicy -b nice -n <level>`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from creatoros.resource_guard import (
    LORAS_DIR,
    ROOT_DIR,
    EcoProfile,
    apply_mlx_caps,
    duty_cycle_pause,
    get_battery_status,
    get_mlx_memory_snapshot,
    load_active_eco_profile,
)

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"

# Verified exact layer paths from installed `mflux 0.25.0` Flux2Transformer & AnimaTransformer
def _default_lora_targets(model: str, rank: int) -> list[dict]:
    m = (model or "flux2-klein-4b").strip().lower()
    if "anima" in m:
        return [
            {"module_path": "blocks.{block}.self_attn.q_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.self_attn.k_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.self_attn.v_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.self_attn.output_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.cross_attn.q_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.cross_attn.k_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.cross_attn.v_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
            {"module_path": "blocks.{block}.cross_attn.output_proj", "blocks": {"start": 0, "end": 28}, "rank": rank, "alpha": rank},
        ]
    # FLUX.2 [klein] 4B: 5 double-stream blocks + 20 single-stream blocks (exact attribute names verified!)
    return [
        {"module_path": "transformer_blocks.{block}.attn.to_q", "blocks": {"start": 0, "end": 5}, "rank": rank, "alpha": rank},
        {"module_path": "transformer_blocks.{block}.attn.to_k", "blocks": {"start": 0, "end": 5}, "rank": rank, "alpha": rank},
        {"module_path": "transformer_blocks.{block}.attn.to_v", "blocks": {"start": 0, "end": 5}, "rank": rank, "alpha": rank},
        {"module_path": "transformer_blocks.{block}.attn.to_out", "blocks": {"start": 0, "end": 5}, "rank": rank, "alpha": rank},
        {"module_path": "single_transformer_blocks.{block}.attn.to_qkv_mlp_proj", "blocks": {"start": 0, "end": 20}, "rank": rank, "alpha": rank},
        {"module_path": "single_transformer_blocks.{block}.attn.to_out", "blocks": {"start": 0, "end": 20}, "rank": rank, "alpha": rank},
    ]


def _find_cached_model_path(model: str) -> str | None:
    repo_map = {
        "flux2-klein-4b": "mflux-community/flux2-klein-4b-mflux-q4",
        "anima-base": "mflux-community/anima-base-mflux-q4",
        "anima-turbo": "mflux-community/anima-turbo-mflux-q4",
    }
    repo = repo_map.get(model.strip().lower())
    if not repo:
        return None
    snaps = HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots"
    if not snaps.is_dir():
        return None
    for s in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if s.is_dir() and any(s.iterdir()):
            return str(s)
    return None


def inspect_dataset_readiness(dataset_dir: Path) -> dict:
    """Count images, caption coverage, and check for missing `.txt` files required by `mflux-train`."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    imgs = sorted(p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in exts) if dataset_dir.is_dir() else []
    missing_captions = [p.name for p in imgs if not p.with_suffix(".txt").is_file()]
    return {
        "dataset_dir": str(dataset_dir),
        "image_count": len(imgs),
        "missing_captions": missing_captions,
        "ready_for_dry_run": len(imgs) > 0 and len(missing_captions) == 0,
    }


def build_mflux_train_config(
    dataset_dir: Path,
    *,
    slug: str | None = None,
    base_model: str = "flux2-klein-4b",
    profile: EcoProfile | None = None,
    num_epochs: int = 20,
    steps: int = 4,
    guidance: float = 0.0,
    learning_rate: float = 1e-4,
    lora_rank: int | None = None,
    max_resolution: int | None = None,
    save_frequency: int = 25,
    seed: int = 42,
) -> dict:
    """Build an exact `mflux 0.25.0`-compliant `train_config.json` tuned to the active EcoProfile."""
    prof = profile or load_active_eco_profile()
    name = (slug or dataset_dir.name).strip()
    rank = int(lora_rank or prof.train_lora_rank)
    max_res = int(max_resolution or prof.train_max_res)
    out_dir = LORAS_DIR / name

    # Normalize model id: mflux-train requires anima-base (not anima-turbo) for Anima training
    model_id = "anima-base" if "anima" in base_model.lower() else base_model.strip()
    cfg: dict = {
        "model": model_id,
        "data": str(dataset_dir.resolve()),
        "seed": int(seed),
        "steps": int(steps if model_id == "flux2-klein-4b" else 30),
        "guidance": float(guidance if model_id == "flux2-klein-4b" else 4.0),
        "quantize": int(prof.train_quantize),
        "max_resolution": max_res,
        "low_ram": True,
        "cache_limit_gb": float(prof.cache_limit_gb),
        "gradient_checkpointing": True,
        "training_loop": {
            "num_epochs": max(1, int(num_epochs)),
            "batch_size": 1,
            "timestep_type": "sigmoid",
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": float(learning_rate),
            "lr_schedule": "cosine",
            "lr_warmup_steps": 5,
            "max_grad_norm": 1.0,
            "gradient_accumulation_steps": int(prof.train_grad_accum),
        },
        "checkpoint": {
            "save_frequency": max(5, int(save_frequency)),
            "output_path": str(out_dir.resolve()),
        },
        "lora_layers": {
            "targets": _default_lora_targets(model_id, rank),
        },
    }
    # Surface local cached model snapshot path transparently for offline/quantized awareness
    # (note: mflux-train cli disables PrequantizedResolution by default in #938)
    cached = _find_cached_model_path(model_id)
    if cached:
        cfg["_creatoros_local_cached_model_path"] = cached
        cfg["_creatoros_note"] = (
            "mflux-train CLI disables PrequantizedResolution (#938) by default; "
            "leave `model_path` unset to train from upstream weights (recommended by mflux) "
            "or set `model_path` explicitly if testing a local checkpoint."
        )
    return cfg


def write_dataset_train_config(
    dataset_dir: Path,
    *,
    slug: str | None = None,
    base_model: str = "flux2-klein-4b",
    profile: EcoProfile | None = None,
    **kwargs,
) -> Path:
    """Write `train_config.json` (strict mflux schema, stripping `_creatoros_*` metadata keys) + sidecar note."""
    full = build_mflux_train_config(dataset_dir, slug=slug, base_model=base_model, profile=profile, **kwargs)
    notes = {k: v for k, v in full.items() if k.startswith("_creatoros_")}
    clean = {k: v for k, v in full.items() if not k.startswith("_creatoros_")}
    cfg_path = dataset_dir / "train_config.json"
    cfg_path.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    if notes:
        (dataset_dir / "train_notes.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def list_loras_and_checkpoints() -> dict:
    """Scan `assets/loras/` for trained `.safetensors` adapters and resumable checkpoint zips."""
    LORAS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    loras = []
    for p in sorted(LORAS_DIR.rglob("*"), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT_DIR))
        mb = round(p.stat().st_size / (1024 * 1024), 2)
        if p.suffix.lower() == ".zip":
            checkpoints.append({"name": p.name, "rel_path": rel, "abs_path": str(p), "size_mb": mb, "run_dir": p.parent.name})
        elif p.suffix.lower() == ".safetensors":
            loras.append({"name": p.name, "rel_path": rel, "abs_path": str(p), "size_mb": mb, "run_dir": p.parent.name})
    return {"loras": loras[:30], "checkpoints": checkpoints[:30]}


def _install_eco_step_hook(profile: EcoProfile, stop_file: Path | None) -> None:
    """Hook `TrainingState.should_save` (called every micro-batch) for cooling, RAM cap telemetry & clean stop."""
    from mflux.models.common.training.state.training_state import TrainingState
    from mflux.utils.exceptions import StopTrainingException

    orig_should_save = TrainingState.should_save

    def _eco_should_save(self, training_spec):
        step = int(self.iterator.num_iterations)
        if step > 0 and step % profile.duty_every_n_steps == 0:
            res = duty_cycle_pause(
                profile,
                step=step,
                stop_file=stop_file,
                clear_mlx=True,
                progress_cb=lambda m: print(m, flush=True),
            )
            mem = res["mem"]
            th = res["thermal"]
            bt = res["battery"]
            print(
                f"[eco-train] {json.dumps({'step': step, 'active_gb': mem['active_gb'], 'peak_gb': mem['peak_gb'], 'cache_gb': mem['cache_gb'], 'thermal': th['thermal_status'], 'pressure': th['memory_pressure'], 'battery_pct': bt['percent'], 'on_ac': bt['on_ac'], 'slept_s': res['slept_s']})}",
                flush=True,
            )
            if res["should_stop"]:
                raise StopTrainingException(res["stop_reason"])
        return orig_should_save(self, training_spec)

    TrainingState.should_save = _eco_should_save


def run_eco_lora_train(
    *,
    config_path: Path | None = None,
    resume_path: Path | None = None,
    profile_id: str | None = None,
    dry_run: bool = False,
    stop_file: Path | None = None,
) -> dict:
    """Run or dry-run `mflux-train` inside `.venv-mflux` under strict Eco-Cap memory & thermal control."""
    prof = load_active_eco_profile(profile_id)
    if bool(config_path) == bool(resume_path):
        raise ValueError("Provide exactly one of --config or --resume")

    # Apply hard Metal limits BEFORE touching any model class!
    caps = apply_mlx_caps(prof)
    batt = get_battery_status()
    print(f"[eco-train] Active profile={prof.id} caps={json.dumps(caps)} battery={json.dumps(batt)}", flush=True)

    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.models.common.training.runner import TrainingRunner
    from mflux.models.common.training.state.training_spec import TrainingSpec
    from mflux.utils.exceptions import StopTrainingException

    with PrequantizedResolution.disabled():
        if dry_run:
            spec = TrainingSpec.resolve(
                config_path=str(config_path) if config_path else None,
                resume_path=str(resume_path) if resume_path else None,
                create_output_dir=False,
            )
            summary = {
                "ok": True,
                "dry_run": True,
                "profile": prof.id,
                "memory_limit_gb": prof.memory_limit_gb,
                "cache_limit_gb": prof.cache_limit_gb,
                "e_cores_only": prof.e_cores_only,
                "cpu_threads": prof.cpu_threads,
                "duty_sleep_s": prof.duty_sleep_s,
                "model": spec.model,
                "quantize": spec.quantize,
                "low_ram": spec.low_ram,
                "gradient_checkpointing": spec.gradient_checkpointing,
                "max_resolution": spec.max_resolution,
                "grad_accum": spec.optimizer.gradient_accumulation_steps,
                "data_items": len(spec.data),
                "lora_targets": len(spec.lora_layers.targets),
                "output_path": spec.checkpoint.output_path,
            }
            print("[eco-train] DRY_RUN_OK " + json.dumps(summary), flush=True)
            return summary

        if batt["has_battery"] and not batt["on_ac"] and batt["percent"] <= prof.battery_stop_pct:
            raise RuntimeError(f"Battery {batt['percent']}% is at/below Eco stop limit {prof.battery_stop_pct}%.")

        _install_eco_step_hook(prof, stop_file)
        t0 = time.perf_counter()
        stopped_reason = ""
        try:
            _, spec = TrainingRunner.train(
                config_path=str(config_path) if config_path else None,
                resume_path=str(resume_path) if resume_path else None,
            )
            out_path = spec.checkpoint.output_path
        except StopTrainingException as exc:
            stopped_reason = str(exc)
            out_path = ""
            print(f"[eco-train] GRACEFUL_STOP {stopped_reason}", flush=True)
        finally:
            if stop_file and stop_file.is_file():
                stop_file.unlink(missing_ok=True)
        elapsed = round(time.perf_counter() - t0, 2)
        mem = get_mlx_memory_snapshot()
        result = {
            "ok": True,
            "stopped_gracefully": bool(stopped_reason),
            "stop_reason": stopped_reason,
            "elapsed_s": elapsed,
            "profile": prof.id,
            "peak_mlx_gb": mem["peak_gb"],
            "output_path": out_path,
            "artifacts": list_loras_and_checkpoints(),
        }
        print("[eco-train] DONE " + json.dumps(result), flush=True)
        return result


def main() -> None:
    p = argparse.ArgumentParser(description="Eco-Cap mflux-train LoRA runner (fixed RAM + E-cores + duty-cycle).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", type=Path)
    g.add_argument("--resume", type=Path)
    p.add_argument("--profile", default=None, help="eco_4gb | balanced_6gb | fast_8gb")
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    try:
        run_eco_lora_train(
            config_path=args.config,
            resume_path=args.resume,
            profile_id=args.profile,
            dry_run=args.dry_run,
            stop_file=args.stop_file,
        )
    except Exception as exc:
        print(f"[eco-train] ERROR {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

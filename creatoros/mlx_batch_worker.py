"""3-Stage Chunked Low-RAM MLX Batch Worker (runs inside .venv-mflux).

Solves the 16 GB Apple Silicon RAM ceiling cleanly without crashing or reloading per image:
  Stage A (Encode chunk): Load FLUX.1 Schnell q4 ONCE -> encode all N prompts into prompt_cache
                          -> mx.eval() -> DELETE T5-XXL + CLIP text encoders (~4.5+ GB freed!)
  Stage B (Generate chunk): Apply 256px tiled VAE + 1 GB Metal cache cap -> generate each shot
                            (with optional img2img reference image & strength!) -> gc + mx.clear_cache()
  Stage C (Exit): Process terminates cleanly -> 100% of Metal memory returns to macOS!

Usage:
    .venv-mflux/bin/python -m creatoros.mlx_batch_worker --manifest /tmp/batch.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _find_cached_schnell() -> str | None:
    hub = Path.home() / ".cache/huggingface/hub/models--mflux-community--flux-1-schnell-mflux-q4/snapshots"
    if not hub.is_dir():
        return None
    snaps = sorted(hub.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for s in snaps:
        if s.is_dir() and any(s.iterdir()):
            return str(s)
    return None


def run_batch(manifest_path: Path) -> None:
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.vae.tiling_config import TilingConfig
    from mflux.models.flux.model.flux_text_encoder.prompt_encoder import PromptEncoder
    from mflux.models.flux.variants.txt2img.flux import Flux1

    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs: list[dict] = spec.get("jobs", [])
    if not jobs:
        print(json.dumps({"ok": True, "generated": []}))
        return

    from creatoros.resource_guard import apply_mlx_caps, duty_cycle_pause, load_active_eco_profile

    eco = load_active_eco_profile(spec.get("eco_profile"))
    caps = apply_mlx_caps(eco)
    print(f"[chunk-worker] Eco-Cap active: {json.dumps(caps)}", file=sys.stderr, flush=True)

    quantize = int(spec.get("quantize", 4))
    tile_size = int(spec.get("vae_tile_size", eco.vae_tile_size))
    cache_limit_gb = float(spec.get("mlx_cache_limit_gb", eco.cache_limit_gb))
    lora_paths = spec.get("lora_paths") or None
    lora_scales = spec.get("lora_scales") or None

    cached_path = _find_cached_schnell() if quantize == 4 else None
    t_load = time.perf_counter()
    print(f"[chunk-worker] Stage A: Loading Flux1 (q{quantize}, offline={bool(cached_path)})...", file=sys.stderr, flush=True)
    model = Flux1(
        quantize=None if cached_path else quantize,
        model_path=cached_path,
        lora_paths=lora_paths,
        lora_scales=lora_scales,
        model_config=ModelConfig.schnell(),
    )
    model.tiling_config = TilingConfig(
        vae_decode_tile_size=tile_size,
        vae_decode_overlap=16,
        vae_encode_tiled=True,
        vae_encode_tile_size=tile_size,
    )
    mx.set_cache_limit(int(cache_limit_gb * (1000 ** 3)))
    mx.clear_cache()
    mx.reset_peak_memory()
    load_s = round(time.perf_counter() - t_load, 2)
    print(f"[chunk-worker] Loaded in {load_s}s. Pre-encoding {len(jobs)} prompt(s)...", file=sys.stderr, flush=True)

    # Stage A: Pre-encode ALL prompts while T5/CLIP are loaded, materialize tensors, then EVICT encoders!
    for j in jobs:
        pe, ppe = PromptEncoder.encode_prompt(
            prompt=j["prompt"],
            prompt_cache=model.prompt_cache,
            t5_tokenizer=model.tokenizers["t5"],
            clip_tokenizer=model.tokenizers["clip"],
            t5_text_encoder=model.t5_text_encoder,
            clip_text_encoder=model.clip_text_encoder,
        )
        mx.eval(pe, ppe)

    model.t5_text_encoder = None
    model.clip_text_encoder = None
    gc.collect()
    mx.clear_cache()
    after_evict_gb = round(mx.get_active_memory() / (1000 ** 3), 2)
    print(f"[chunk-worker] Evicted T5+CLIP encoders! Active MLX RAM: {after_evict_gb} GB", file=sys.stderr, flush=True)

    # Stage B: Generate each shot sequentially with Metal cache clearing between chunks!
    results: list[dict] = []
    for idx, j in enumerate(jobs, start=1):
        out_path = Path(j["out_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()

        img_ref = j.get("image_path")
        img_strength = float(j.get("image_strength", 0.45)) if img_ref else None
        if img_ref and not Path(img_ref).is_file():
            img_ref = None
            img_strength = None

        t0 = time.perf_counter()
        print(
            f"[chunk-worker] Stage B ({idx}/{len(jobs)}): {out_path.name} "
            f"({j['width']}x{j['height']}, steps={j['steps']}, img2img={bool(img_ref)})...",
            file=sys.stderr,
            flush=True,
        )
        image = model.generate_image(
            seed=int(j["seed"]),
            prompt=j["prompt"],
            num_inference_steps=int(j["steps"]),
            width=int(j["width"]),
            height=int(j["height"]),
            guidance=float(j.get("guidance", 3.5)),
            image_path=img_ref,
            image_strength=img_strength,
        )
        image.save(path=str(out_path), overwrite=True)
        elapsed = round(time.perf_counter() - t0, 2)
        peak_gb = round(mx.get_peak_memory() / (1000 ** 3), 2)

        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "hash": j["hash"],
                    "model": "schnell",
                    "seed": int(j["seed"]),
                    "width": int(j["width"]),
                    "height": int(j["height"]),
                    "steps": int(j["steps"]),
                    "quantize": quantize,
                    "image_ref": img_ref,
                    "image_strength": img_strength,
                    "elapsed_s": elapsed,
                    "peak_mlx_gb": peak_gb,
                    "prompt": j["prompt"],
                    "chunked_batch": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        results.append({"out_path": str(out_path), "elapsed_s": elapsed, "peak_mlx_gb": peak_gb})
        print(f"[chunk-worker] Saved {out_path.name} in {elapsed}s (peak MLX: {peak_gb} GB)", file=sys.stderr, flush=True)
        if idx < len(jobs):
            pause = duty_cycle_pause(
                eco,
                step=idx,
                clear_mlx=True,
                progress_cb=lambda m: print(m, file=sys.stderr, flush=True),
            )
            if pause["should_stop"]:
                print(f"[chunk-worker] Stopping early safely: {pause['stop_reason']}", file=sys.stderr, flush=True)
                break
        else:
            gc.collect()
            mx.clear_cache()

    print(json.dumps({"ok": True, "load_s": load_s, "generated": results}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    run_batch(args.manifest)


if __name__ == "__main__":
    main()

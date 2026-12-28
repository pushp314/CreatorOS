"""Local Apple Silicon MLX image generator using mflux (single-shot + chunked low-RAM batch).

Features:
- SHA-256 prompt/ref caching so identical shots are never regenerated!
- img2img reference image support (--image PATH STRENGTH) for character/composition control
- 3-stage chunked batch worker (encodes all prompts once -> evicts T5+CLIP -> denoises sequentially)
- Supports Schnell (Apache 2.0, installed), FLUX.2 Klein 4B (Apache 2.0), and Anima-Turbo (NC)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from loguru import logger

from creatoros.config import ROOT_DIR
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command

MFLUX_PYTHON = ROOT_DIR / ".venv-mflux" / "bin" / "python"
MFLUX_BIN = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate"
MFLUX_ANIMA_BIN = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate-anima"
MFLUX_FLUX2_BIN = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate-flux2"
MFLUX_FLUX2_EDIT_BIN = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate-flux2-edit"


def _prompt_hash(
    prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    quantize: int,
    model: str = "schnell",
    image_path: str | None = None,
    image_strength: float | None = None,
    lora_path: str | None = None,
) -> str:
    ref_sig = ""
    if image_path and Path(image_path).is_file():
        st = Path(image_path).stat()
        ref_sig = f"{Path(image_path).name}:{st.st_size}:{int(st.st_mtime)}:{image_strength}"
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "seed": seed,
            "w": width,
            "h": height,
            "steps": steps,
            "q": quantize,
            "ref": ref_sig,
            "lora": lora_path or "",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _resolve_full_prompt(prompt: str, character_bible_path: Path | None) -> str:
    full_prompt = prompt.strip()
    if character_bible_path and character_bible_path.is_file():
        bible = json.loads(character_bible_path.read_text(encoding="utf-8"))
        full_prompt = f"{bible['style_prefix']}. {full_prompt}"
    return full_prompt


def generate_still_mlx(
    prompt: str,
    out_path: Path,
    *,
    character_bible_path: Path | None = None,
    seed: int = 4096,
    width: int = 576,
    height: int = 1024,
    steps: int = 4,
    quantize: int = 4,
    model: str = "schnell",
    image_path: str | Path | None = None,
    image_strength: float = 0.45,
    edit_refs: list[str] | None = None,
    lora_path: str | None = None,
    lora_scale: float = 0.85,
    vae_tile_size: int = 256,
    timeout: float = 600.0,
) -> Path:
    """Generate one vertical still image locally via mflux (supports img2img, multi-ref flux2-edit & LoRA)."""
    valid_refs = [str(p) for p in (edit_refs or []) if p and Path(p).is_file()]
    use_flux2_edit = bool(valid_refs) and model.startswith("flux2")
    bin_path = MFLUX_FLUX2_EDIT_BIN if use_flux2_edit else (MFLUX_ANIMA_BIN if model.startswith("anima") else (MFLUX_FLUX2_BIN if model.startswith("flux2") else MFLUX_BIN))
    if not bin_path.is_file():
        raise FileNotFoundError(f"mflux binary not found at {bin_path}")

    full_prompt = _resolve_full_prompt(prompt, character_bible_path)
    img_str = str(image_path) if (image_path and Path(image_path).is_file()) else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".meta.json")
    hash_ref = "|".join(valid_refs) if use_flux2_edit else img_str
    phash = _prompt_hash(full_prompt, seed, width, height, steps, quantize, model, hash_ref, image_strength if img_str else None, lora_path)

    if out_path.is_file() and meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("hash") == phash:
                logger.info(f"Reusing cached MLX still: {out_path.name} ({phash})")
                return out_path
        except Exception:
            pass

    if out_path.exists():
        out_path.unlink()

    eco = load_active_eco_profile()
    eff_tile = min(vae_tile_size, eco.vae_tile_size)
    cmd = [
        str(bin_path),
        "--model", model,
        "--quantize", str(quantize),
        "--low-ram",
        "--vae-tiling",
        "--vae-tile-size", str(eff_tile),
        "--mlx-cache-limit-gb", str(eco.cache_limit_gb),
        "--steps", str(steps),
        "--width", str(width),
        "--height", str(height),
        "--seed", str(seed),
        "--prompt", full_prompt,
        "--output", str(out_path),
    ]
    if use_flux2_edit:
        cmd.extend(["--image-paths", *valid_refs])
    elif img_str and not model.startswith("anima"):
        cmd.extend(["--image", img_str, str(image_strength)])
    if model.startswith("anima"):
        cmd.extend(["--negative-prompt", "text, logo, watermark, signature, white border, frame"])
    if lora_path:
        cmd.extend(["--lora", lora_path, str(lora_scale)])

    t0 = time.perf_counter()
    logger.info(
        f"Generating MLX still ({model} q{quantize}, {width}x{height}, eco={eco.id}, "
        f"cap={eco.memory_limit_gb}GB, img2img={bool(img_str)}): {out_path.name}..."
    )
    proc = subprocess.run(
        wrap_command(cmd, eco),
        env=build_eco_env(eco),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"mflux failed ({proc.returncode}): {proc.stderr[-1200:]}")
    elapsed = round(time.perf_counter() - t0, 2)
    meta_path.write_text(
        json.dumps(
            {
                "hash": phash,
                "model": model,
                "seed": seed,
                "width": width,
                "height": height,
                "steps": steps,
                "quantize": quantize,
                "image_ref": img_str,
                "image_strength": image_strength if img_str else None,
                "elapsed_s": elapsed,
                "prompt": full_prompt,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.success(f"Generated {out_path.name} in {elapsed:.1f}s")
    return out_path


def generate_batch_mlx(
    items: list[dict],
    *,
    character_bible_path: Path | None = None,
    quantize: int = 4,
    model: str = "schnell",
    vae_tile_size: int = 256,
    lora_path: str | None = None,
    lora_scale: float = 0.85,
    timeout: float = 1800.0,
) -> list[Path]:
    """Generate multiple stills in ONE chunked low-RAM MLX batch (loads model once, evicts T5+CLIP!)."""
    pending: list[dict] = []
    out_paths: list[Path] = []
    for it in items:
        out_path = Path(it["out_path"])
        out_paths.append(out_path)
        full_prompt = _resolve_full_prompt(it["prompt"], character_bible_path)
        seed = int(it.get("seed", 4096))
        width = int(it.get("width", 576))
        height = int(it.get("height", 1024))
        steps = int(it.get("steps", 4))
        img_ref = str(it["image_path"]) if (it.get("image_path") and Path(it["image_path"]).is_file()) else None
        img_str = float(it.get("image_strength", 0.45)) if img_ref else None
        edit_refs = [str(p) for p in (it.get("edit_refs") or []) if p and Path(p).is_file()]
        hash_ref = "|".join(edit_refs) if edit_refs else img_ref
        phash = _prompt_hash(full_prompt, seed, width, height, steps, quantize, model, hash_ref, img_str, lora_path)

        meta_path = out_path.with_suffix(".meta.json")
        if out_path.is_file() and meta_path.is_file():
            try:
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                if old.get("hash") == phash:
                    logger.info(f"Reusing cached MLX still: {out_path.name} ({phash})")
                    continue
            except Exception:
                pass
        pending.append(
            {
                "hash": phash,
                "prompt": full_prompt,
                "out_path": str(out_path),
                "seed": seed,
                "width": width,
                "height": height,
                "steps": steps,
                "image_path": img_ref,
                "image_strength": img_str,
                "edit_refs": edit_refs,
            }
        )

    if not pending:
        return out_paths

    # For non-schnell models or single-image jobs, use single CLI call cleanly
    if model != "schnell" or len(pending) == 1:
        for p in pending:
            generate_still_mlx(
                p["prompt"],
                Path(p["out_path"]),
                seed=p["seed"],
                width=p["width"],
                height=p["height"],
                steps=p["steps"],
                quantize=quantize,
                model=model,
                image_path=p["image_path"],
                image_strength=p["image_strength"] or 0.45,
                edit_refs=p["edit_refs"] or None,
                lora_path=lora_path,
                lora_scale=lora_scale,
                vae_tile_size=vae_tile_size,
            )
        return out_paths

    # Chunked 3-stage warm batch worker for 2+ FLUX.1 Schnell shots!
    eco = load_active_eco_profile()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        manifest_path = Path(tf.name)
        json.dump(
            {
                "quantize": quantize,
                "vae_tile_size": min(vae_tile_size, eco.vae_tile_size),
                "mlx_cache_limit_gb": eco.cache_limit_gb,
                "eco_profile": eco.id,
                "lora_paths": [lora_path] if lora_path else None,
                "lora_scales": [lora_scale] if lora_path else None,
                "jobs": pending,
            },
            tf,
            indent=2,
        )
    try:
        logger.info(f"Launching chunked Eco-Cap ({eco.id}) MLX batch worker for {len(pending)} shot(s)...")
        proc = subprocess.run(
            wrap_command([str(MFLUX_PYTHON), "-m", "creatoros.mlx_batch_worker", "--manifest", str(manifest_path)], eco),
            cwd=str(ROOT_DIR),
            env=build_eco_env(eco),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            logger.warning(f"Batch worker stderr:\n{proc.stderr[-1500:]}")
            raise RuntimeError(f"mlx_batch_worker failed ({proc.returncode}): {proc.stderr[-800:]}")
        logger.success(f"Chunked batch completed: {proc.stdout.strip()[-240:]}")
    finally:
        manifest_path.unlink(missing_ok=True)
    return out_paths

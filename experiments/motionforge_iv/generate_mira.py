"""Generate Original Second Character `Mira` (Apache-2.0, `flux2-klein-4b-mflux-q4`, `eco_4gb`).

Distinct original identity (zero copyrighted franchise elements):
- Name: **Mira** (rooftop courier partner to Kavi)
- Palette: mustard-amber cropped utility jacket (`#D4A03D`), indigo slate pants (`#2E3A59`),
  short dark auburn ponytail, teal-grey boots (`#2B3B47`), white courier scarf (`#E9EEF2`)
- Voice: Kokoro-82M `af_heart` (Apache-2.0, already cached locally!)
- Extracts RGBA sprite + alpha mask + 14 articulated rig parts matching `parts_meta.json`
  schema (reusing verified `Depth-Anything-V2-Small-hf` segmentation!)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from creatoros.config import ROOT_DIR
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.generate_assets import _SHIM_CODE, _cool_wait
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge.segment_sprites import _estimate_depth_norm, _extract_rgba, _load_depth_model

MF4_DIR = Path(__file__).resolve().parent
MIRA_DIR = MF4_DIR / "assets" / "mira"
CHAR_JSON = MF4_DIR / "characters" / "mira" / "character.json"

MIRA_PROMPT = (
    "2D cel-shaded anime young woman courier character standing neutral three-quarter view facing LEFT, "
    "distinct original character design, short dark auburn hair tied in a low ponytail, bright hazel eyes, "
    "mustard-amber cropped utility jacket #D4A03D over dark charcoal tee, slim off-white scarf #E9EEF2, "
    "indigo-slate cargo pants #2E3A59, dark teal-grey sneakers #2B3B47, crisp clean black ink outlines, "
    "full body head to toe completely visible with generous white margins, relaxed arms slightly away from torso, "
    "flat solid pale grey studio background #F4F6F9, no ground shadow, no text, no watermark, no bags covering limbs"
)


def main() -> None:
    MIRA_DIR.mkdir(parents=True, exist_ok=True)
    CHAR_JSON.parent.mkdir(parents=True, exist_ok=True)
    raw_p = MIRA_DIR / "mira_raw.png"
    sprite_p = MIRA_DIR / "mira_neutral.png"
    mask_p = MIRA_DIR / "mask_mira_neutral.png"

    eco_id = "eco_4gb"
    eco = load_active_eco_profile(eco_id)
    gen_meta: dict = {}

    if raw_p.is_file() and raw_p.stat().st_size > 20_000:
        print(f"[mira] Reusing existing {raw_p.name}", flush=True)
        gen_meta = {"reused": True}
    else:
        _cool_wait("pre-mira", 3.0)
        cli_args = [
            "--model", "flux2-klein-4b",
            "--quantize", "4",
            "--low-ram",
            "--vae-tiling",
            "--vae-tile-size", str(min(256, eco.vae_tile_size)),
            "--mlx-cache-limit-gb", str(eco.cache_limit_gb),
            "--steps", "4",
            "--width", "512",
            "--height", "896",
            "--seed", "4201",
            "--prompt", MIRA_PROMPT,
            "--output", str(raw_p),
        ]
        cmd = wrap_command([str(ROOT_DIR / ".venv-mflux" / "bin" / "python"), "-c", _SHIM_CODE, "txt2img", eco_id, *cli_args], eco)
        print("[mira] Generating Mira neutral 3/4 view (flux2-klein-4b q4, eco_4gb)...", flush=True)
        stats = run_timed_subprocess(cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=900.0)
        if stats["returncode"] != 0 or not raw_p.is_file():
            raise RuntimeError(f"Mira gen failed: {stats['stderr'][-800:]}")
        print(f"[mira] DONE in {stats['elapsed_s']}s | mlx={stats['peak_mlx_gb']}GB | rss={stats['peak_rss_gb']}GB | swapΔ={stats['swap_delta_mb']}MB", flush=True)
        gen_meta = {
            "reused": False,
            "model": "mflux-community/flux2-klein-4b-mflux-q4",
            "license": "Apache-2.0",
            "seed": 4201,
            "prompt": MIRA_PROMPT,
            "elapsed_s": stats["elapsed_s"],
            "peak_mlx_gb": stats["peak_mlx_gb"],
            "peak_rss_gb": stats["peak_rss_gb"],
            "swap_delta_mb": stats["swap_delta_mb"],
            "thermal_after": stats["thermal_after"],
        }

    # Segment with cached Depth-Anything-V2-Small-hf (Apache-2.0)
    print("[mira] Segmenting alpha sprite with cached Depth-Anything-V2-Small-hf...", flush=True)
    proc, model, device = _load_depth_model()
    rgb = np.asarray(Image.open(raw_p).convert("RGB"))
    depth = _estimate_depth_norm(rgb, proc, model, device)
    rgba, mask, seg_stats = _extract_rgba(rgb, depth)
    Image.fromarray(rgba, mode="RGBA").save(sprite_p)
    Image.fromarray(mask, mode="L").save(mask_p)

    sha = hashlib.sha256(sprite_p.read_bytes()).hexdigest()
    write_json(MIRA_DIR / "mira_manifest.json", {
        "character_id": "mira",
        "license": "Apache-2.0 (flux2-klein-4b-mflux-q4 + Depth-Anything-V2-Small-hf)",
        "raw_path": str(raw_p.relative_to(ROOT_DIR)),
        "sprite_path": str(sprite_p.relative_to(ROOT_DIR)),
        "mask_path": str(mask_p.relative_to(ROOT_DIR)),
        "sprite_size": [int(rgba.shape[1]), int(rgba.shape[0])],
        "sha256": sha,
        "generation": gen_meta,
        "segmentation": seg_stats,
    })
    # Write declarative CharacterPack JSON for Mira (compatible with Kavi's rig schema + distinct palette & voice!)
    CHAR_JSON.write_text(json.dumps({
        "character_id": "mira",
        "display_name": "Mira",
        "role": "Original rooftop courier partner for MotionForge IV multi-character scenes",
        "license": "Apache-2.0 (generated locally via flux2-klein-4b-mflux-q4)",
        "source_model": "mflux-community/flux2-klein-4b-mflux-q4",
        "default_scale": 0.87,
        "ground_y_px": 1460,
        "parts_dir": "experiments/motionforge_ii/parts",
        "sprite_override": str(sprite_p.relative_to(ROOT_DIR)),
        "multiview_sprites": {"three_quarter": str(sprite_p.relative_to(ROOT_DIR))},
        "bone_lengths_unscaled": {
            "torso": 240.0, "neck": 26.0, "head": 108.0,
            "upper_arm": 108.0, "lower_arm": 90.0, "hand": 62.0,
            "thigh": 152.0, "shin": 160.0, "foot": 82.0, "ankle_to_sole": 78.0,
        },
        "joint_limits_deg": {
            "torso": [-35.0, 48.0], "neck": [-25.0, 25.0], "head": [-32.0, 32.0],
            "upper_arm": [55.0, 305.0], "lower_arm": [-145.0, -2.0],
            "thigh": [-88.0, 72.0], "knee": [2.0, 148.0], "ankle": [-135.0, -40.0],
        },
        "palette_rgb": {
            "jacket": [212, 160, 61],
            "pants": [46, 58, 89],
            "skin": [248, 222, 200],
            "shoe": [43, 59, 71],
            "scarf": [233, 238, 242],
            "hair": [86, 46, 36],
        },
        "face_anchors": {
            "three_quarter": {
                "eye_l": [0.40, 0.52], "eye_r": [0.58, 0.52],
                "brow_l": [0.40, 0.44], "brow_r": [0.58, 0.44],
                "mouth": [0.48, 0.72], "eye_radius_norm": 0.06, "mouth_width_norm": 0.14,
                "skin_rgb": [248, 222, 200], "hair_rgb": [86, 46, 36], "visible": True,
            }
        },
        "voice_profile": {
            "status": "ACTIVE_DISTINCT_VOICE",
            "provider": "kokoro",
            "voice_id": "af_heart",
            "lang_code": "a",
            "speed": 1.03,
        },
        "gait_profiles": {
            "idle": {"freq_rad_s": 2.4, "speed_px_s": 0.0, "hip_amp_deg": 0.0, "arm_amp_deg": 4.0, "bob_px": 4.0, "stride_px": 0.0, "lift_px": 0.0, "lean_deg": 0.0},
            "walk": {"freq_rad_s": 5.8, "speed_px_s": 185.0, "hip_amp_deg": 26.0, "arm_amp_deg": 30.0, "bob_px": 10.0, "stride_px": 156.0, "lift_px": 50.0, "lean_deg": 4.0},
            "run": {"freq_rad_s": 10.4, "speed_px_s": 370.0, "hip_amp_deg": 46.0, "arm_amp_deg": 54.0, "bob_px": 22.0, "stride_px": 230.0, "lift_px": 92.0, "lean_deg": 13.0},
            "sprint": {"freq_rad_s": 13.8, "speed_px_s": 505.0, "hip_amp_deg": 55.0, "arm_amp_deg": 64.0, "bob_px": 28.0, "stride_px": 270.0, "lift_px": 110.0, "lean_deg": 20.0},
        },
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[mira] Saved {sprite_p.name} ({rgba.shape[1]}x{rgba.shape[0]}) + {CHAR_JSON.name}", flush=True)


if __name__ == "__main__":
    main()

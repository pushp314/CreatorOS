"""Uniform Image-to-Video / Continuation Provider Adapters (`adapters.py`).

Uses manual imports for external quota-limited providers (Gemini/Flow/Kling) — NEVER
bypasses quotas or access restrictions!
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from creatoros.config import ROOT_DIR


@dataclass(frozen=True)
class AdapterCapability:
    adapter_id: str
    supports_i2v: bool
    runs_locally_m4_16gb: bool
    requires_download_gb: float
    license: str
    commercial_safe: bool
    status: str  # "READY" | "MANUAL_IMPORT" | "HOLD_AWAITING_APPROVAL" | "UNAVAILABLE"
    notes: str


class ManualImportAdapter:
    """Import externally rendered clips (e.g., Google Flow / Gemini Veo / Kling) cleanly."""

    capability = AdapterCapability(
        adapter_id="manual_import",
        supports_i2v=True,
        runs_locally_m4_16gb=True,
        requires_download_gb=0.0,
        license="PROVIDER_TERMS_USER_SUPPLIED",
        commercial_safe=False,
        status="MANUAL_IMPORT",
        notes="Drop authorized exported MP4s into inbox; zero API scraping or quota bypass.",
    )

    def import_clip(self, source_mp4: Path | str, dest_dir: Path | str, clip_id: str) -> Dict:
        src = Path(source_mp4)
        if not src.is_file():
            raise FileNotFoundError(f"Manual import clip not found: {src}")
        dst = Path(dest_dir) / f"{clip_id}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return {"adapter": self.capability.adapter_id, "clip_id": clip_id, "path": str(dst), "bytes": dst.stat().st_size}


class Flux2EditKeyframeAdapter:
    """Generate a frame-locked continuation keyframe locally via cached FLUX.2 Klein 4B (`Apache-2.0`)."""

    capability = AdapterCapability(
        adapter_id="flux2_klein_4b_edit",
        supports_i2v=False,  # keyframe continuation (I2I), paired w/ ProceduralParallaxAdapter for motion!
        runs_locally_m4_16gb=True,
        requires_download_gb=0.0,
        license="Apache-2.0",
        commercial_safe=True,
        status="READY",
        notes="Already cached (4.3 GB); txt2img ~3.18 GB MLX, edit ~4.05 GB MLX.",
    )

    def generate_continuation_frame(
        self,
        reference_png: Path | str,
        prompt: str,
        out_png: Path | str,
        *,
        width: int = 576,
        height: int = 1024,
        steps: int = 4,
        seed: int = 901,
    ) -> Dict:
        out_p = Path(out_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        bin_p = ROOT_DIR / ".venv-mflux" / "bin" / "mflux-generate-flux2-edit"
        cmd = [
            "/usr/sbin/taskpolicy", "-b", "/usr/bin/nice", "-n", "20", str(bin_p),
            "--model", "flux2-klein-4b", "--quantize", "4",
            "--low-ram", "--mlx-cache-limit-gb", "1", "--vae-tile-size", "256",
            "--image-paths", str(reference_png),
            "--width", str(width), "--height", str(height),
            "--steps", str(steps), "--seed", str(seed),
            "--prompt", prompt, "--output", str(out_p),
        ]
        env = dict(os.environ)
        env.update({"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not out_p.is_file():
            raise RuntimeError(f"FLUX.2 edit failed: {(proc.stderr or proc.stdout)[-400:]}")
        return {"adapter": self.capability.adapter_id, "output_png": str(out_p), "bytes": out_p.stat().st_size, "seed": seed}


class FastMetalQADAdapter:
    """Adapter contract for `FastVideo/FastMetal-1.3B-QAD` (Apache-2.0, T2V-ONLY!)."""

    capability = AdapterCapability(
        adapter_id="fastmetal_1_3b_qad",
        supports_i2v=False,  # VERIFIED: pipeline_tag=text-to-video, mlx_wan_prompt_to_video.py is T2V-only!
        runs_locally_m4_16gb=True,
        requires_download_gb=13.40,
        license="Apache-2.0",
        commercial_safe=True,
        status="HOLD_AWAITING_APPROVAL",
        notes=(
            "Exact HF repo size 13.40 GB (DiT 1.51 GB + fp16 UMT5 11.36 GB + VAE 0.51 GB). "
            "No native MLX I2V conditioning. Awaiting explicit founder approval before download."
        ),
    )

    def generate_clip(self, *args, **kwargs) -> Dict:
        raise RuntimeError(
            "FastMetal-1.3B-QAD (13.40 GB) is NOT downloaded yet — awaiting explicit founder approval. "
            "Note: MLX runtime is text-to-video only (no native start-frame I2V conditioning)."
        )


class ProceduralParallaxAdapter:
    """Local ₹0 motion continuation turning an ending frame or FLUX.2 keyframe into a crisp clip."""

    capability = AdapterCapability(
        adapter_id="procedural_parallax",
        supports_i2v=True,
        runs_locally_m4_16gb=True,
        requires_download_gb=0.0,
        license="CreatorOS-MIT",
        commercial_safe=True,
        status="READY",
        notes="Smooth camera push/pan + depth-split embers/rain + optional color match; zero morphing.",
    )

    def continue_from_frame(
        self,
        start_png: Path | str,
        out_mp4: Path | str,
        *,
        duration_s: float = 3.0,
        fps: int = 30,
        width: int = 1080,
        height: int = 1920,
        pan_px: float = 42.0,
        zoom_end: float = 1.08,
        add_rain: bool = False,
        seed: int = 303,
    ) -> Dict:
        import cv2
        import numpy as np
        from creatoros.config import resolve_ffmpeg

        bgr = cv2.imread(str(start_png))
        if bgr is None:
            raise FileNotFoundError(start_png)
        # Cover-resize cleanly into slightly oversized canvas for pan/zoom without borders!
        sc = max(width / float(bgr.shape[1]), height / float(bgr.shape[0])) * max(1.10, zoom_end + 0.04)
        big = cv2.resize(bgr, (int(round(bgr.shape[1] * sc)), int(round(bgr.shape[0] * sc))), interpolation=cv2.INTER_CUBIC)
        out_p = Path(out_mp4)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "h264_videotoolbox", "-b:v", "5500k", "-allow_sw", "0",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(out_p),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        n = int(round(duration_s * fps))
        rng = np.random.default_rng(seed)
        rx = rng.uniform(0, width, 260).astype(np.float32)
        ry = rng.uniform(0, height, 260).astype(np.float32)
        rz = rng.uniform(0.6, 1.35, 260).astype(np.float32)
        try:
            for i in range(n):
                u = i / float(max(1, n - 1))
                eu = u * u * (3.0 - 2.0 * u)
                z = 1.0 + (zoom_end - 1.0) * eu
                zw, zh = int(round(width / z)), int(round(height / z))
                cx = big.shape[1] // 2 + int(round((eu - 0.5) * pan_px))
                cy = big.shape[0] // 2 - int(round(eu * 18.0))
                x0 = max(0, min(big.shape[1] - zw, cx - zw // 2))
                y0 = max(0, min(big.shape[0] - zh, cy - zh // 2))
                fr = cv2.resize(big[y0 : y0 + zh, x0 : x0 + zw], (width, height), interpolation=cv2.INTER_LINEAR)
                if add_rain:
                    ov = fr.copy()
                    ry = (ry + 42.0 * rz) % height
                    rx = (rx - 7.0 * rz) % width
                    for k in range(rx.size):
                        cv2.line(ov, (int(rx[k]), int(ry[k])), (int(rx[k] - 8 * rz[k]), int(ry[k] + 32 * rz[k])), (220, 210, 195), 1 if rz[k] < 1.0 else 2, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.35, fr, 0.65, 0.0, fr)
                # Subtle drifting warm embers
                for k in range(18):
                    ex = int((k * 83 + i * 1.4) % width)
                    ey = int((k * 137 - i * 2.1) % height)
                    cv2.circle(fr, (ex, ey), 3, (110, 195, 255), -1, cv2.LINE_AA)
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            if proc.wait(timeout=120) != 0:
                raise RuntimeError(proc.stderr.read().decode("utf-8", "ignore")[-300:])
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        return {"adapter": self.capability.adapter_id, "output_mp4": str(out_p), "frames": n, "duration_s": duration_s}


def list_adapters() -> List[Dict]:
    return [
        ManualImportAdapter.capability.__dict__,
        Flux2EditKeyframeAdapter.capability.__dict__,
        FastMetalQADAdapter.capability.__dict__,
        ProceduralParallaxAdapter.capability.__dict__,
    ]

"""Phase 16 Microbenchmarks + Reference Visual Sheets (`mf5_benchmarks.py`).

Measures real Apple M4 CPU update times for:
- `1, 2, 4, 8` simultaneous character facial rigs (full controller + overlay + jaw warp!)
- Expression workloads (neutral, single, mixed, continuous transitions)
- Renders inspection sheets FIRST so we visually verify Kavi & Mira anchors before video runs:
  - `results/facial_rig_debug_MF5-A.jpg`
  - `results/expressions_15x3_MF5-B.jpg` (15 presets x low/med/high!)
  - `results/expressions_mira_MF5-B.jpg` (Mira check!)
  - `results/visemes_9_MF5-C.jpg` (all 9 visemes side by side!)
  - `results/benchmarks_core.json`
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.motionforge_ii.compositor import get_font
from experiments.motionforge_v.acting_engine import PerformanceTimeline
from experiments.motionforge_v.expressions import EXPRESSION_NAMES, ExpressionMixer, build_expression, compose_expressions
from experiments.motionforge_v.facial_rig import FacialController, FacialRigConfig, render_face_on_head
from experiments.motionforge_v.lip_sync import VISEMES_9, VISEME_OPENNESS, VISEME_WIDTH

MF5_DIR = Path(__file__).resolve().parent
RES_DIR = MF5_DIR / "results"


def _comp_on_bg(rgba: np.ndarray, size: int = 180, bg=(22, 34, 46)) -> np.ndarray:
    canvas = np.full((size, size, 3), bg, dtype=np.uint8)
    h, w = rgba.shape[:2]
    sc = min((size - 8) / w, (size - 8) / h)
    nw, nh = max(4, int(w * sc)), max(4, int(h * sc))
    spr = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_CUBIC)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    a = spr[:, :, 3:4].astype(np.float32) / 255.0
    roi = canvas[y0 : y0 + nh, x0 : x0 + nw].astype(np.float32)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = np.clip(spr[:, :, :3].astype(np.float32) * a + roi * (1.0 - a), 0, 255).astype(np.uint8)
    return canvas


def _load_rgba(p: Path) -> np.ndarray:
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert raw is not None, f"Missing image: {p}"
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    k_cfg = FacialRigConfig.load("kavi")
    m_cfg = FacialRigConfig.load("mira")
    k_head = _load_rgba(k_cfg.resolve_head_path())
    m_head = _load_rgba(m_cfg.resolve_head_path())

    # 1. Visual sheet: 15 expressions x 3 intensities (Kavi)
    cw, ch = 154, 178
    sheet = np.full((5 * ch + 60, 9 * cw + 20, 3), (16, 28, 37), dtype=np.uint8)
    pil = Image.fromarray(sheet)
    d = ImageDraw.Draw(pil)
    d.text((24, 14), "MF5-B · 15 EXPRESSION PRESETS x 3 INTENSITIES (0.30 / 0.65 / 1.00) — KAVI", font=get_font(22, True), fill=(71, 216, 220))
    sheet = np.array(pil, dtype=np.uint8, copy=True)
    for idx, ename in enumerate(EXPRESSION_NAMES):
        row = idx // 3
        blk = idx % 3
        for j, inten in enumerate((0.30, 0.65, 1.00)):
            fc = build_expression(ename, inten)
            ren = render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig")
            tile = _comp_on_bg(ren, size=144)
            x0 = 10 + (blk * 3 + j) * cw + 5
            y0 = 54 + row * ch + 26
            sheet[y0 : y0 + 144, x0 : x0 + 144] = tile
            p_t = Image.fromarray(sheet)
            ImageDraw.Draw(p_t).text((x0 + 4, y0 - 20), f"{ename[:7]} {inten:.2f}", font=get_font(13, True), fill=(255, 189, 89) if j == 1 else (160, 186, 198))
            sheet = np.array(p_t, dtype=np.uint8, copy=True)
    Image.fromarray(sheet).save(RES_DIR / "expressions_15x3_MF5-B.jpg", quality=92)

    # 2. Mira visual check (6 key moods + neutral + halo check!)
    m_moods = ["neutral", "happy", "curious", "confused", "surprised", "worried", "amused", "embarrassed"]
    ms = np.full((240, len(m_moods) * 180, 3), (16, 28, 37), dtype=np.uint8)
    pm = Image.fromarray(ms)
    ImageDraw.Draw(pm).text((18, 12), "MIRA CLEANED HEAD + EXACT ANCHOR CHECK (ZERO WHITE HALO)", font=get_font(20, True), fill=(71, 216, 220))
    ms = np.array(pm, dtype=np.uint8, copy=True)
    for k, mn in enumerate(m_moods):
        ren = render_face_on_head(m_head, m_cfg, build_expression(mn, 0.72), mode="hybrid_rig")
        ms[52 : 52 + 168, k * 180 + 6 : k * 180 + 174] = _comp_on_bg(ren, 168)
        pt = Image.fromarray(ms)
        ImageDraw.Draw(pt).text((k * 180 + 16, 220), mn.upper(), font=get_font(14, True), fill=(255, 189, 89))
        ms = np.array(pt, dtype=np.uint8, copy=True)
    Image.fromarray(ms).save(RES_DIR / "expressions_mira_MF5-B.jpg", quality=92)

    # 3. Visemes 9-panel sheet!
    vs = np.full((240, 9 * 164, 3), (16, 28, 37), dtype=np.uint8)
    pv = Image.fromarray(vs)
    ImageDraw.Draw(pv).text((18, 12), "MF5-C · 9 REUSABLE PHONETIC VISEMES (espeak-ng IPA -> MOUTH + JAW WARP)", font=get_font(20, True), fill=(71, 216, 220))
    vs = np.array(pv, dtype=np.uint8, copy=True)
    for k, v in enumerate(VISEMES_9):
        op = VISEME_OPENNESS[v]
        fc = FacialController(viseme=v, mouth_open=(0.08 if v == "MBP" else op), mouth_width=VISEME_WIDTH[v], jaw_drop=op * 0.65, expression_label="neutral")
        ren = render_face_on_head(k_head, k_cfg, fc, mode="hybrid_rig")
        vs[50 : 50 + 156, k * 164 + 4 : k * 164 + 160] = _comp_on_bg(ren, 156)
        pt = Image.fromarray(vs)
        ImageDraw.Draw(pt).text((k * 164 + 48, 212), v, font=get_font(18, True), fill=(112, 238, 156) if v in ("MBP", "OO", "AA") else (235, 244, 247))
        vs = np.array(pt, dtype=np.uint8, copy=True)
    Image.fromarray(vs).save(RES_DIR / "visemes_9_MF5-C.jpg", quality=92)

    # 4. Real M4 Performance Benchmarks (1 / 2 / 4 / 8 characters + workloads!)
    char_bench = {}
    for n_chars in (1, 2, 4, 8):
        tls = [PerformanceTimeline(k_cfg if i % 2 == 0 else m_cfg, seed=100 + i) for i in range(n_chars)]
        t0 = time.perf_counter()
        n_f = 60
        for f in range(n_f):
            for i, tl in enumerate(tls):
                fc, _ = tl.evaluate_frame(1.0 / 30.0, f / 30.0, viseme="AA", mouth_open=0.6, is_speaking=(i == 0))
                render_face_on_head(k_head if i % 2 == 0 else m_head, tl.rig_cfg, fc, mode="hybrid_rig")
        el = (time.perf_counter() - t0) * 1000.0 / n_f
        char_bench[str(n_chars)] = {"ms_per_frame": round(el, 3), "effective_fps_cpu_only": round(1000.0 / max(0.01, el), 1)}

    # Expression mixer workloads
    expr_bench = {}
    for label, fn in [
        ("neutral", lambda: build_expression("neutral", 0.5)),
        ("single_happy", lambda: build_expression("happy", 0.75)),
        ("mixed_2", lambda: compose_expressions({"happy": 0.65, "embarrassed": 0.35})),
    ]:
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        expr_bench[label] = {"us_per_update": round((time.perf_counter() - t0) * 1e6 / 200.0, 2)}

    # Continuous transition test
    mx = ExpressionMixer("neutral")
    mx.transition_to("surprised", intensity=0.95, duration_s=0.35)
    t0 = time.perf_counter()
    for _ in range(200):
        mx.step(1.0 / 30.0)
    expr_bench["continuous_transition"] = {"us_per_update": round((time.perf_counter() - t0) * 1e6 / 200.0, 2), "max_frame_jump": round(mx.max_frame_jump, 4)}

    out = {"characters": char_bench, "expressions": expr_bench}
    (RES_DIR / "benchmarks_core.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[bench]", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

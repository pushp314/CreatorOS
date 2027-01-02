"""SceneForge Controlled Benchmarks (`sf_benchmarks.py`).

Measures on Apple M4 CPU (`eco_4gb`):
  1. Cold vs SHA-256 cached background render time across all 3 environments
  2. Cache reuse speedup ratio
  3. 7-preset lighting sweep latency
  4. Weather particle step + render throughput (`clear`, `dust`, `rain`, `storm`)
  5. Continuity validator latency + intentional fault injection (`ground_drift`, `light_flip`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from creatoros.sceneforge import (
    LIGHTING_PRESETS,
    SceneForgeEngine,
    SceneWeather,
    get_scene_spec,
    list_scene_ids,
    validate_scene_continuity,
    validate_shot_sequence_continuity,
)

SF_DIR = Path(__file__).resolve().parent
RES_DIR = SF_DIR / "results"


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    eng = SceneForgeEngine()
    envs: dict = {}

    for sid in list_scene_ids():
        sc = get_scene_spec(sid)
        # Cold render (empty cache for this scene/lighting)
        t0 = time.perf_counter()
        frame, rig, _ = eng.render_background(sc, lighting_id=sc.default_lighting, cam_x=120.0, t_s=0.0)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        # Warm cached renders (10 frames)
        t1 = time.perf_counter()
        for f in range(10):
            eng.render_background(sc, lighting_id=sc.default_lighting, cam_x=120.0 + f * 12.0, t_s=f / 30.0)
        warm_ms = ((time.perf_counter() - t1) * 1000.0) / 10.0
        envs[sid] = {
            "cold_ms": round(cold_ms, 2),
            "warm_ms": round(warm_ms, 2),
            "warm_fps_cpu": round(1000.0 / max(warm_ms, 0.01), 1),
            "speedup_x": round(cold_ms / max(warm_ms, 0.01), 2),
            "default_lighting": sc.default_lighting,
            "prop_count": len(sc.props),
            "content_hash": sc.content_hash(sc.default_lighting),
        }

    # Weather throughput (10 frames each)
    weather_b: dict = {}
    sc_r = get_scene_spec("city_alley_rain")
    base_fr, rig_r, _ = eng.render_background(sc_r, lighting_id="night", cam_x=0.0, t_s=0.0)
    for wid in ("clear", "dust", "rain", "storm"):
        w_sys = SceneWeather(wid, seed=2027)
        t0 = time.perf_counter()
        for f in range(10):
            fr = base_fr.copy()
            w_sys.step(1.0 / 30.0, f / 30.0)
            w_sys.render(fr, f / 30.0, rim_rgb=rig_r.rim_rgb)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 10.0
        weather_b[wid] = {"particles": w_sys.preset.particle_count, "step_plus_render_ms": round(avg_ms, 2)}

    # Continuity validator check
    tc0 = time.perf_counter()
    ok_issues = validate_scene_continuity(get_scene_spec("rooftop_sunset"), lighting_id="golden_hour", characters=[("kavi", 350.0, 1460.0), ("mira", 720.0, 1460.0)])
    bad_issues = validate_scene_continuity(get_scene_spec("rooftop_sunset"), lighting_id="golden_hour", characters=[("kavi", 350.0, 1410.0)])
    flips = validate_shot_sequence_continuity([{"scene_id": "rooftop_sunset", "lighting": "golden_hour"}, {"scene_id": "rooftop_sunset", "lighting": "dawn"}])
    cont_ms = round((time.perf_counter() - tc0) * 1000.0, 3)

    report = {
        "cache_hits": eng.cache_hits,
        "cache_misses": eng.cache_misses,
        "environments": envs,
        "lighting_presets_count": len(LIGHTING_PRESETS),
        "weather": weather_b,
        "continuity": {
            "latency_ms": cont_ms,
            "clean_errors": sum(1 for i in ok_issues if i.severity == "error"),
            "drift_caught": any(i.code == "ground_drift" for i in bad_issues),
            "light_flip_caught": any(i.code == "light_flip" for i in flips),
        },
    }
    out_p = RES_DIR / "sf_benchmarks.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[sf-bench] DONE -> {out_p}")
    for k, v in envs.items():
        print(f"  env {k:18}: cold={v['cold_ms']:.1f}ms warm={v['warm_ms']:.1f}ms ({v['warm_fps_cpu']:.1f} FPS) speedup={v['speedup_x']:.2f}x")
    for k, v in weather_b.items():
        print(f"  wx  {k:10}: {v['particles']:3d} pts  {v['step_plus_render_ms']:.2f} ms/f")
    print(f"  continuity: {cont_ms:.3f}ms drift_caught={report['continuity']['drift_caught']} flip_caught={report['continuity']['light_flip_caught']}")


if __name__ == "__main__":
    main()

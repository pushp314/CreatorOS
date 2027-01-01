"""Phase 15 Controlled Scalability Benchmarks (`scalability_bench.py`).

Measures real CPU execution time & speedup (zero fabricated targets!):
  1. Collision Detection: Naive pairwise vs Spatial Hash Grid across `10, 50, 100, 250` bodies
  2. Multi-Character Simulation: `1, 2, 4, 8` coordinated actors
  3. Weather Particles: `100, 500, 1000` active particles
  4. Environmental Constraints: `XPBD` vs `Damped Spring` max stretch %
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from experiments.motionforge_iii.character_pack import load_character_pack
from experiments.motionforge_iv.collision import (
    ColliderBody,
    ColliderShape,
    SpatialHashGrid,
    detect_collisions_naive,
    detect_collisions_spatial,
)
from experiments.motionforge_iv.env_physics import DampedSpringChain, SharedEnvironmentField, XPBDChain
from experiments.motionforge_iv.multi_char import ActorInstance, MultiCharacterCoordinator
from experiments.motionforge_iv.weather import WeatherSystem

OUT = Path(__file__).resolve().parent / "results" / "scalability.json"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    res: dict = {"seed": 2027, "collision": {}, "characters": {}, "particles": {}, "constraints": {}}

    # 1. Collision scalability: Naive vs Spatial Hash
    for n in (10, 50, 100, 250):
        bodies = [
            ColliderBody(f"b{i}", ColliderShape("circle", radius=16.0), float(rng.uniform(0, 1600)), float(rng.uniform(0, 1600)))
            for i in range(n)
        ]
        grid = SpatialHashGrid(cell_size=64.0)
        iters = 30
        t0 = time.perf_counter()
        cn_cnt = chk_n = 0
        for _ in range(iters):
            cn, chk_n = detect_collisions_naive(bodies)
            cn_cnt = len(cn)
        naive_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t1 = time.perf_counter()
        cs_cnt = chk_s = 0
        for _ in range(iters):
            cs, chk_s = detect_collisions_spatial(bodies, grid)
            cs_cnt = len(cs)
        spat_ms = (time.perf_counter() - t1) * 1000.0 / iters
        res["collision"][str(n)] = {
            "contacts_match": cn_cnt == cs_cnt,
            "contacts": cn_cnt,
            "naive_checks": chk_n,
            "spatial_checks": chk_s,
            "naive_ms": round(naive_ms, 3),
            "spatial_ms": round(spat_ms, 3),
            "speedup_x": round(naive_ms / max(1e-4, spat_ms), 2),
        }

    # 2. Multi-character scalability (1, 2, 4, 8 actors, 30 frames)
    pack = load_character_pack("kavi")
    for k in (1, 2, 4, 8):
        mc = MultiCharacterCoordinator()
        for i in range(k):
            mc.add_actor(ActorInstance(f"c{i}", pack, 200.0 + i * 160.0, 1460.0, facing=1))
        t0 = time.perf_counter()
        for _ in range(30):
            mc.step_all(1.0 / 30.0, target_vxs={f"c{i}": 190.0 for i in range(k)}, states={f"c{i}": "walk" for i in range(k)})
        ms_f = (time.perf_counter() - t0) * 1000.0 / 30.0
        res["characters"][str(k)] = {"sim_ms_per_frame": round(ms_f, 3), "min_sep_px": mc.summary()["min_separation_px"]}

    # 3. Weather particles scalability (100, 500, 1000)
    env = SharedEnvironmentField()
    for p_cnt in (100, 500, 1000):
        ws = WeatherSystem(max_particles=p_cnt, kind="rain", env=env)
        t0 = time.perf_counter()
        for f in range(120):
            ws.step(1.0 / 30.0, f / 30.0, intensity=1.0)
        ms_f = (time.perf_counter() - t0) * 1000.0 / 120.0
        res["particles"][str(p_cnt)] = {"sim_ms_per_frame": round(ms_f, 4)}

    # 4. XPBD vs Damped Spring stretch stability (150 frames under gusts)
    xpbd = XPBDChain(300.0, 200.0, n_nodes=10, seg_len=24.0, compliance=0.0001, solver_iters=10)
    spr = DampedSpringChain(300.0, 200.0, n_nodes=10, seg_len=24.0, k=160.0, c=7.0)
    for f in range(150):
        wx, wy = env.wind_at(f / 30.0)
        xpbd.step(1.0 / 30.0, wind_x=wx * 1.4, wind_y=wy, phase_t=f / 30.0, substeps=4)
        spr.step(1.0 / 30.0, wind_x=wx * 1.4)
    res["constraints"] = {
        "xpbd_max_stretch_pct": round(xpbd.max_stretch_pct, 3),
        "spring_max_stretch_pct": round(spr.max_stretch_pct, 3),
    }

    OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

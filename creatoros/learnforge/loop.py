"""Controlled Bounded Learning Loop (`loop.py`, Phase AF-03).

Workflow:
    GENERATE -> EVALUATE -> IDENTIFY DEFECT -> CORRECT -> REGENERATE -> COMPARE -> VALIDATE -> PRESERVE

Strictly bounded by `max_iters`, `plateau_patience`, `time_budget_s`, and `rss_budget_mb`.
NEVER promotes a candidate solely because it is newer.
"""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from creatoros.animeforge.critic import evaluate_walk_sequence, suggest_corrections
from creatoros.animeforge.schema import WalkSkillParams
from creatoros.animeforge.walk_engine import RigSpec, simulate_walk_sequence
from creatoros.learnforge.store import LearnForgeStore


@dataclass(frozen=True)
class LoopBudget:
    max_iters: int = 10
    plateau_patience: int = 2
    min_delta: float = 0.40
    time_budget_s: float = 180.0
    rss_budget_mb: float = 2048.0


@dataclass(frozen=True)
class WalkIterationSpec:
    exp_id: str
    iteration: int
    mechanism: str  # "baseline" | "param_opt" | "code_fix" | "ablation_negative"
    hypothesis: str
    correction_applied: str
    updates: Dict[str, Any]
    lessons: str


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)


def run_bounded_walk_loop(
    spec: RigSpec,
    baseline_params: WalkSkillParams,
    plan: List[WalkIterationSpec],
    store: LearnForgeStore,
    *,
    git_commit: str,
    budget: LoopBudget = LoopBudget(),
    preview_fn: Optional[Callable[[WalkIterationSpec, List[dict], Dict[str, Any]], Optional[str]]] = None,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Execute bounded single-factor walking iterations with strict regression rejection."""
    t_start = time.perf_counter()
    leg_len = float(spec.bone_lengths_unscaled["thigh"] + spec.bone_lengths_unscaled["shin"]) * spec.default_scale
    ankle_sole = float(spec.bone_lengths_unscaled["ankle_to_sole"]) * spec.default_scale

    history: List[Dict[str, Any]] = []
    best_params = baseline_params
    best_score = -1.0
    best_exp_id = ""
    baseline_score = 0.0
    baseline_metrics: Dict[str, Any] = {}
    stagnant = 0
    stop_reason = "completed_plan"

    for step in plan[: budget.max_iters + 1]:
        elapsed = time.perf_counter() - t_start
        rss = _rss_mb()
        if elapsed > budget.time_budget_s:
            stop_reason = f"time_budget_exceeded ({elapsed:.1f}s)"
            break
        if rss > budget.rss_budget_mb:
            stop_reason = f"rss_budget_exceeded ({rss:.1f} MB)"
            break

        # Build candidate parameters from current BEST (never stack onto a rejected candidate!)
        cand_params = baseline_params if step.iteration == 0 else best_params.with_updates(**step.updates)
        t0 = time.perf_counter()
        snaps = simulate_walk_sequence(spec, cand_params, fps=30, duration_s=4.5, speed_px_s=155.0, include_idle_until_s=0.35, include_stop_at_s=3.3)
        eval_res = evaluate_walk_sequence(snaps, ground_y=1460.0, leg_len_px=leg_len, ankle_sole_px=ankle_sole)
        preview_path = preview_fn(step, snaps, eval_res) if preview_fn is not None else None
        dur_s = round(time.perf_counter() - t0, 4)

        score = float(eval_res["auto_score"])
        m = eval_res["metrics"]
        invariants_ok = (m["max_bone_len_err_px"] <= 0.05) and (m["max_ground_penetration_px"] <= 1.0)

        if step.iteration == 0:
            baseline_score = score
            baseline_metrics = m
            best_score = score
            best_params = cand_params
            best_exp_id = step.exp_id
            status = "BASELINE"
            parent_id = None
            comp = {"delta_vs_baseline": 0.0, "delta_vs_best": 0.0}
        else:
            delta_best = round(score - best_score, 2)
            delta_base = round(score - baseline_score, 2)
            parent_id = best_exp_id
            comp = {
                "delta_vs_baseline": delta_base,
                "delta_vs_best": delta_best,
                "slide_delta_px_f": round(m["world_stance_slide_mean_px_f"] - baseline_metrics["world_stance_slide_mean_px_f"], 3),
                "invariants_ok": invariants_ok,
            }
            # STRICT PROMOTION GATE: never promote solely because newer!
            if score > best_score and (invariants_ok or score - best_score >= 5.0 and m["max_bone_len_err_px"] <= 0.05):
                # Allow mid-curriculum fixes before all invariants pass, while final transfer enforces all gates
                best_score = score
                best_params = cand_params
                best_exp_id = step.exp_id
                status = "RETAINED"
                stagnant = 0 if delta_best >= budget.min_delta else stagnant + 1
            else:
                status = "REJECTED"
                stagnant += 1

        next_hints = suggest_corrections(eval_res["defects"], cand_params)
        rec = {
            "exp_id": step.exp_id,
            "parent_id": parent_id,
            "skill": "walking",
            "iteration": step.iteration,
            "mechanism": step.mechanism,
            "hypothesis": step.hypothesis,
            "params": cand_params.to_dict(),
            "input_assets": {"rig_id": spec.rig_id, "scale": spec.default_scale, "fps": 30, "duration_s": 4.5, "speed_px_s": 155.0},
            "git_commit": git_commit,
            "engine_version": "animeforge_walk_v1",
            "seed": seed,
            "output_video": preview_path,
            "metrics": {**eval_res["component_scores"], **m, "next_hints": next_hints},
            "defects": eval_res["defects"],
            "auto_score": score,
            "human_score": None,
            "correction_applied": step.correction_applied,
            "comparison": comp,
            "render_duration_s": dur_s,
            "peak_rss_mb": _rss_mb(),
            "lessons": step.lessons,
            "reusable_skill_ref": None,
            "status": status,
        }
        store.record_experiment(rec)
        history.append(rec)

        if step.iteration >= 1 and stagnant >= budget.plateau_patience:
            stop_reason = f"plateau_reached (patience={budget.plateau_patience}, min_delta={budget.min_delta})"
            break

    return {
        "skill": "walking",
        "baseline_exp_id": history[0]["exp_id"],
        "baseline_score": baseline_score,
        "best_exp_id": best_exp_id,
        "best_score": best_score,
        "best_params": best_params.to_dict(),
        "total_iterations_run": len(history) - 1,
        "stop_reason": stop_reason,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "history": history,
    }

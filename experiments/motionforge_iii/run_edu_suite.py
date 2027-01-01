"""Orchestrate All 8 Educational Research Videos (`MF3-A_edu`..`MF3-H_edu`).

For each experiment:
  1. `.venv-core`: synthesize Kavi narration FIRST (`Kokoro am_puck` Apache-2.0 by default, or
     selected winner from `voice_benchmark.json`), align words via `faster-whisper tiny.en`,
     build `.srt` + `.ass` + `-14.5 LUFS` / `<= -1.2 dBTP` mastered audio.
  2. `.venv-mflux`: render `1080x1920` `30 FPS` `h264_videotoolbox` educational video combining
     actual raw benchmark playback, live metric bars, Kavi lip-synced talking presenter,
     mobile subtitles, and complete Phase 10.3 sidecar package!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from creatoros.config import ROOT_DIR, VoiceProfile
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_iii.edu_scripts import build_edu_specs

MF3_DIR = Path(__file__).resolve().parent
RES_DIR = MF3_DIR / "results"
EDU_DIR = MF3_DIR / "edu"
OUT_DIR = MF3_DIR / "videos"
CORE_PY = str(ROOT_DIR / ".venv-core" / "bin" / "python")
MFLUX_PY = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prep_worker(exp_id: str) -> None:
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.edu_composer import prepare_narration_assets

    benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8")).get("experiments", {})
    spec = next(s for s in build_edu_specs(benches) if s["exp_id"] == exp_id)
    pack = load_character_pack("kavi")
    # Default to verified fastest & lowest-WER local voice (Kokoro am_puck, Apache-2.0)
    vp = VoiceProfile("kavi_edu", "kokoro", "am_puck", speed=1.02, lang_code="a")
    ed = EDU_DIR / exp_id
    prepare_narration_assets(
        edu_id=f"{exp_id}_edu",
        script_segments=spec["segments"],
        out_dir=ed,
        voice_profile=vp,
        pronunciation_map=pack.voice_profile.get("pronunciation_map"),
        device="mps",
    )
    print(f"[edu-prep] DONE {exp_id}", flush=True)


def _render_worker(exp_id: str) -> None:
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.edu_composer import render_educational_video

    benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8")).get("experiments", {})
    spec = next(s for s in build_edu_specs(benches) if s["exp_id"] == exp_id)
    pack = load_character_pack("kavi")
    raw_mp4 = OUT_DIR / f"{exp_id}.mp4"
    out_mp4 = OUT_DIR / f"{exp_id}_edu.mp4"
    sheet_p = RES_DIR / f"sheet_{exp_id}_edu.jpg"
    res = render_educational_video(
        edu_id=f"{exp_id}_edu",
        title=spec["title"],
        raw_mp4=raw_mp4,
        edu_dir=EDU_DIR / exp_id,
        pack=pack,
        metric_bars=spec["metric_bars"],
        question_answers=spec["qa_notes"],
        out_mp4=out_mp4,
        sheet_path=sheet_p,
        eco_id="eco_4gb",
    )
    res["sha256"] = _sha256(out_mp4)
    res["file_size_bytes"] = out_mp4.stat().st_size
    res["tag2"] = spec["tag2"]
    res["title"] = spec["title"]
    write_json(RES_DIR / f"edu_{exp_id}.json", res)
    print(f"[edu-render] DONE {exp_id}_edu: dur={res['duration_s']}s qa={res['qa']['passed']} lufs={res['qa'].get('integrated_lufs')} tp={res['qa'].get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep", default="")
    p.add_argument("--render", default="")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()
    if args.prep:
        _prep_worker(args.prep)
        return
    if args.render:
        _render_worker(args.render)
        return

    ids = args.only or ["MF3-A", "MF3-B", "MF3-C", "MF3-D", "MF3-E", "MF3-F", "MF3-G", "MF3-H"]
    eco = load_active_eco_profile("eco_4gb")
    out_json = RES_DIR / "edu_benchmarks.json"
    all_edu = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {"suite": "MotionForge III Educational", "experiments": {}}

    for eid in ids:
        plan_p = EDU_DIR / eid / "narration_plan.json"
        if plan_p.is_file():
            print(f"[edu] Reusing prepared narration & SRT for {eid}...", flush=True)
            p_stats = {"elapsed_s": 0.0}
        else:
            print(f"[edu] Preparing narration & SRT for {eid}...", flush=True)
            p_stats = run_timed_subprocess([CORE_PY, "-m", "experiments.motionforge_iii.run_edu_suite", "--prep", eid], env=build_eco_env(eco), cwd=ROOT_DIR, timeout=300.0)
            if p_stats["returncode"] != 0:
                raise RuntimeError(f"edu prep failed for {eid}: {p_stats['stderr'][-800:]}")
        print(f"[edu] Rendering {eid}_edu under eco_4gb...", flush=True)
        r_cmd = wrap_command([MFLUX_PY, "-m", "experiments.motionforge_iii.run_edu_suite", "--render", eid], eco)
        r_stats = run_timed_subprocess(r_cmd, env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if r_stats["returncode"] != 0:
            raise RuntimeError(f"edu render failed for {eid}: {r_stats['stderr'][-800:]}")
        rec = json.loads((RES_DIR / f"edu_{eid}.json").read_text(encoding="utf-8"))
        rec.update({
            "prep_time_s": p_stats["elapsed_s"],
            "render_total_time_s": r_stats["elapsed_s"],
            "peak_rss_gb": r_stats["peak_rss_gb"],
            "swap_delta_mb": r_stats["swap_delta_mb"],
            "thermal_after": r_stats["thermal_after"],
            "mem_pressure_after": r_stats["mem_pressure_after"],
        })
        all_edu["experiments"][eid] = rec
        write_json(out_json, all_edu)
        print(f"[edu] RECORDED {eid}_edu: dur={rec['duration_s']}s total={rec['render_total_time_s']}s rss={rec['peak_rss_gb']}GB", flush=True)


if __name__ == "__main__":
    main()

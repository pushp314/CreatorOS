"""MotionForge IV Educational Twin Suite Runner (`MF4-A_edu` .. `MF4-I_edu`).

Phase 13 upgrade:
- Uses `edu_composer_v4.prepare_edu_v4_narration()` (`.venv-core`) for **script-forced
  clean subtitle display alignment** (fixing MF3 Whisper tiny.en typos!).
- Reuses `experiments.motionforge_iii.edu_composer.render_educational_video()` (`.venv-mflux`)
  with live raw benchmark viewport, metric bars, lip-synced Kavi presenter, and `-14.5 LUFS`
  mastering.
- Writes full sidecars under `experiments/motionforge_iv/edu/MF4-X/`:
  `script.txt`, `storyboard.json`, `explanation.md`, `subtitles.srt`, `subtitles.ass`,
  `alignment.json`, `audio_config.json`, `licenses.json`, `narration_plan.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from creatoros.config import ROOT_DIR, VoiceProfile
from creatoros.resource_guard import build_eco_env, load_active_eco_profile, wrap_command
from experiments.motionforge.metrics import run_timed_subprocess, write_json
from experiments.motionforge_iv.mf4_edu_scripts import build_mf4_edu_specs

MF4_DIR = Path(__file__).resolve().parent
EDU_DIR = MF4_DIR / "edu"
OUT_DIR = MF4_DIR / "videos"
RES_DIR = MF4_DIR / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _narrate_worker(exp_id: str) -> None:
    from experiments.motionforge_iv.edu_composer_v4 import prepare_edu_v4_narration

    scal = json.loads((RES_DIR / "scalability.json").read_text(encoding="utf-8"))
    raw_benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    spec = next(s for s in build_mf4_edu_specs(scal, raw_benches) if s["exp_id"] == exp_id)
    out_d = EDU_DIR / exp_id
    out_d.mkdir(parents=True, exist_ok=True)
    voice = VoiceProfile(name="kavi_edu_v4", provider="kokoro", voice_id="am_puck", lang_code="a", speed=1.02)
    plan = prepare_edu_v4_narration(edu_id=f"{exp_id}_edu", script_segments=spec["segments"], out_dir=out_d, voice_profile=voice)

    # Full educational sidecars!
    (out_d / "storyboard.json").write_text(json.dumps({
        "edu_id": f"{exp_id}_edu",
        "title": spec["title"],
        "tag2": spec["tag2"],
        "duration_s": plan["total_duration_s"],
        "segments": plan["segments"],
        "metric_bars": [{"label": lbl, "value": val, "unit": unit, "color_rgb": list(col)} for lbl, val, unit, col in spec["metric_bars"]],
    }, indent=2) + "\n", encoding="utf-8")
    expl = [f"# {exp_id} — {spec['title']}", "", "## 7-Question Research Breakdown", ""]
    for q, a in spec["qa_notes"].items():
        expl.append(f"- **{q}:** {a}")
    expl.extend(["", "## Subtitle Pipeline", "Script-forced word display alignment mapped onto `faster-whisper tiny.en` segment speech spans (zero ASR typo propagation into burned captions)."])
    (out_d / "explanation.md").write_text("\n".join(expl) + "\n", encoding="utf-8")
    (out_d / "licenses.json").write_text(json.dumps({
        "edu_id": f"{exp_id}_edu",
        "status": "COMMERCIAL_SAFE",
        "components": {
            "kavi_artwork": "mflux-community/flux2-klein-4b-mflux-q4 (Apache-2.0)",
            "mira_artwork": "mflux-community/flux2-klein-4b-mflux-q4 (Apache-2.0, used in MF4-D & MF4-I)",
            "narration_voice": "Kokoro-82M am_puck (Apache-2.0)",
            "dialogue_voice_mira": "Kokoro-82M af_heart (Apache-2.0, used in MF4-I)",
            "alignment": "faster-whisper tiny.en (MIT, timing span only — clean script displayed)",
            "font": "DM Sans (SIL OFL 1.1)",
            "physics_code_and_audio": "Original CreatorOS Python/NumPy/OpenCV synthesis (MIT/CC0)",
        },
        "attribution": "Generated locally with CreatorOS (github.com/pushp314/creatoros) on Apple M4.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[edu-v4-narr] DONE {exp_id}: dur={plan['total_duration_s']}s words={len(plan['words'])}", flush=True)


def _render_worker(exp_id: str) -> None:
    from experiments.motionforge_iii.character_pack import load_character_pack
    from experiments.motionforge_iii.edu_composer import render_educational_video

    scal = json.loads((RES_DIR / "scalability.json").read_text(encoding="utf-8"))
    raw_benches = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))["experiments"]
    spec = next(s for s in build_mf4_edu_specs(scal, raw_benches) if s["exp_id"] == exp_id)
    pack = load_character_pack("kavi")
    out_d = EDU_DIR / exp_id
    raw_mp4 = OUT_DIR / f"{exp_id}.mp4"
    out_mp4 = OUT_DIR / f"{exp_id}_edu.mp4"
    sheet_p = RES_DIR / f"sheet_{exp_id}_edu.jpg"
    res = render_educational_video(
        edu_id=f"{exp_id}_edu",
        title=spec["title"],
        raw_mp4=raw_mp4,
        edu_dir=out_d,
        pack=pack,
        metric_bars=spec["metric_bars"],
        question_answers=spec["qa_notes"],
        out_mp4=out_mp4,
        sheet_path=sheet_p,
        eco_id="eco_4gb",
    )
    res["sha256"] = _sha256(out_mp4)
    res["file_size_bytes"] = out_mp4.stat().st_size
    write_json(RES_DIR / f"edu_{exp_id}.json", res)
    print(f"[edu-v4-ren] DONE {exp_id}: dur={res['duration_s']}s qa={res['qa']['passed']} lufs={res['qa'].get('integrated_lufs')} tp={res['qa'].get('true_peak_dbfs')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--narrate", default="")
    p.add_argument("--render", default="")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()
    if args.narrate:
        _narrate_worker(args.narrate)
        return
    if args.render:
        _render_worker(args.render)
        return

    ids = args.only or [f"MF4-{c}" for c in "ABCDEFGHI"]
    eco = load_active_eco_profile("eco_4gb")
    py_core = str(ROOT_DIR / ".venv-core" / "bin" / "python")
    py_mflux = str(ROOT_DIR / ".venv-mflux" / "bin" / "python")
    eb_p = RES_DIR / "edu_benchmarks.json"
    all_e = json.loads(eb_p.read_text(encoding="utf-8")) if eb_p.is_file() else {"suite": "MotionForge IV Edu", "experiments": {}}

    for eid in ids:
        print(f"[mf4-edu] Step 1/2 narrating {eid} (.venv-core, script-forced subtitles)...", flush=True)
        sn = run_timed_subprocess(wrap_command([py_core, "-m", "experiments.motionforge_iv.run_mf4_edu", "--narrate", eid], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=420.0)
        if sn["returncode"] != 0:
            raise RuntimeError(f"Narrate failed for {eid}: {sn['stderr'][-800:]}")
        print(f"[mf4-edu] Step 2/2 rendering {eid}_edu (.venv-mflux, VideoToolbox)...", flush=True)
        sr = run_timed_subprocess(wrap_command([py_mflux, "-m", "experiments.motionforge_iv.run_mf4_edu", "--render", eid], eco), env=build_eco_env(eco), cwd=ROOT_DIR, timeout=600.0)
        if sr["returncode"] != 0:
            raise RuntimeError(f"Render failed for {eid}: {sr['stderr'][-800:]}")
        rec = json.loads((RES_DIR / f"edu_{eid}.json").read_text(encoding="utf-8"))
        rec.update({
            "narrate_time_s": sn["elapsed_s"],
            "render_total_time_s": sr["elapsed_s"],
            "peak_rss_gb": max(sn["peak_rss_gb"] or 0.0, sr["peak_rss_gb"] or 0.0),
            "swap_delta_mb": max(sn["swap_delta_mb"] or 0.0, sr["swap_delta_mb"] or 0.0),
            "thermal_after": sr["thermal_after"],
        })
        all_e["experiments"][eid] = rec
        write_json(eb_p, all_e)
        print(f"[mf4-edu] RECORDED {eid}_edu: narr={sn['elapsed_s']}s ren={sr['elapsed_s']}s rss={rec['peak_rss_gb']}GB qa={rec['qa']['passed']}", flush=True)


if __name__ == "__main__":
    main()

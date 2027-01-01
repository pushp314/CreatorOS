# MotionForge VI Readiness Assessment (`docs/MOTIONFORGE_VI_HANDOFF.md`)

**Prepared from:** MotionForge V (`exp/motionforge-v`, Apple M4 16 GB, `eco_4gb`, ₹0 budget)

## What Is Now Production-Ready in `exp/motionforge-*`
- **Locomotion & Physics (MF2–MF4):** 14-part LBS mesh, `0.295 px/f` world-lock IK, `0.0%` PBD scarf stretch, `22.0×` spatial-hash collision, 240 Hz rigid bodies, A\* pathfinding, XPBD env cloth (`1.16%` vs `486.1%`), 1,000-particle shared-wind weather, event-driven stereo audio, `InteractiveScene` JSON.
- **Emotional Performance (MF5):** Character-agnostic 14-channel hybrid facial rig (`0.965 ms/f` CPU-only, 8 heads @ `136.9 FPS`), 15 presets × continuous intensity, `espeak-ng` IPA 9-viseme coarticulated lip sync (`0.0%` silence flap, `100%` `MBP` closure), 6D emotion controller, eye saccades/head-lead/blinks/microexpressions, 10 delayed listening states with strict mouth lock, priority-resolved `PerformanceTimeline`, zero-halo Mira head & body cutouts.

## Next Recommended Scope (MotionForge VI / SceneForge)
1. **Multi-view Mira turnaround & 14-part mesh cutting** (matching Kavi's `front`/`side`/`rear` turnaround + color-matching Kavi's hair hue drift!).
2. **True 2.5D head-turn parallax** (subtle nose/ear/bangs parallax shift when `head_yaw_deg` changes during OTS dialogue cuts).
3. **Full-body + facial unified scene** combining MF4 rooftop world (`InteractiveScene` rain/door/props/walk) with MF5 live close-up facial acting & camera shot cuts (wide → OTS → close-up!).
4. **DAG selective re-rendering & Studio timeline scrub** (only regenerate changed dialogue lines/shots instead of full videos!).
5. **Neural lip-sync decision gate:** Decide explicitly with founder whether downloading `MuseTalk-1.5-q4` or a forced phoneme aligner is justified vs keeping the ultra-fast `0.965 ms/f` 2D rig.

# SF-LAB_edu — How Reusable Scenes Work in SceneForge

## 10 Required Constitution Questions

- **1. WHAT:** SceneForge — reusable environment, lighting, weather, and continuity subsystem.
- **2. WHY:** Remove hardcoded backgrounds and prevent floating feet or mismatched shadows.
- **3. PROBLEM:** Ad-hoc per-script scene code broke reuse and shot-to-shot consistency.
- **4. HOW (TECH):** Multi-plane parallax, directional contact shadows, unified wind field, SHA-256 caching.
- **5. HOW (IMPL):** creatoros/sceneforge/ implementing creatoros.core.SceneForgeHook with JSON SceneSpecs.
- **6. TESTS:** 5 unit tests, 3-env x cold/warm CPU bench, 4 weather tiers, ground-drift & light-flip fault checks.
- **7. RESULTS:** Lab 25.36 ms/f, Rooftop 35.35 ms/f, Alley 49.05 ms/f; 0 drift errors missed.
- **8. DID NOT WORK / LIMITS:** Procedural facades are simpler than painted matte art; no 2D normal maps yet; human QA pending.
- **9. LEARNED:** Caching static layers + locking ground/light rules delivers fast, coherent worlds at zero cost.
- **10. NEXT:** StoryForge scripts + DirectorForge camera blocking across SceneForge worlds.

# Scaling 8 Live Facial Rigs on Apple M4 (MF5-J_edu)

**1. What**
Modular PerformanceEngine benchmark.

**2. Problem**
Heavy AI models block local scaling.

**3. Why**
Interactive editing needs fast preview.

**4. Method**
9-stage decoupled JSON pipeline.

**5. Old Limit**
Single integrated script.

**6. Change**
Reusable CharacterPerformanceProfile hooks.

**7. Result**
8 heads in 7.306 ms/f (136.9 FPS).

**8. Limits**
CPU-only face timing (excl. VideoToolbox encode).

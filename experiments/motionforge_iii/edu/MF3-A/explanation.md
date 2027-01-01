# Fixing Physics Spikes & Audio Peaks (MF3-A_edu)

**1. What are we investigating?**
Known MotionForge II defects: scarf spike at t=10.90s, treadmill metric inflation, and -0.9 dBTP audio peak.

**2. Why does it matter?**
Approximated anchors and misleading metrics conceal real bugs and hurt animation believability.

**3. Previous approach**
Estimated collar height from stand_hip_h; raw foot delta conflated belt speed with slip; alimiter=0.82.

**4. New method**
Exact wb['torso'].end anchor, substep linear anchor interpolation, PBD follow-the-leader cap, separated metrics, alimiter=0.76.

**5. Visual comparison**
Side-by-side clean crouch/landing shows coral scarf resting cleanly behind neck with zero skyward spike.

**6. Actual result**
Scarf max stretch 0.0%, bone error 0.0 px, ground penetration 0.0 px, audio <= -1.0 dBTP.

**7. Remaining limits**
Single 3/4 view sprite in MF3-A; human listening review still recommended.

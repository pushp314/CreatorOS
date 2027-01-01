# Why Animated Faces Need Rigs Not Just Sprites (MF5-A_edu)

**1. What**
Parameterized 2D facial rig vs sprite switching.

**2. Problem**
Discrete sprites pop and drift.

**3. Why**
Preserves character identity at low RAM.

**4. Method**
14-channel cel overlays + localized jaw warp.

**5. Old Limit**
Single 6-expr MF3 rig.

**6. Change**
Character-agnostic JSON anchors (Kavi + Mira).

**7. Result**
0.965 ms/f CPU-only.

**8. Limits**
2D side-plane rig, no 3D nose turn.

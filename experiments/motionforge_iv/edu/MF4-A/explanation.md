# How Games Stop Objects Passing Through Walls (MF4-A_edu)

**1. Problem**
Detecting overlaps and preventing fast tunneling across AABBs, circles, capsules, and rotated OBBs.

**2. Why it matters**
Prevents clipping, floating props, and wasted O(n^2) CPU checks.

**3. Previous method**
Naive pairwise circle/box checks without CCD.

**4. New method**
SpatialHashGrid + SAT narrow-phase + conservative swept CCD.

**5. Comparison**
Same contacts verified with dramatically fewer pair checks.

**6. Result**
250 objects: 31125 -> 220 checks (22.0x faster), CCD caught thin-wall projectile.

**7. Limits**
Capsule-vs-poly uses 5-sample approximation rather than exact GJK.

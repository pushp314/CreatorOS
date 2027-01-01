# Stopping Characters From Skating on Ice (MF3-D_edu)

**1. What are we investigating?**
Eliminating stance-phase foot sliding using persistent world-space IK locks.

**2. Why does it matter?**
Foot slip instantly ruins weight and ground contact, even with clean art.

**3. Previous approach**
Open-loop FK (14.911 px/f) and relative-offset IK in MF2-C (6.078 px/f).

**4. New method**
Latch landing world X on heel-strike, hold locked until toe-off, dynamic pelvis drop for reachability.

**5. Visual comparison**
Split translating walk->run demo with green ground-pin circles on locked stance feet.

**6. Actual result**
0.295 px/f mean (95.1% reduction vs MF2-C 6.078 px/f; target <= 1.216 px/f).

**7. Remaining limits**
Reach-limit safety clamps slightly shift foot during rapid acceleration/deceleration.

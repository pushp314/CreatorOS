# Teaching an Animated Hand to Hold Objects (MF4-C_edu)

**1. Problem**
Accurate reaching, grasping, carrying, pushing, door opening, and single-owner safety.

**2. Why it matters**
Unattached floating props break immersion immediately.

**3. Previous method**
Free arm swings with no world targets.

**4. New method**
Analytical 2-bone arm IK + weight lean + atomic InteractionManager ownership.

**5. Comparison**
Hardcoded offset vs basic attach vs coordinated IK + lean.

**6. Result**
Zero invalid dual-ownership accepted; reachable anchors locked cleanly.

**7. Limits**
2D side-plane lean approximation; fingers are simplified hand sprites.

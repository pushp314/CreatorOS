# Coordinating Two Animated Characters (MF4-D_edu)

**1. Problem**
Coordinating multiple independent characters without ghosting or dual prop ownership.

**2. Why it matters**
Real stories require dialogue, handoffs, and teamwork.

**3. Previous method**
Single Kavi actor only.

**4. New method**
MultiCharacterCoordinator + Mira (Apache-2.0, af_heart) + atomic transfer().

**5. Comparison**
Independent rigs approaching, shaking hands, transferring package, joint push.

**6. Result**
Strict body separation >= 100 px and 0 corrupt ownership states.

**7. Limits**
Mira currently uses one neutral sprite (multi-view turnaround deferred).

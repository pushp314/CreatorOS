# Heavy vs Light Objects in 2D Physics (MF4-B_edu)

**1. Problem**
Simulating mass, gravity, spin, restitution, friction, stacks, and chain reactions locally.

**2. Why it matters**
Gives animated worlds believable weight without heavy engines.

**3. Previous method**
Simple character parabola without rigid object dynamics.

**4. New method**
Semi-implicit Euler 240 Hz sequential impulse solver + Baumgarte correction + sleeping.

**5. Comparison**
Heavy (5 kg) vs light (1 kg) collision + low vs high friction surfaces.

**6. Result**
Zero sinking stacks, elastic horizontal momentum verified in unit tests.

**7. Limits**
Simplified 2D contact manifold (single contact point per pair).

# Making Scarves, Hair & Jackets Feel Alive (MF3-E_edu)

**1. What are we investigating?**
Multi-chain Verlet secondary physics (scarf, hair, jacket hems) with wind, inertia, and torso/floor collision.

**2. Why does it matter?**
Secondary motion bridges rigid poses and makes speed/stops/impacts feel physical.

**3. Previous approach**
120 Hz single scarf without anchor interpolation or torso capsule.

**4. New method**
240 Hz substeps, interpolated bone anchors, chest capsule exclusion for nodes 3+, PBD follow-the-leader lock.

**5. Visual comparison**
Live wind-gust, sprint, stop, and landing stress test with node overlay.

**6. Actual result**
0.0% end-of-frame stretch across scarf, hair, and jacket hems; zero floor/torso pass-through.

**7. Remaining limits**
2D ribbon approximation cannot drape behind/in front of torso dynamically in full 3D.

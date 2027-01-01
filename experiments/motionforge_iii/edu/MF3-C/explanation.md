# Rigid Sprites vs Deformable LBS Meshes (MF3-C_edu)

**1. What are we investigating?**
Rigid sprite rotation vs overlapping caps vs triangulated LBS vs convex bulge-compensated LBS.

**2. Why does it matter?**
Joint seams and cutout gaps break anime illusion during deep knee/elbow flex.

**3. Previous approach**
Overlapping RGBA sprites with circular end-caps (MotionForge II).

**4. New method**
Piecewise-affine 2D triangle mesh with smoothstep weights and outer convex bulge compensation.

**5. Visual comparison**
4-panel comparison bending the exact same limb through 0..105 deg with wireframe overlay.

**6. Actual result**
Zero inverted triangles (1/1) at 80 deg bend with zero proprietary runtimes.

**7. Remaining limits**
Higher CPU cost per limb than rigid warpAffine; extreme >135 deg bends still show subtle crease stretching.

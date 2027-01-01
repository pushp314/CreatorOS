# Generating Four Consistent Anime Views (MF3-B_edu)

**1. What are we investigating?**
Multi-view turnaround consistency (front, 3/4, side, rear) using local Apache-2.0 FLUX.2 Klein 4B Edit.

**2. Why does it matter?**
Side runs and rear shots look distorted when forced onto a single 3/4 illustration.

**3. Previous approach**
Single pose_neutral.png 3/4 sprite cut into 14 segments.

**4. New method**
Sequential flux2-klein-4b edit calls under eco_4gb + Lab floodfill & Depth-Anything-V2-Small alpha extraction.

**5. Visual comparison**
Four-view model sheet proves consistent teal jacket, coral scarf, cargo pants, and sneakers.

**6. Actual result**
71.9–73.4s/view, 4.046 GB peak MLX, cool thermals, Apache-2.0 commercial-safe.

**7. Remaining limits**
Subtle hair hue warmth drift (cool blue-black -> dark brown) and missing diagonal strap on side/rear.

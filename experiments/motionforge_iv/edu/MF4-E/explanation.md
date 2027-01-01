# How Characters Pathfind Around Obstacles (MF4-E_edu)

**1. Problem**
Deterministic routing around static and newly blocked obstacles.

**2. Why it matters**
Characters must navigate credibly with zero cloud latency.

**3. Previous method**
Scripted straight-line X velocity.

**4. New method**
NavGrid 8-connected A* + octile heuristic + steering separation + 10-state FSM.

**5. Comparison**
Blocked route triggers instant replanning; unreachable goals safely wait.

**6. Result**
Sub-millisecond replans verified in tests and visualized live.

**7. Limits**
Grid discretization yields slight zig-zag paths prior to spline smoothing.

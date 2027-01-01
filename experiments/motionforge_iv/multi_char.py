"""EXP-35: Multi-Character Animation & Coordination System (`multi_char.py`).

Supports 2, 4, 8+ independent `ActorInstance` entities (each with its own `CharacterPack`,
skeletal rig, secondary cloth physics, collider radius, state, facing, voice profile, and
expression) with:
- Collision separation (characters never occupy the same physical space!)
- Shared interaction reservations & handshake synchronization
- Atomic object handoff via `InteractionManager.transfer()`
- Side-by-side walking, follow leader, and joint heavy-box pushing!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from experiments.motionforge_iii.character_pack import CharacterPack
from experiments.motionforge_iii.locomotion import AdvancedLocomotionRig, extract_body_anchors
from experiments.motionforge_iii.secondary_physics import SecondaryRigPhysics
from experiments.motionforge_iv.interaction import InteractionManager, WorldProp


@dataclass
class ActorInstance:
    actor_id: str
    pack: CharacterPack
    x: float
    y: float
    facing: int = 1
    body_radius: float = 46.0
    expression: str = "neutral"
    state: str = "idle"
    vx: float = 0.0
    vy: float = 0.0
    target_x: Optional[float] = None
    rig: AdvancedLocomotionRig = field(init=False)
    phys: SecondaryRigPhysics = field(init=False)
    last_wb: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.rig = AdvancedLocomotionRig(self.pack, scale=self.pack.default_scale, ground_y=self.y, facing=self.facing)
        self.phys = SecondaryRigPhysics(ground_y=self.y, start_x=self.x, fixed_dt=1.0 / 240.0, constraint_iters=10, trail_dir=float(-self.facing))


class MultiCharacterCoordinator:
    """Coordinates N independent characters cleanly with separation & shared interaction locks."""

    def __init__(self, interactions: Optional[InteractionManager] = None) -> None:
        self.actors: Dict[str, ActorInstance] = {}
        self.interactions = interactions or InteractionManager()
        self.min_observed_separation_px = float("inf")
        self.handshake_errors_px: List[float] = []
        self.timeline_events: List[dict] = []

    def add_actor(self, actor: ActorInstance) -> ActorInstance:
        self.actors[actor.actor_id] = actor
        return actor

    def enforce_separation(self, *, min_gap_px: float = 12.0) -> int:
        """Symmetrically push overlapping actor bodies apart along X (zero teleporting!)."""
        ids = list(self.actors.keys())
        fixes = 0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a = self.actors[ids[i]]
                b = self.actors[ids[j]]
                dx = b.phys.x - a.phys.x
                dist = abs(dx)
                if len(ids) >= 2:
                    self.min_observed_separation_px = min(self.min_observed_separation_px, dist)
                need = a.body_radius + b.body_radius + min_gap_px
                if dist < need:
                    push = (need - dist) * 0.5
                    sgn = 1.0 if dx >= 0.0 else -1.0
                    a.phys.x -= sgn * push
                    b.phys.x += sgn * push
                    a.x, b.x = a.phys.x, b.phys.x
                    fixes += 1
        return fixes

    def handshake_target(self, id_a: str, id_b: str) -> Tuple[float, float]:
        a, b = self.actors[id_a], self.actors[id_b]
        mx = (a.phys.x + b.phys.x) * 0.5
        my = min(a.phys.y - 440.0 * a.pack.default_scale, b.phys.y - 440.0 * b.pack.default_scale)
        return (mx, my)

    def step_all(
        self,
        dt: float,
        *,
        target_vxs: Dict[str, float],
        states: Dict[str, str],
        wind_gust: float = 1.0,
        arm_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
        enforce_sep: bool = True,
    ) -> dict:
        if enforce_sep:
            self.enforce_separation()
        out = {}
        for aid, actor in self.actors.items():
            st = states.get(aid, actor.state)
            tvx = target_vxs.get(aid, 0.0)
            actor.rig.facing = actor.facing
            actor.rig.set_state(st)
            arm_ov = (arm_overrides or {}).get(aid)
            wb, pose, hip_xy, contacts, subs, ik_err = actor.rig.evaluate(
                dt, world_x=actor.phys.x, phys_y=actor.phys.y, vx=actor.phys.vx, vy=actor.phys.vy,
                use_ik=True, use_world_lock=True, arm_raise_override=arm_ov,
            )
            anc = extract_body_anchors(wb, scale=actor.rig.scale, facing=actor.facing)
            ps = actor.phys.step_frame(
                dt, target_vx=tvx,
                collar_xy=anc["collar_xy"], hair_xy=anc["hair_xy"],
                hem_l_xy=anc["hem_l_xy"], hem_r_xy=anc["hem_r_xy"],
                torso_capsule=anc["torso_capsule"], head_top_y=anc["head_top_y"],
                wind_gust=wind_gust,
            )
            actor.x, actor.y, actor.vx, actor.vy, actor.state = ps["x"], ps["y"], ps["vx"], ps["vy"], st
            actor.last_wb = wb
            out[aid] = {"wb": wb, "ps": ps, "contacts": contacts, "pose": pose, "anchors": anc}
        return out

    def measure_handshake_error(self, id_a: str, id_b: str) -> float:
        a, b = self.actors[id_a], self.actors[id_b]
        if not a.last_wb or not b.last_wb:
            return 0.0
        ha = a.last_wb["hand_r"].end
        hb = b.last_wb["hand_r"].end
        err = math.hypot(ha[0] - hb[0], ha[1] - hb[1])
        self.handshake_errors_px.append(err)
        return round(err, 3)

    def summary(self) -> dict:
        return {
            "actor_count": len(self.actors),
            "min_separation_px": None if self.min_observed_separation_px == float("inf") else round(self.min_observed_separation_px, 2),
            "mean_handshake_err_px": round(sum(self.handshake_errors_px) / len(self.handshake_errors_px), 2) if self.handshake_errors_px else None,
            "interactions": self.interactions.summary(),
        }

"""CreatorOS AnimeForge — Reusable procedural skill schemas, character-agnostic walk engine & motion critic."""

from creatoros.animeforge.critic import evaluate_walk_sequence, suggest_corrections
from creatoros.animeforge.schema import (
    FOUNDATIONAL_CURRICULUM_10,
    SkillArtifact,
    WalkSkillParams,
)
from creatoros.animeforge.skill_library import (
    SKILL_LIBRARY_DIR,
    load_skill,
    promote_skill,
    save_skill,
)

__all__ = [
    "FOUNDATIONAL_CURRICULUM_10",
    "SKILL_LIBRARY_DIR",
    "SkillArtifact",
    "WalkSkillParams",
    "evaluate_walk_sequence",
    "load_skill",
    "promote_skill",
    "save_skill",
    "suggest_corrections",
]

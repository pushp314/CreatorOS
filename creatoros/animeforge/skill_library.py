"""Reusable Skill Library manager (`skill_library/<category>/<skill>.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from creatoros.animeforge.schema import SkillArtifact
from creatoros.config import ROOT_DIR

SKILL_LIBRARY_DIR = ROOT_DIR / "skill_library"


def _skill_path(skill_id: str, category: str, base_dir: Path | None = None) -> Path:
    root = base_dir if base_dir is not None else SKILL_LIBRARY_DIR
    return root / category / f"{skill_id}.json"


def save_skill(artifact: SkillArtifact, base_dir: Path | None = None) -> Path:
    p = _skill_path(artifact.skill_id, artifact.category, base_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p


def load_skill(skill_id: str, category: str, base_dir: Path | None = None) -> SkillArtifact:
    p = _skill_path(skill_id, category, base_dir)
    return SkillArtifact.from_dict(json.loads(p.read_text(encoding="utf-8")))


def promote_skill(
    candidate: SkillArtifact,
    *,
    require_transfer_pass: bool = True,
    base_dir: Path | None = None,
) -> tuple[bool, str, Optional[Path]]:
    """Strict promotion gate: NEVER promote solely because candidate is newer."""
    if require_transfer_pass:
        t_all = candidate.transfer_checks.get("all_passed")
        if t_all is not True:
            return False, "transfer_validation_not_passed", None

    p = _skill_path(candidate.skill_id, candidate.category, base_dir)
    if p.is_file():
        cur = SkillArtifact.from_dict(json.loads(p.read_text(encoding="utf-8")))
        if candidate.auto_score <= cur.auto_score:
            return (
                False,
                f"score_not_better_than_incumbent ({candidate.auto_score:.2f} <= {cur.auto_score:.2f})",
                None,
            )

    candidate.status = "VALIDATED_SKILL"
    saved = save_skill(candidate, base_dir=base_dir)
    return True, "promoted", saved


def list_skills(base_dir: Path | None = None) -> List[SkillArtifact]:
    root = base_dir if base_dir is not None else SKILL_LIBRARY_DIR
    if not root.is_dir():
        return []
    out: List[SkillArtifact] = []
    for f in sorted(root.rglob("*.json")):
        out.append(SkillArtifact.from_dict(json.loads(f.read_text(encoding="utf-8"))))
    return out

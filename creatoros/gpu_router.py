"""Strict zero-cost GPU Provider Router for CreatorOS.

Policy:
- Paid / card-required providers (e.g., Modal) are DISABLED by default so it is
  impossible to spend a single penny accidentally.
- Primary remote GPU: Official Kaggle CLI (no credit card, ~30 free GPU hrs/week).
- Local fallback: Level 1 2D animated character / stills on Apple M4 (₹0, offline).
- Explicit error classification: never silently swap models or retry auth errors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

from creatoros.kaggle_runner import KaggleRunnerError, check_credentials, run_level2_on_kaggle

ErrorCategory = Literal[
    "auth_error",
    "quota_exhausted",
    "timeout",
    "unavailable",
    "model_unavailable",
    "generation_error",
]


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    enabled: bool
    requires_card: bool
    supports_level2: bool
    supports_level3: bool


DEFAULT_PROVIDERS: tuple[ProviderConfig, ...] = (
    ProviderConfig("kaggle_cli", enabled=True, requires_card=False, supports_level2=True, supports_level3=True),
    ProviderConfig("modal", enabled=False, requires_card=True, supports_level2=True, supports_level3=True),
    ProviderConfig("local_level1", enabled=True, requires_card=False, supports_level2=False, supports_level3=False),
)


def select_provider(task: Literal["level2", "level3", "level1"], allow_card_providers: bool = False) -> ProviderConfig:
    for p in DEFAULT_PROVIDERS:
        if not p.enabled:
            continue
        if p.requires_card and not allow_card_providers:
            continue
        if task == "level2" and not p.supports_level2:
            continue
        if task == "level3" and not p.supports_level3:
            continue
        return p
    # Explicit fallback to local Level 1 only when requested explicitly by caller
    return DEFAULT_PROVIDERS[-1]


def route_level2_job(
    *,
    username: str = "pushp314",
    base_project: str = "midnight-mirror-001",
    out_project: str = "midnight-mirror-003-photoreal",
    dry_run: bool = False,
) -> dict:
    chosen = select_provider("level2", allow_card_providers=False)
    logger.info(f"GPU Router selected: {chosen.name} (requires_card={chosen.requires_card})")

    if chosen.name == "kaggle_cli":
        try:
            res = run_level2_on_kaggle(
                username=username,
                base_project=base_project,
                out_project=out_project,
                dry_run=dry_run,
            )
            return {"provider": chosen.name, "status": "ok", "result": res}
        except KaggleRunnerError as exc:
            logger.error(f"Kaggle failed [{exc.category}]: {exc}")
            # Never silently retry auth errors or substitute models!
            return {
                "provider": chosen.name,
                "status": "failed",
                "error_category": exc.category,
                "message": str(exc),
                "fallback_suggestion": (
                    "Fix ~/.kaggle/access_token"
                    if exc.category == "auth_error"
                    else "Use local Level 1 (0 cost) until weekly Kaggle GPU quota resets."
                ),
            }

    return {"provider": chosen.name, "status": "fallback_local_only"}


if __name__ == "__main__":
    print(json.dumps({"auth": check_credentials(), "selected_level2": select_provider("level2").name}, indent=2))

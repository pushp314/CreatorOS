"""Asset Registry — SHA-256 content-addressed tracking for media, models, and licenses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AssetRecord:
    asset_id: str
    kind: str  # "audio" | "artwork" | "animation" | "model" | "scene" | "subtitle" | "config"
    path: str
    sha256: str
    size_bytes: int
    license: str
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    dependencies: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AssetRecord":
        allowed = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in allowed})


class AssetRegistry:
    """Tracks CreatorOS assets with SHA-256 deduplication to prevent redundant regeneration."""

    def __init__(self) -> None:
        self._by_id: Dict[str, AssetRecord] = {}
        self._by_sha: Dict[str, str] = {}

    def register_record(self, record: AssetRecord, *, allow_duplicate_sha: bool = False) -> AssetRecord:
        if not allow_duplicate_sha and record.sha256 in self._by_sha:
            existing_id = self._by_sha[record.sha256]
            return self._by_id[existing_id]
        self._by_id[record.asset_id] = record
        self._by_sha[record.sha256] = record.asset_id
        return record

    def register_file(
        self,
        path: Path,
        *,
        asset_id: Optional[str] = None,
        kind: str,
        license: str,
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
        dependencies: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[AssetRecord, bool]:
        """Register a file on disk. Returns `(record, reused_existing)`."""
        digest = sha256_file(path)
        if digest in self._by_sha:
            return self._by_id[self._by_sha[digest]], True
        aid = asset_id or f"{kind}:{digest[:16]}"
        rec = AssetRecord(
            asset_id=aid,
            kind=kind,
            path=str(path),
            sha256=digest,
            size_bytes=path.stat().st_size,
            license=license,
            model_id=model_id,
            model_version=model_version,
            dependencies=list(dependencies or []),
            tags=list(tags or []),
            metadata=dict(metadata or {}),
        )
        self._by_id[aid] = rec
        self._by_sha[digest] = aid
        return rec, False

    def find_by_sha256(self, digest: str) -> Optional[AssetRecord]:
        aid = self._by_sha.get(digest)
        return self._by_id.get(aid) if aid else None

    def get(self, asset_id: str) -> AssetRecord:
        return self._by_id[asset_id]

    def list_by_kind(self, kind: str) -> List[AssetRecord]:
        return [r for r in self._by_id.values() if r.kind == kind]

    def list_all(self) -> List[AssetRecord]:
        return [self._by_id[k] for k in sorted(self._by_id)]

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"schema_version": "1.0", "assets": [r.to_dict() for r in self.list_all()]}, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: Path) -> "AssetRegistry":
        reg = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("assets", []):
            reg.register_record(AssetRecord.from_dict(row), allow_duplicate_sha=True)
        return reg

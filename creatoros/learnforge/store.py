"""Lightweight SQLite Experiment, Curriculum, Skill & Preference Store (`store.py`).

Uses Python stdlib `sqlite3` (zero new dependencies, works completely offline on M4).
Explicitly keeps `human_score` NULL until provided by a human supervisor and supports
future lightweight preference-ranking ML without falsely claiming training today.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from creatoros.animeforge.schema import FOUNDATIONAL_CURRICULUM_10
from creatoros.config import ROOT_DIR

DEFAULT_DB_PATH = ROOT_DIR / "trainingdata" / "animeforge" / "learnforge.sqlite"


class LearnForgeStore:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.seed_curriculum()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "LearnForgeStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                exp_id TEXT PRIMARY KEY,
                parent_id TEXT,
                skill TEXT NOT NULL,
                iteration INTEGER NOT NULL,
                mechanism TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                params_json TEXT NOT NULL,
                input_assets_json TEXT NOT NULL,
                git_commit TEXT NOT NULL,
                engine_version TEXT NOT NULL,
                seed INTEGER,
                output_video TEXT,
                metrics_json TEXT NOT NULL,
                defects_json TEXT NOT NULL,
                auto_score REAL,
                human_score REAL,
                correction_applied TEXT,
                comparison_json TEXT,
                render_duration_s REAL,
                peak_rss_mb REAL,
                lessons TEXT,
                reusable_skill_ref TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS preferences (
                pref_id INTEGER PRIMARY KEY AUTOINCREMENT,
                skill TEXT NOT NULL,
                exp_a TEXT NOT NULL,
                exp_b TEXT NOT NULL,
                winner TEXT,
                reviewer TEXT NOT NULL,
                rationale TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                source_exp_id TEXT NOT NULL,
                auto_score REAL,
                human_score REAL,
                transfer_passed INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS curriculum (
                idx INTEGER PRIMARY KEY,
                skill_id TEXT UNIQUE NOT NULL,
                category TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT
            );
            """
        )
        self._conn.commit()

    def seed_curriculum(self) -> None:
        for row in FOUNDATIONAL_CURRICULUM_10:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO curriculum (idx, skill_id, category, status, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(row["index"]), row["skill_id"], row["category"], row["status"], row["notes"]),
            )
        self._conn.commit()

    def update_curriculum_status(self, skill_id: str, status: str, notes: str) -> None:
        self._conn.execute(
            "UPDATE curriculum SET status=?, notes=? WHERE skill_id=?",
            (status, notes, skill_id),
        )
        self._conn.commit()

    def record_experiment(self, rec: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO experiments (
                exp_id, parent_id, skill, iteration, mechanism, hypothesis,
                params_json, input_assets_json, git_commit, engine_version,
                seed, output_video, metrics_json, defects_json,
                auto_score, human_score, correction_applied, comparison_json,
                render_duration_s, peak_rss_mb, lessons, reusable_skill_ref,
                status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["exp_id"],
                rec.get("parent_id"),
                rec["skill"],
                int(rec["iteration"]),
                rec["mechanism"],
                rec["hypothesis"],
                json.dumps(rec.get("params", {})),
                json.dumps(rec.get("input_assets", {})),
                rec.get("git_commit", "unknown"),
                rec.get("engine_version", "animeforge_genesis_v1"),
                rec.get("seed"),
                rec.get("output_video"),
                json.dumps(rec.get("metrics", {})),
                json.dumps(rec.get("defects", [])),
                rec.get("auto_score"),
                rec.get("human_score"),  # strictly None unless supervisor rates!
                rec.get("correction_applied"),
                json.dumps(rec.get("comparison")) if rec.get("comparison") is not None else None,
                rec.get("render_duration_s"),
                rec.get("peak_rss_mb"),
                rec.get("lessons", ""),
                rec.get("reusable_skill_ref"),
                rec["status"],
                rec.get("created_at", now),
            ),
        )
        self._conn.commit()

    def record_skill(
        self,
        *,
        skill_id: str,
        category: str,
        version: str,
        artifact_path: str,
        source_exp_id: str,
        auto_score: float,
        transfer_passed: bool,
        human_score: Optional[float] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO skills (
                skill_id, category, version, artifact_path, source_exp_id,
                auto_score, human_score, transfer_passed, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                skill_id, category, version, artifact_path, source_exp_id,
                auto_score, human_score, 1 if transfer_passed else 0, now,
            ),
        )
        self._conn.commit()

    def record_preference(
        self,
        *,
        skill: str,
        exp_a: str,
        exp_b: str,
        winner: Optional[str],
        reviewer: str,
        rationale: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO preferences (skill, exp_a, exp_b, winner, reviewer, rationale, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (skill, exp_a, exp_b, winner, reviewer, rationale, now),
        )
        self._conn.commit()

    def list_experiments(self, skill: Optional[str] = None) -> List[Dict[str, Any]]:
        q = "SELECT * FROM experiments"
        args: tuple[Any, ...] = ()
        if skill:
            q += " WHERE skill=?"
            args = (skill,)
        q += " ORDER BY iteration ASC, exp_id ASC"
        rows = self._conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("params_json", "input_assets_json", "metrics_json", "defects_json", "comparison_json"):
                if d.get(k):
                    d[k[:-5]] = json.loads(d[k])
                del d[k]
            out.append(d)
        return out

    def list_curriculum(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM curriculum ORDER BY idx ASC").fetchall()]

    def export_jsonl(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_experiments()
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return out_path

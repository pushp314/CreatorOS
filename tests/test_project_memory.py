"""Unit tests for CreatorOS persistent project memory & compliance validator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from creatoros.memory_check import (
    REQUIRED_MEMORY_FILES,
    check_memory_docs,
    check_sandbox_archive,
    run_all_checks,
)


class TestProjectMemory(unittest.TestCase):
    def test_repo_memory_and_sandbox_pass(self) -> None:
        res = run_all_checks()
        self.assertTrue(res["passed"], f"Unexpected errors: {res}")
        self.assertEqual(len(res["memory"]["checked_files"]), len(REQUIRED_MEMORY_FILES))
        self.assertGreaterEqual(res["sandbox"]["entries_checked"], 30)

    def test_detects_missing_educational_fields_and_bad_tags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sb = Path(td)
            (sb / "Metadata").mkdir()
            (sb / "Reports").mkdir()
            idx = {
                "version": 1,
                "next_id_num": 2,
                "entries": [{"experiment_id": "RS-0001", "sha256": "abc123"}],
            }
            (sb / "archive_index.json").write_text(json.dumps(idx), encoding="utf-8")
            bad_meta = {
                "experiment_id": "RS-0001",
                "tags": ["CreatorOS", "IK", "ExtraSpam"],
                "license_status": "COMMERCIAL_SAFE (Apache-2.0)",
                "upload_policy": "BOGUS",
                "youtube_description": "Path leak /Users/alice/secret",
                "variant_type": "educational",
            }
            (sb / "Metadata" / "RS-0001.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            res = check_sandbox_archive(sb)
            errs = "\n".join(res["errors"])
            self.assertIn("invalid_tags", errs)
            self.assertIn("unsupported_upload_policy", errs)
            self.assertIn("public_desc_leak", errs)
            self.assertIn("missing_educational_narration_script", errs)
            self.assertIn("missing_educational_subtitle_srt", errs)

    def test_detects_secret_in_memory_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in REQUIRED_MEMORY_FILES:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x" * 240, encoding="utf-8")
            (root / "PROJECT_MEMORY.md").write_text("x" * 240 + "\nAIzaSyDummyKeyValue1234567890", encoding="utf-8")
            res = check_memory_docs(root)
            self.assertTrue(any("leak_in_PROJECT_MEMORY.md" in e for e in res["errors"]))


if __name__ == "__main__":
    unittest.main()

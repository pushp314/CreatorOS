"""Isolated stdlib unittest suite for CreatorOS Render Sandbox Archive Protocol."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from creatoros.render_sandbox import (
    archive_experiment,
    format_youtube_title,
    get_sandbox_summary,
    validate_tags,
)


def _make_fake_mp4(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + payload)
    return path


class RenderSandboxTests(unittest.TestCase):
    def test_archive_structure_naming_tags_and_description(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            archive_dir = tmp_path / "Render Sandbox"
            src = _make_fake_mp4(tmp_path / "exp_a" / "final.mp4", b"video-alpha-001")

            res = archive_experiment(
                src,
                experiment_name="MLX 4GB Memory Cap",
                result="Benchmark",
                tag_secondary="Memory Optimization",
                objective="Measure MLX memory capping behavior.",
                method="resource_guard.py eco_4gb profile",
                result_summary="Memory capped at 4.0 GB.",
                known_limitations="GPU shader % cannot be hard-capped.",
                license_status="COMMERCIAL_SAFE (Apache-2.0)",
                archive_dir=archive_dir,
            )
            self.assertEqual(res["status"], "archived")
            self.assertEqual(res["experiment_id"], "RS-0001")
            meta = res["metadata"]
            self.assertEqual(meta["youtube_title"], "RS-0001 | MLX 4GB Memory Cap | Benchmark")
            self.assertLessEqual(len(meta["youtube_title"]), 100)
            self.assertEqual(meta["archive_filename"], "RS-0001 - MLX 4GB Memory Cap - Benchmark.mp4")
            self.assertEqual(meta["tags"], ["CreatorOS", "Memory Optimization"])
            self.assertIsNone(meta["youtube_video_id"])
            self.assertIsNone(meta["peak_memory_gb"])
            self.assertEqual(meta["upload_policy"], "HOLD")
            self.assertIn("Render Sandbox — Build. Render. Break. Repeat.", meta["youtube_description"])
            self.assertIn("https://github.com/pushp314/creatoros", meta["youtube_description"])

            # Original asset untouched
            self.assertTrue(src.is_file())
            self.assertTrue((archive_dir / "Videos" / meta["archive_filename"]).is_file())
            self.assertTrue((archive_dir / "Metadata" / "RS-0001.json").is_file())
            self.assertTrue((archive_dir / "Reports").is_dir())

            # JSON + CSV parity
            idx = json.loads((archive_dir / "archive_index.json").read_text())
            self.assertEqual(idx["next_id_num"], 2)
            self.assertEqual(len(idx["entries"]), 1)
            with (archive_dir / "archive_index.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["experiment_id"], "RS-0001")
            self.assertEqual(rows[0]["tag_1"], "CreatorOS")
            self.assertEqual(rows[0]["tag_2"], "Memory Optimization")

    def test_sha256_dedup_and_parent_versioning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            archive_dir = tmp_path / "Render Sandbox"
            src1 = _make_fake_mp4(tmp_path / "v1.mp4", b"same-bytes")
            src1_copy = _make_fake_mp4(tmp_path / "v1_dup.mp4", b"same-bytes")
            src2 = _make_fake_mp4(tmp_path / "v2.mp4", b"different-bytes-v2")

            r1 = archive_experiment(
                src1, experiment_name="Test A", result="Prototype", tag_secondary="FLUX2",
                objective="Obj", method="Met", result_summary="Res", archive_dir=archive_dir,
            )
            r_dup = archive_experiment(
                src1_copy, experiment_name="Test A Copy", result="Prototype", tag_secondary="FLUX2",
                objective="Obj", method="Met", result_summary="Res", archive_dir=archive_dir,
            )
            r2 = archive_experiment(
                src2, experiment_name="Test A v2", result="Passed", tag_secondary="FLUX2",
                objective="Obj", method="Met", result_summary="Res", parent_experiment_id=r1["experiment_id"],
                archive_dir=archive_dir,
            )
            self.assertEqual(r1["experiment_id"], "RS-0001")
            self.assertEqual(r_dup["status"], "duplicate_skipped")
            self.assertEqual(r_dup["experiment_id"], "RS-0001")
            self.assertEqual(r2["experiment_id"], "RS-0002")
            self.assertEqual(r2["metadata"]["parent_experiment_id"], "RS-0001")
            self.assertEqual(get_sandbox_summary(archive_dir)["count"], 2)

    def test_excludes_brand_content_and_enforces_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            archive_dir = tmp_path / "Render Sandbox"
            witlap = _make_fake_mp4(tmp_path / "witlap-pip-logic-001" / "final.mp4", b"wl")
            ash = _make_fake_mp4(tmp_path / "ash-and-thunder-001" / "final.mp4", b"at")
            self.assertEqual(
                archive_experiment(
                    witlap, experiment_name="WL", result="Passed", tag_secondary="UI",
                    objective="O", method="M", result_summary="R", archive_dir=archive_dir,
                )["status"],
                "excluded_brand",
            )
            self.assertEqual(
                archive_experiment(
                    ash, experiment_name="AT", result="Passed", tag_secondary="Anime",
                    objective="O", method="M", result_summary="R", archive_dir=archive_dir,
                )["status"],
                "excluded_brand",
            )
            with self.assertRaises(ValueError):
                validate_tags(["CreatorOS", "A", "B"])
            with self.assertRaises(ValueError):
                validate_tags(["WrongFirst", "FLUX2"])
            with self.assertRaises(ValueError):
                format_youtube_title("RS-0001", "Bad Result", "Awesome")
            long_title = format_youtube_title("RS-0099", "X" * 150, "Inconclusive")
            self.assertLessEqual(len(long_title), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)

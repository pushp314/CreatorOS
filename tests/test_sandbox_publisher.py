"""Isolated stdlib unittest suite for CreatorOS Render Sandbox Publication Adapter."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from creatoros.render_sandbox import archive_experiment, sha256_file
from creatoros.sandbox_publisher import (
    DEFAULT_DRIVE_METADATA_FOLDER_ID,
    DEFAULT_DRIVE_PARENT_ID,
    DEFAULT_DRIVE_VIDEOS_FOLDER_ID,
    GDriveClient,
    evaluate_publication_eligibility,
    inspect_highest_experiment_num,
    publish_experiment,
    scan_public_text_for_leaks,
    sync_experiment_to_drive,
    validate_metadata_schema,
)


def _fake_mp4(path: Path, payload: bytes = b"valid-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + payload)
    return path


def _passing_qa(path: Path) -> dict:
    return {
        "passed": True,
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "format_duration_s": 12.0,
        "video_duration_s": 12.0,
        "audio_duration_s": 12.0,
        "resolution": "1080x1920",
        "fps": 30.0,
        "video_codec": "h264",
        "audio_codec": "aac",
        "pix_fmt": "yuv420p",
        "integrated_lufs": -14.1,
        "true_peak_dbfs": -1.5,
        "black_segments": [],
        "checks": {
            "has_video_stream": True,
            "has_audio_stream": True,
            "video_codec_h264": True,
            "audio_codec_aac": True,
            "pixel_format_yuv420p": True,
            "resolution_match": True,
            "fps_match": True,
            "duration_in_range": True,
            "av_sync_ok": True,
            "no_extended_black_frames": True,
            "no_audio_clipping": True,
        },
    }


class FakeGDriveRunner:
    """In-memory fake for `gdrive` CLI recording call order and preventing real network calls."""

    def __init__(self, videos: list[dict] | None = None, metadata: list[dict] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.videos = list(videos or [])
        self.metadata = list(metadata or [])
        self._by_id: dict[str, dict] = {}
        for item in self.videos + self.metadata:
            self._by_id[item["id"]] = item

    def __call__(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        if cmd[:2] == ["gdrive", "--version"]:
            return subprocess.CompletedProcess(cmd, 0, "gdrive fake 1.0", "")
        if cmd[:3] == ["gdrive", "readonly", "info"]:
            fid = cmd[3]
            if fid == DEFAULT_DRIVE_VIDEOS_FOLDER_ID:
                info = {"id": fid, "name": "Videos", "mimeType": "application/vnd.google-apps.folder", "parents": [DEFAULT_DRIVE_PARENT_ID], "webViewLink": "https://drive.google.com/videos"}
            elif fid == DEFAULT_DRIVE_METADATA_FOLDER_ID:
                info = {"id": fid, "name": "Metadata", "mimeType": "application/vnd.google-apps.folder", "parents": [DEFAULT_DRIVE_PARENT_ID], "webViewLink": "https://drive.google.com/meta"}
            elif fid in self._by_id:
                info = self._by_id[fid]
            else:
                return subprocess.CompletedProcess(cmd, 1, "", "404 not found")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(info), "")
        if cmd[:3] == ["gdrive", "readonly", "ls"]:
            fid = cmd[3]
            items = self.videos if fid == DEFAULT_DRIVE_VIDEOS_FOLDER_ID else self.metadata
            return subprocess.CompletedProcess(cmd, 0, json.dumps(items), "")
        if cmd[:3] == ["gdrive", "mutate", "upload"]:
            local = Path(cmd[3])
            parent = cmd[cmd.index("--parent") + 1]
            new_id = f"fake_{len(self._by_id) + 1}"
            rec = {
                "id": new_id,
                "name": local.name,
                "size": str(local.stat().st_size),
                "md5Checksum": "deadbeef",
                "webViewLink": f"https://drive.google.com/file/d/{new_id}",
            }
            self._by_id[new_id] = rec
            if parent == DEFAULT_DRIVE_VIDEOS_FOLDER_ID:
                self.videos.append(rec)
            else:
                self.metadata.append(rec)
            return subprocess.CompletedProcess(cmd, 0, f"Uploaded {new_id}", "")
        return subprocess.CompletedProcess(cmd, 1, "", f"unexpected cmd: {cmd}")


class SandboxPublisherTests(unittest.TestCase):
    def test_global_id_avoids_local_and_remote_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Render Sandbox"
            fake = FakeGDriveRunner(
                videos=[{"id": "v1", "name": "RS-0019 - Remote Exp - Passed.mp4", "size": "10"}],
                metadata=[{"id": "m1", "name": "RS-0019.json", "size": "5"}],
            )
            src = _fake_mp4(Path(td) / "local.mp4", b"local-1")
            archive_experiment(
                src, experiment_name="Local Exp", result="Prototype", tag_secondary="FLUX2",
                objective="O", method="M", result_summary="R", archive_dir=root,
            )
            info = inspect_highest_experiment_num(root, drive_client=GDriveClient(runner=fake))
            self.assertEqual(info["highest_local"], 1)
            self.assertEqual(info["highest_remote"], 19)
            self.assertEqual(info["next_experiment_id"], "RS-0020")

    def test_eligibility_holds_lightricks_leaks_and_failed_qa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Render Sandbox"
            src = _fake_mp4(Path(td) / "vid.mp4", b"bytes-123")
            res = archive_experiment(
                src,
                experiment_name="Hold Check",
                result="Failed",
                tag_secondary="LTX Video",
                objective="Test hold",
                method="Test",
                result_summary="Failed visual",
                license_status="HOLD_CUSTOM_LICENSE (Lightricks)",
                qa_results={"passed": False, "checks": {"has_audio_stream": False}},
                visual_assessment="Melted frames.",
                flags=["unclear_license"],
                archive_dir=root,
            )
            vp = root / "Videos" / res["metadata"]["archive_filename"]
            # Mock probe via monkeypatching inside this module's imported symbol is unnecessary; check reasons
            eligible, policy, reasons = evaluate_publication_eligibility(res["metadata"], vp)
            self.assertFalse(eligible)
            self.assertEqual(policy, "HOLD")
            self.assertTrue(any("license_not_verified_for_public_release" in r for r in reasons))
            self.assertTrue(any("unresolved_flags" in r for r in reasons))
            self.assertTrue(any("qa_not_passed" in r for r in reasons))

            leaks = scan_public_text_for_leaks("path=/Users/alice/secret key=ya29.abcdefghijklmnopqrstuvwxyz")
            self.assertGreaterEqual(len(leaks), 2)

    def test_verified_open_rail_m_and_non_commercial_with_disclosure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Render Sandbox"
            src = _fake_mp4(Path(td) / "ltx_raw.mp4", b"ltx-video-bytes")
            res = archive_experiment(
                src,
                experiment_name="LTX Raw Test",
                result="Failed",
                tag_secondary="LTX Video",
                objective="Verify Open RAIL-M eligibility logic.",
                method="LTX-Video-0.9.5 silent video-only clip.",
                result_summary="Playable silent video.",
                known_limitations="Machine-generated AI video output; visual collapse.",
                license_status="NON_COMMERCIAL_PUBLIC_SAFE (Open RAIL-M 2025-03-05)",
                qa_results={
                    "passed": False,
                    "checks": {
                        "has_video_stream": True,
                        "has_audio_stream": False,
                        "video_codec_h264": True,
                        "audio_codec_aac": False,
                        "pixel_format_yuv420p": True,
                        "resolution_match": True,
                        "fps_match": True,
                        "duration_in_range": True,
                        "av_sync_ok": False,
                        "no_extended_black_frames": True,
                        "no_audio_clipping": False,
                    },
                },
                visual_assessment="Failed visual quality; preserved for research.",
                archive_dir=root,
            )
            meta = res["metadata"]
            meta["flags"] = []
            vp = root / "Videos" / meta["archive_filename"]
            import creatoros.sandbox_publisher as sp
            orig = sp.probe_video_info
            sp.probe_video_info = lambda _p: {"ok": True, "corrupted": False}
            try:
                ok_nc, pol_nc, reasons_nc = evaluate_publication_eligibility(meta, vp, non_commercial_channel=True)
                self.assertTrue(ok_nc, reasons_nc)
                self.assertEqual(pol_nc, "READY")
                ok_comm, pol_comm, _ = evaluate_publication_eligibility(meta, vp, non_commercial_channel=False)
                self.assertFalse(ok_comm)
                self.assertEqual(pol_comm, "HOLD")
                # Removing machine-generated disclosure must trigger HOLD under Open RAIL-M
                meta_no_disc = dict(meta, youtube_description=meta["youtube_description"].replace("Machine-generated", "Rendered"))
                ok_nd, _, reasons_nd = evaluate_publication_eligibility(meta_no_disc, vp, non_commercial_channel=True)
                self.assertFalse(ok_nd)
                self.assertIn("missing_mandatory_machine_generated_disclosure", reasons_nd)
            finally:
                sp.probe_video_info = orig

    def test_dry_run_and_metadata_first_sync_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Render Sandbox"
            src = _fake_mp4(Path(td) / "exp.mp4", b"real-payload-xyz")
            fake = FakeGDriveRunner()
            client = GDriveClient(runner=fake)

            # Archive one valid READY experiment directly with mocked probe check via direct call
            arc = archive_experiment(
                src,
                experiment_name="Codec Bench",
                result="Benchmark",
                tag_secondary="VideoToolbox",
                objective="Compare libx264 vs h264_videotoolbox.",
                method="FFmpeg dual encode.",
                result_summary="Both passed.",
                known_limitations="None.",
                model_and_version="Apache-2.0 FLUX2",
                rendering_method="VideoToolbox",
                license_status="COMMERCIAL_SAFE (Apache-2.0)",
                qa_results=_passing_qa(src),
                visual_assessment="Crisp and clean.",
                archive_dir=root,
            )
            eid = arc["experiment_id"]
            meta = arc["metadata"]
            meta["upload_policy"] = "READY"
            meta["flags"] = []
            (root / "Metadata" / f"{eid}.json").write_text(json.dumps(meta, indent=2) + "\n")
            idx = json.loads((root / "archive_index.json").read_text())
            idx["entries"][0]["upload_policy"] = "READY"
            idx["entries"][0]["flags"] = []
            (root / "archive_index.json").write_text(json.dumps(idx, indent=2) + "\n")

            vp = root / "Videos" / meta["archive_filename"]
            self.assertEqual(validate_metadata_schema(meta, vp), [])

            # Patch probe_video_info to accept synthetic test bytes
            import creatoros.sandbox_publisher as sp
            orig_probe = sp.probe_video_info
            sp.probe_video_info = lambda _p: {"ok": True, "corrupted": False}
            try:
                dry = sync_experiment_to_drive(eid, archive_dir=root, drive_client=client, dry_run=True)
                self.assertTrue(dry["dry_run"])
                self.assertFalse(dry["synced"])
                self.assertFalse(any("mutate" in c for c in fake.calls))

                live = sync_experiment_to_drive(eid, archive_dir=root, drive_client=client, dry_run=False)
                self.assertTrue(live["synced"])
                self.assertEqual(live["lifecycle_state"], "SYNCED")
                upload_calls = [c for c in fake.calls if c[:3] == ["gdrive", "mutate", "upload"]]
                self.assertEqual(len(upload_calls), 2)
                # Metadata MUST be uploaded BEFORE video!
                self.assertTrue(upload_calls[0][3].endswith(f"{eid}.json"))
                self.assertTrue(upload_calls[1][3].endswith(".mp4"))
                self.assertTrue((root / "Reports" / f"{eid}_transfer.json").is_file())

                # Re-running refuses duplicate remote upload
                dup = sync_experiment_to_drive(eid, archive_dir=root, drive_client=client, dry_run=False)
                self.assertFalse(dup["synced"])
                self.assertIn("remote_experiment_id_already_exists", dup["reasons"])
            finally:
                sp.probe_video_info = orig_probe

    def test_excludes_still_frame_alibi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _fake_mp4(Path(td) / "still-frame-alibi-001" / "final.mp4", b"sfa")
            res = publish_experiment(
                src,
                experiment_name="SFA",
                result="Passed",
                tag_secondary="Audio",
                objective="O",
                method="M",
                result_summary="R",
                known_limitations="None",
                model_and_version="M",
                rendering_method="R",
                license_status="COMMERCIAL_SAFE",
                visual_assessment="Ok",
                archive_dir=Path(td) / "Render Sandbox",
                dry_run=True,
            )
            self.assertEqual(res["status"], "excluded_brand")


if __name__ == "__main__":
    unittest.main(verbosity=2)

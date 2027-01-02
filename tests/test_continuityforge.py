"""Unit tests for ContinuityForge reusable modules (`tests/test_continuityforge.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from experiments.continuityforge.adapters import FastMetalQADAdapter, list_adapters
from experiments.continuityforge.color_match import compute_continuity_metrics, match_color_lab
from experiments.continuityforge.normalize import compute_reframe_window
from experiments.continuityforge.voice_continuity import verify_voice_continuity


class TestContinuityForge(unittest.TestCase):
    def test_lab_color_match_reduces_delta_e(self) -> None:
        ref = np.full((320, 180, 3), (40, 80, 190), dtype=np.uint8)   # warm dusk
        src = np.full((320, 180, 3), (180, 90, 45), dtype=np.uint8)   # cool blue
        before = compute_continuity_metrics(ref, src)
        matched = match_color_lab(src, ref, strength=0.90)
        after = compute_continuity_metrics(ref, matched)
        self.assertLess(after["lab_mean_delta_e"], before["lab_mean_delta_e"] * 0.25)

    def test_vertical_reframe_tracks_saliency_side(self) -> None:
        img = np.full((1080, 1920, 3), (24, 28, 42), dtype=np.uint8)  # dark warm slate bg (tests Y>=65 skin floor!)
        cv2.rectangle(img, (0, 820), (1920, 1080), (42, 46, 62), -1)  # full-width horizon line
        cv2.circle(img, (1380, 420), 68, (150, 185, 228), -1)
        cv2.rectangle(img, (1320, 495), (1440, 820), (110, 160, 235), -1)  # salient subject on RIGHT (x=1380)
        x0, y0, x1, y1 = compute_reframe_window(img, 9.0 / 16.0)
        self.assertEqual(y1 - y0, 1080)
        self.assertLess(abs((x0 + x1) * 0.5 - 1380.0), 80.0)

    def test_fastmetal_adapter_honestly_flags_t2v_and_approval_hold(self) -> None:
        ad = FastMetalQADAdapter()
        self.assertFalse(ad.capability.supports_i2v)
        self.assertEqual(ad.capability.status, "HOLD_AWAITING_APPROVAL")
        self.assertGreater(ad.capability.requires_download_gb, 10.0)
        with self.assertRaises(RuntimeError):
            ad.generate_clip("test")
        ids = {a["adapter_id"] for a in list_adapters()}
        self.assertIn("manual_import", ids)
        self.assertIn("flux2_klein_4b_edit", ids)
        self.assertIn("procedural_parallax", ids)

    def test_voice_continuity_detects_drift(self) -> None:
        ok = verify_voice_continuity([
            {"character_id": "kavi_hi", "voice_id": "hm_omega", "clip": "c1"},
            {"character_id": "kavi_hi", "voice_id": "hm_omega", "clip": "c2"},
        ])
        bad = verify_voice_continuity([
            {"character_id": "kavi_hi", "voice_id": "hm_omega", "clip": "c1"},
            {"character_id": "kavi_hi", "voice_id": "hm_psi", "clip": "c2"},
        ])
        self.assertTrue(ok["ok"])
        self.assertFalse(bad["ok"])
        self.assertEqual(len(bad["drift_events"]), 1)


if __name__ == "__main__":
    unittest.main()

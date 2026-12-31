"""Unit tests for creatoros.sandbox_narrator."""

from __future__ import annotations

import unittest

from creatoros.sandbox_narrator import build_experiment_narration_script, classify_rs_destination


class SandboxNarratorTests(unittest.TestCase):
    def test_script_includes_test_tools_result_and_limits(self) -> None:
        text = build_experiment_narration_script(
            experiment_id="RS-0031",
            experiment_name="IK vs FK Check",
            what_we_tested="whether 2-bone IK stops foot sliding",
            with_what="our 17-bone Python rig on Apple M4",
            what_we_got="foot sliding dropped 27x to 0.43 pixels per frame",
            limitations="single-view torso artwork",
        )
        self.assertIn("RS-0031", text)
        self.assertIn("What we tested:", text)
        self.assertIn("Using our 17-bone Python rig on Apple M4.", text)
        self.assertIn("What we got:", text)
        self.assertIn("Main limitation:", text)

    def test_classify_routes_short_and_duplicates_to_non_publishable(self) -> None:
        dest, reasons = classify_rs_destination(4.1)
        self.assertEqual(dest, "Non_Publishable")
        self.assertTrue(any("too_short" in r for r in reasons))

        dest2, reasons2 = classify_rs_destination(15.0, is_duplicate_variant=True)
        self.assertEqual(dest2, "Non_Publishable")
        self.assertIn("redundant_variant", reasons2)

        dest3, reasons3 = classify_rs_destination(12.0, qa_passed=True, license_cleared=True)
        self.assertEqual(dest3, "RS")
        self.assertEqual(reasons3, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

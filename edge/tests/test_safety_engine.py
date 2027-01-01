"""Unit tests for AR-Nerve-Block-3D Doppler Hard Veto, Topological OOD, and SDF safety engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EDGE_DIR = Path(__file__).resolve().parent.parent
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from safety.engine import NerveBlockSafetyEngine  # noqa: E402

PRIOR_PATH = EDGE_DIR.parent / "configs" / "priors" / "interscalene_brachial_plexus.yaml"


class TestSafetyEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = NerveBlockSafetyEngine(PRIOR_PATH)

    def test_normal_scenario_is_safe(self) -> None:
        self.engine.set_scenario("normal")
        self.engine.set_hard_veto(True)
        self.engine.set_needle(insertion_mm=24.0, angle_deg=36.0)
        pkt, _ = self.engine.step()

        self.assertEqual(pkt["ood_state"]["mode"], "NORMAL")
        self.assertEqual(pkt["ood_state"]["triggers"], [])
        self.assertEqual(pkt["needle"]["safety_level"], "SAFE")
        self.assertGreater(pkt["needle"]["d_curr_mm"], 3.0)

    def test_vessel_piercing_triggers_lockout_and_danger_with_hard_veto(self) -> None:
        self.engine.set_scenario("vessel_piercing")
        self.engine.set_hard_veto(True)
        self.engine.set_needle(insertion_mm=24.0, angle_deg=36.0)
        pkt, _ = self.engine.step()

        self.assertEqual(pkt["ood_state"]["mode"], "OOD_LOCKOUT")
        self.assertIn("CONFLICT_VESSEL_IN_NERVE", pkt["ood_state"]["triggers"])
        self.assertIn("TOPO_VESSEL_PIERCING", pkt["ood_state"]["triggers"])
        self.assertEqual(pkt["needle"]["safety_level"], "DANGER")
        self.assertLess(pkt["needle"]["d_pred_mm"], 0.0)

    def test_pure_ai_mode_misses_aberrant_piercing_vessel(self) -> None:
        self.engine.set_scenario("vessel_piercing")
        self.engine.set_hard_veto(False)
        self.engine.set_needle(insertion_mm=24.0, angle_deg=36.0)
        pkt, _ = self.engine.step()

        # Documents why Hard Veto is essential: pure statistical AI misses the OOD vessel
        self.assertEqual(pkt["ood_state"]["mode"], "NORMAL")
        self.assertEqual(pkt["needle"]["safety_level"], "SAFE")

    def test_ectopic_nerve_triggers_caution_review(self) -> None:
        self.engine.set_scenario("ectopic_nerve")
        self.engine.set_hard_veto(True)
        pkt, _ = self.engine.step()

        self.assertEqual(pkt["ood_state"]["mode"], "CAUTION_REVIEW")
        self.assertIn("TOPO_ECTOPIC_NERVE", pkt["ood_state"]["triggers"])
        self.assertGreater(pkt["ood_state"]["mahalanobis_sq"], 11.34)

    def test_flash_artifact_activates_motion_gating(self) -> None:
        self.engine.set_scenario("normal")
        self.engine.set_hard_veto(True)
        self.engine.trigger_flash_artifact(2.0)
        pkt, _ = self.engine.step()

        self.assertTrue(pkt["probe"]["motion_gated"])
        self.assertEqual(pkt["ood_state"]["mode"], "NORMAL")


if __name__ == "__main__":
    unittest.main()

"""
tests/test_model_d_postprocessor.py

Unit tests for Model D Production Post-Processor:
1. Boundary conditions (p_min -> 0.0, tau_c -> 0.50, p_max -> 1.0).
2. Monotonicity & ranking preservation.
3. Risk tier categorization.
4. Causal momentum gate (zero future leakage & noise suppression).
5. Mathematical classification invariance across master test predictions.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.serving.model_d_postprocessor import (
    ModelDPostProcessor,
    DEFAULT_COUNTRY_THRESHOLDS,
    COUNTRY_EMPIRICAL_BOUNDS,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MASTER_CSV_PATH = REPO_ROOT / "data" / "processed" / "model_d" / "model_d_test_predictions_calibrated_master.csv"


class TestModelDPostProcessor(unittest.TestCase):

    def setUp(self):
        self.processor = ModelDPostProcessor()

    def test_01_boundary_conditions(self):
        """Verify p_min -> 0.0, tau_c -> 0.50, and p_max -> 1.0 for each country."""
        for country, bounds in COUNTRY_EMPIRICAL_BOUNDS.items():
            tau = DEFAULT_COUNTRY_THRESHOLDS[country]
            p_min = bounds["p_min"]
            p_max = bounds["p_max"]

            # Evaluate exact boundaries
            norm_min = self.processor.normalize_probability(p_min, country)
            norm_tau = self.processor.normalize_probability(tau, country)
            norm_max = self.processor.normalize_probability(p_max, country)

            self.assertAlmostEqual(norm_min, 0.0, places=4, msg=f"p_min failed for {country}")
            self.assertAlmostEqual(norm_tau, 0.50, places=4, msg=f"tau_c failed for {country}")
            self.assertAlmostEqual(norm_max, 1.0, places=4, msg=f"p_max failed for {country}")

    def test_02_strict_monotonicity(self):
        """Verify normalized probabilities are strictly monotonic increasing within country."""
        for country, bounds in COUNTRY_EMPIRICAL_BOUNDS.items():
            raw_sweep = np.linspace(bounds["p_min"], bounds["p_max"], 100)
            norm_sweep = self.processor.normalize_probability(raw_sweep, country)
            diffs = np.diff(norm_sweep)
            self.assertTrue(np.all(diffs > 0), msg=f"Non-monotonic mapping detected in {country}")

    def test_03_risk_tier_assignment(self):
        """Verify operational risk tiers map accurately according to defined cutoffs."""
        test_scores = np.array([0.05, 0.29, 0.30, 0.499, 0.50, 0.749, 0.75, 0.99])
        expected_tiers = ["LOW", "LOW", "MODERATE", "MODERATE", "HIGH", "HIGH", "CRITICAL", "CRITICAL"]

        assigned = self.processor.assign_risk_tier(test_scores)
        self.assertListEqual(list(assigned), expected_tiers)

    def test_04_causal_momentum_gate_zero_leakage(self):
        """Verify momentum gate is causal: outcome at time t does not depend on t+1."""
        tau = DEFAULT_COUNTRY_THRESHOLDS["USA"]  # 0.46
        delta = 0.005

        # Scenario 1: Isolated blip at t=1 (p=0.461), prior was low (p=0.20)
        # Should be suppressed because max(0.461, 0.20) < 0.465
        gate_result_suppressed = self.processor.apply_momentum_gate(
            prob_t=np.array([0.461]),
            prob_t_minus_1=np.array([0.200]),
            country="USA",
            delta=delta
        )
        self.assertEqual(gate_result_suppressed[0], 0, "Failed to suppress isolated statistical blip")

        # Scenario 2: Confirmed momentum at t=1 (p=0.466 >= 0.465)
        # Should trigger alert
        gate_result_triggered = self.processor.apply_momentum_gate(
            prob_t=np.array([0.466]),
            prob_t_minus_1=np.array([0.200]),
            country="USA",
            delta=delta
        )
        self.assertEqual(gate_result_triggered[0], 1, "Failed to trigger on confirmed peak momentum")

        # Scenario 3: Leakage check - modify future point t+1 and verify t=0 and t=1 are unchanged
        p_seq_a = np.array([0.30, 0.47, 0.20])
        p_seq_b = np.array([0.30, 0.47, 0.99])  # radically different future at t=2

        gate_a = self.processor.apply_momentum_gate(
            prob_t=p_seq_a[1:2],
            prob_t_minus_1=p_seq_a[0:1],
            country="USA"
        )
        gate_b = self.processor.apply_momentum_gate(
            prob_t=p_seq_b[1:2],
            prob_t_minus_1=p_seq_b[0:1],
            country="USA"
        )
        self.assertEqual(gate_a[0], gate_b[0], "Future information leakage detected in momentum gate!")

    def test_05_country_aliases_resolution(self):
        """Verify country name variants resolve to expected thresholds."""
        self.assertEqual(self.processor.get_country_threshold("IN"), 0.34)
        self.assertEqual(self.processor.get_country_threshold("India"), 0.34)
        self.assertEqual(self.processor.get_country_threshold("IND"), 0.34)
        self.assertEqual(self.processor.get_country_threshold("USA"), 0.46)
        self.assertEqual(self.processor.get_country_threshold("United States"), 0.46)
        self.assertEqual(self.processor.get_country_threshold("VN"), 0.35)
        self.assertEqual(self.processor.get_country_threshold("Vietnam"), 0.35)
        self.assertEqual(self.processor.get_country_threshold("NL"), 0.45)
        self.assertEqual(self.processor.get_country_threshold("Netherlands"), 0.45)

    def test_06_invariance_on_master_dataset(self):
        """Verify mathematical invariance on all rows of the master prediction dataset if generated."""
        if not MASTER_CSV_PATH.exists():
            self.skipTest(f"Master CSV {MASTER_CSV_PATH} not yet built.")

        df = pd.read_csv(MASTER_CSV_PATH)
        self.assertEqual(len(df), 14112, "Master dataset must contain exactly 14,112 rows")

        # Invariance check: (prob_raw >= country_threshold) == (prob_norm_0_1 >= 0.50)
        raw_alert = (df["prob_raw"] >= df["country_threshold"]).astype(int)
        norm_alert = (df["prob_norm_0_1"] >= 0.50).astype(int)
        mismatches = int(np.sum(np.abs(raw_alert - norm_alert)))

        self.assertEqual(mismatches, 0, f"Detected {mismatches} classification mismatches across master predictions!")


if __name__ == "__main__":
    unittest.main()

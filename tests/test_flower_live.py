"""
Runs the real Flower simulation (Ray) on the small synthetic dataset with one client
dropped in a rekey round. Slower than test_security.py, so it lives in its own file:

    python -m unittest tests.test_flower_live -v
"""

import unittest

import run_flower_sim
from accounting import COMPONENT_KEYS
from fl_simulation import FederationConfig, run_federation


class TestFlowerLive(unittest.TestCase):
    def test_dropout_in_rekey_round_recovers_and_bytes_match(self):
        logs = run_flower_sim.run_flower(
            dataset="synthetic", num_clients=3, num_rounds=8,
            drop=frozenset({(0, 6)}), output_csv=None,
        )
        self.assertEqual([r["handshakes"] for r in logs], [3, 0, 0, 0, 0, 2, 1, 0])
        self.assertEqual([r["verified"] for r in logs], [3, 3, 3, 3, 3, 2, 3, 3])
        self.assertEqual([r["failures"] for r in logs], [0, 0, 0, 0, 0, 1, 0, 0])
        for r in logs:
            messages = r["sampled"] + r["sampled"] - r["failures"]
            gap = r["serialized_bytes"] - r["ledger"].total_wire_bytes
            self.assertGreater(gap, 0)
            self.assertLessEqual(gap, 1024 * messages)

    def test_flower_matches_the_in_process_simulator(self):
        logs = run_flower_sim.run_flower(
            dataset="synthetic", num_clients=3, num_rounds=3, output_csv=None, downlink_mode="int8",
        )
        expected = run_federation(FederationConfig(
            dataset="synthetic", num_clients=3, num_rounds=3, downlink_mode="int8",
        ))
        self.assertEqual([r["accuracy"] for r in logs], expected["accuracy"])
        self.assertEqual([r["handshakes"] for r in logs], expected["handshakes"])
        # Compressed sizes depend on the last bits of floating-point training, which can differ
        # between Flower's worker processes and this one on some CPUs. The rest must be exact.
        float_dependent = {"uplink_payload_bytes", "downlink_model_bytes"}
        tolerance = expected["ledger"].total_wire_bytes // 1000
        for key in COMPONENT_KEYS:
            with self.subTest(component=key):
                self.assertAlmostEqual(
                    sum(getattr(r["ledger"], key) for r in logs), getattr(expected["ledger"], key),
                    delta=tolerance if key in float_dependent else 0,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
Runs the real Flower simulation (Ray) on the small synthetic dataset with one client
dropped in a rekey round. Slower than test_security.py, so it lives in its own file:

    python -m unittest tests.test_flower_live -v
"""

import unittest

import run_flower_sim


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


if __name__ == "__main__":
    unittest.main(verbosity=2)

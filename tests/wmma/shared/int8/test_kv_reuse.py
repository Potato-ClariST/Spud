"""CPU checks of the replay contract. No engine, HIP context or GPU."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.int8 import kv_reuse as replay


class ReplayTest(unittest.TestCase):
    def test_to_bf16(self):
        raw = np.array([0, 0x80000000, 0x3f807fff, 0x3f808000, 0x3f818000,
                        0x3f808001, 0xbf808000, 0xbf818000], "<u4")
        self.assertEqual(replay.to_bf16(raw.view("<f4")).tolist(),
                         [0, 0x8000, 0x3f80, 0x3f80, 0x3f82, 0x3f81, 0xbf80, 0xbf82])
        for bits in (0x7f7fffff, 0xff7fffff, 0x7f800000, 0x7fc00000):
            with self.assertRaises(ValueError):
                replay.to_bf16(np.array([bits], "<u4").view("<f4"))

    def test_ring(self):
        for pos, n in ((0, 128), (65517, 128), (65517, 19), (65517, 9), (1048576 - 128, 128)):
            ring = np.full(replay.RING, 0xffffffff, "<u4")
            expected = np.arange(n * 512, dtype="<f4").view("<u4").reshape(n, 2, 256)
            slots = (pos + np.arange(n)) % 2048
            ring[slots] = expected
            self.assertTrue(np.array_equal(replay.read_ring(ring, n, pos), expected))
            ring[(pos - 1) % 2048, 0, 0] = 123
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                replay.read_ring(ring, n, pos)
            ring[(pos - 1) % 2048, 0, 0] = 0xffffffff
            ring[slots[-1], 1, -1] = 0xffffffff
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                replay.read_ring(ring, n, pos)

    def test_order(self):
        layers = [([f"k{i}", f"v{i}"], f"pair{i}", [f"rope{i}", f"write{i}"]) for i in range(5)]
        for arm, count in (("stock", 25), ("reuse", 21), ("pair", 20), ("both", 16)):
            seq = replay.schedule(arm, "pack", layers)
            self.assertEqual(len(seq), count)
            expected = []
            for j in range(5):
                if j == 0 or arm in ("stock", "pair"):
                    expected.append("pack")
                expected.extend([f"pair{j}"] if arm in ("pair", "both") else [f"k{j}", f"v{j}"])
                expected.extend([f"rope{j}", f"write{j}"])
            self.assertEqual(seq, expected)

    def test_pairing(self):
        orders = list(replay.lab.orders(replay.ARMS, 6))
        for arm in ("pair", "reuse", "both"):
            self.assertEqual(sum(seq.index("stock") < seq.index(arm) for seq in orders), 3)
            times = {"stock": [1, 2, 3, 4, 5, 6], arm: [0.5, 1, 1.5, 2, 2.5, 3]}
            row = replay.stats(times, arm, orders)
            self.assertEqual((row["AB_ratio"], row["BA_ratio"], row["vs_control"]), (2, 2, 2))


if __name__ == "__main__":
    unittest.main()

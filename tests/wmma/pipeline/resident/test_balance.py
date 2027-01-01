"""CPU checks of descriptor partitions and compact K32 scale indexing."""
import unittest

import numpy as np

import balance


class PairScheduling(unittest.TestCase):
    def test_partition_preserves_output_offsets(self):
        widths = np.array([33, 16, 64, 1, 17, 32, 48, 31], dtype="<u4")
        desc = np.stack((np.arange(len(widths), dtype="<u4"),
                         np.cumsum(widths, dtype="<u4")-widths, widths), axis=1)
        result, chunks = balance.partition(desc)
        self.assertEqual(chunks, ((0, 2), (2, 3), (5, 3)))
        self.assertEqual(result[:, 0].tolist(), [1, 3, 4, 5, 7, 0, 2, 6])
        self.assertTrue(np.array_equal(desc[result[:, 0]], result))
        for invalid in (0, 65):
            with self.assertRaises(ValueError):
                balance.partition(np.array([[0, 0, invalid]], dtype="<u4"))

    def test_scale_publication_and_swizzle(self):
        for panels, waves in ((1, 2), (1, 4), (2, 4), (4, 4)):
            cache = {}
            for tid in range(32*waves):
                wave, h, c = tid//32, tid//16 % 2, tid % 16
                source = wave % panels
                panel = source ^ (h if panels > 1 else 0)
                for i in range(0, 4, waves//panels):
                    for j in range(8):
                        group = 16*(i+wave//panels) + 8*h + j
                        index = group, 16*panel+c
                        self.assertNotIn(index, cache)
                        cache[index] = group, 16*source+c
            self.assertEqual(len(cache), 64*16*panels)
            for t in range(panels):
                for group in range(64):
                    for h in (0, 1):
                        stripe = 2*(t ^ ((group//8) % 2 if panels > 1 else 0)) + h
                        for e in range(8):
                            self.assertEqual(cache[group, 8*stripe+e], (group, 16*t+8*h+e))

    def test_masked_tail_writes(self):
        for count in range(1, 65):
            panels = 1 if count <= 16 else 2 if count <= 32 else 4
            writes = [16*t+8*h+e for t in range(panels) for h in (0, 1)
                      for e in range(8) if 16*t+8*h+e < count]
            self.assertEqual(writes, list(range(count)))
            for waves in (2, 4):
                rows = [16*(waves*block+wave)+c for block in range(32//waves)
                        for wave in range(waves) for c in range(16)]
                self.assertEqual(rows, list(range(512)))


if __name__ == "__main__":
    unittest.main()

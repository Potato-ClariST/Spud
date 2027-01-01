"""CPU permutation and packed scale checks, including incomplete tail groups."""
import unittest

import numpy as np


def mirrored(lengths, i, four):
    n = len(lengths)
    lo, hi = sorted((i, n-1-i))
    p = lo & ~1
    if four and n >= 2*p+4:
        indices = [p, p+1, n-2-p, n-1-p]
        network = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))
    else:
        indices = [lo, hi]
        network = ((0, 1),)
    chosen = indices.index(i)
    for a, b in network:
        if lengths[indices[a]] < lengths[indices[b]]:
            indices[a], indices[b] = indices[b], indices[a]
    return indices[chosen]


class ScheduleChecks(unittest.TestCase):
    def test_unique_descriptors_per_column(self):
        rng = np.random.default_rng(17)
        for n in (*range(1, 129), 511, 512, 513, 991, 1008, 1024):
            for widths in ([64]*n, rng.integers(1, 65, n).tolist()):
                for four in (False, True):
                    order = [mirrored(widths, i, four) for i in range(n)]
                    self.assertEqual(sorted(order), list(range(n)))
                    self.assertTrue(all(widths[order[i]] >= widths[order[n-1-i]]
                                        for i in range(n//2)))
            for x in range(8):
                order = [(i+(x%4)*(n//4)) % n for i in range(n)]
                self.assertEqual(sorted(order), list(range(n)))

    def test_compact_fp16_scale_broadcast(self):
        src = np.random.default_rng(27).standard_normal((64, 64)).astype("<f2")
        for panels in range(1, 5):
            lds = np.zeros((32, 64), dtype="<u4")
            seen = np.zeros_like(lds)
            words = src.view("<u4")
            for tid in range(128):
                wave, h, c = tid//32, tid//16 % 2, tid % 16
                if panels == 3 and wave == 3:
                    continue
                slot = (wave % panels) ^ (h if panels > 1 else 0)
                token = 16*(wave % panels) + c
                for i in range(0, 4, 4//panels):
                    group = 16*(i+wave//panels)+8*h
                    for j in range(4):
                        at = group//2+j, 16*slot+c
                        seen[at] += 1
                        lds[at] = words[token, group//2+j]
            self.assertEqual(int(seen.sum()), 32*16*panels)
            self.assertEqual(int(seen.max()), 1)
            for t in range(panels):
                for group in range(0, 64, 2):
                    slot = t ^ ((group//8) % 2 if panels > 1 else 0)
                    got = lds[group//2, 16*slot:16*(slot+1)].view("<f2").reshape(16, 2)
                    ref = src[16*t:16*(t+1), group:group+2]
                    self.assertTrue(np.array_equal(got.astype("f4"), ref.astype("f4")))


if __name__ == "__main__":
    unittest.main()

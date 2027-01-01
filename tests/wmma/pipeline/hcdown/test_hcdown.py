"""CPU-only mapping, guard and arithmetic checks for the HC down experiment."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_hcdown as hc


class MappingTests(unittest.TestCase):
    def test_control(self):
        self.assertEqual(hc.geometry(hc.REF, 768), ((5, 12), (32, 4), 32768))
        self.assertEqual(hc.geometry(hc.PACK, 512), ((2048, 1), (256, 1), 0))
        for n in (0, 1, 1024, 8192):
            with self.assertRaises(ValueError):
                hc.geometry(hc.REF, n)

    def test_coverage(self):
        for name, (r, t) in hc.TILES.items():
            for m in (2, 128, 473, 512, 523, 667, 768, 895, 1023):
                (gx, gy), block, dyn = hc.geometry("hcxd_"+name, m)
                self.assertEqual((block, dyn), ((128, 1), 0))
                self.assertTrue((gx-1)*r < 260 <= gx*r)
                self.assertTrue((gy-1)*t < m <= gy*t < m+64)
                wr = 32 if name in ("rows", "tokens", "reg", "single", "wide") else 16
                wt = 32 if name == "wide" else 16
                counted = np.zeros((r, t), dtype="i4")
                for tid in range(128):
                    i0, j0 = divmod(tid//32, t//wt)
                    for i in range(0, wr, 16):
                        a = i0*wr+i+(tid%32)//16*8
                        for j in range(0, wt, 16):
                            counted[a:a+8, j0*wt+j+tid%16] += 1
                self.assertTrue((counted == 1).all(), name)

    def test_unpack(self):
        w = np.random.default_rng(11).integers(0, 256, size=(260, 256, 34), dtype=np.uint8)
        hc.unpack_check(w)
        with self.assertRaises(ValueError):
            hc.unpack_check(w[:-1])

    def test_pipelined_addresses(self):
        for name, (r, t) in hc.PIPE.items():
            for m in (2, 473, 512, 667, 768, 895, 1023):
                (gx, gy), block, dyn = hc.geometry("hcxd_"+name, m)
                self.assertEqual((block, dyn), ((2*t, 1), 0))
                self.assertTrue((gx-1)*r < 260 <= gx*r)
                self.assertTrue((gy-1)*t < m <= gy*t)
                counted = np.zeros((r, t), dtype="i4")
                for tid in range(2*t):
                    col = tid//32*16+tid%16
                    for i in range(0, r, 16):
                        a = i+(tid%32)//16*8
                        counted[a:a+8, col] += 1
                    xoff = min((gy-1)*t+col, m-1)
                    self.assertTrue(0 <= xoff < m)
                self.assertTrue((counted == 1).all(), name)

    def test_swap(self):
        # Two adjacent lanes, one 16-byte half from each. The WMMA fragment
        # needs eight codes from each half, selected by lane 0/16.
        slots = np.arange(32).reshape(2, 2, 8)
        peer = slots[1, 0], slots[0, 1]
        for hi in (0, 1):
            b0 = peer[hi] if hi else slots[hi, 0]
            b1 = slots[hi, 1] if hi else peer[hi]
            np.testing.assert_array_equal(b0, np.arange(8)+hi*8)
            np.testing.assert_array_equal(b1, np.arange(8)+16+hi*8)

    def test_signed_d4_and_pitch(self):
        w = np.full((260, 256, 34), 255, dtype="u1")
        w[:, :, :2].view("<f2")[:] = -.5
        q = np.full((64, 67, 144), 165, dtype="u1")
        q[:, :3, :16].view("<f4")[:] = [1., .5, .25, .25]
        q[:, :3, 16:] = 255
        q[:, 1, :16].view("<f4")[:] = 0
        q[:, 2, 16:] = 1
        hc.check_pack(q, 3)
        _, got = hc.cpu_samples(w, q, 3)
        self.assertTrue((got.view("f4") == np.array([[-2048.], [0.], [2048.]])).all())
        q[0, 4, 9] = 0
        with self.assertRaises(ValueError):
            hc.check_pack(q, 3)

    def test_rounds(self):
        arms = (hc.REF, *hc.TILES)
        seq = list(hc.orders(arms, 6))
        for a, b in zip(seq[::2], seq[1::2], strict=True):
            self.assertEqual(a[::-1], b)
        for name in hc.TILES:
            self.assertEqual(sum(s.index(hc.REF) < s.index(name) for s in seq), 3)

    def test_guarded_output(self):
        ref = np.array([0., 1.], dtype="f4").view("u4")
        hc.check_output(ref, ref)
        for value in (0x80000000, 0xffffffff, 0x7f800000):
            test = ref.copy()
            test[0] = value
            with self.assertRaises(ValueError):
                hc.check_output(test, ref)


if __name__ == "__main__":
    unittest.main()

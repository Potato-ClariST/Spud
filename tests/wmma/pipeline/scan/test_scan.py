"""CPU-only geometry, byte comparison and scheduling tests for the isolated scan replay."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

# Keep the trial driver distinct from tests/wmma/bench.py.
spec = importlib.util.spec_from_file_location("scan_bench", Path(__file__).with_name("bench.py"))
b = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = b
spec.loader.exec_module(b)


class ScanTests(unittest.TestCase):
    def test_plan_and_selection(self):
        cases = b.cases(["conv", "scan"], "137:131071,4096,8192:65536")
        self.assertEqual(len(cases), len({c.name for c in cases}))
        self.assertEqual(sum(not c.probe for c in cases), 6)
        self.assertEqual(b.select(["conv"], "pair,vec"), {"conv": ["convx_pair", "convx_vec"]})
        self.assertEqual(b.select(["conv", "scan"], "gdnx_wave"), {"scan": ["gdnx_wave"]})
        for spec in ("15", "8193", "16:262129", "32:0,32", "-1"):
            with self.assertRaises(ValueError):
                b.cases(["scan"], spec)
        for spec in ("gdnx_wave,gdnx_wave", "wave", "gdnx_wave,"):
            with self.assertRaises(ValueError):
                b.select(["conv", "scan"], spec)

    def test_inputs_and_ring_wrap(self):
        for t, pos in [(1, 8), (2, 4), (3, 1), (32, 0), (33, 17)]:
            data = b.inputs(b.Case("conv", t, pos), 7)
            self.assertEqual(data["qkv"].strides, (4*12288, 4))
            ring = data["ring"].copy()
            for i in range(t):
                ring[(pos+i) % 3] = data["qkv"][i, :8192]
            self.assertEqual(b.digest(ring), b.digest(b.ring_after(data, pos)))
            if t >= 16:
                scan = b.inputs(b.Case("scan", t, pos), 7)
                self.assertEqual(scan["state"].shape, (32, 128, 128))
                for name in data:
                    self.assertEqual(b.digest(data[name]), b.digest(scan[name]))

    def test_last_three_run_owners(self):
        # Mirror conv.hpp publication predicates for every supported length.
        n = np.arange(1, 8193)[:, None]
        length = (n+31)//32
        w = np.arange(33)[None, :]
        for stagger in (False, True):
            bounds = length*w + np.where(stagger & (length >= 8), w & 7, 0)
            self.assertTrue((np.diff(bounds, axis=1) >= 1).all())
            self.assertTrue((bounds[:, -1] >= n[:, 0]).all())
            t0, t1 = bounds[:, :-1], np.minimum(bounds[:, 1:], n)
            counts = np.zeros((len(n), 3), dtype=int)
            for k in range(3):
                row, run = np.nonzero((t1 > t0 + k) & (t1 + 2 >= n + k))
                distance = n[row, 0] - t1[row, run] + k
                np.add.at(counts, (row, distance), 1)
            np.testing.assert_array_equal(counts, n > np.arange(3))

    def test_contiguous_channel_reduction(self):
        rng = np.random.default_rng(113)
        z = rng.standard_normal((2048, 128), dtype=np.float32)
        z *= np.exp2(rng.integers(-12, 13, size=z.shape))
        lane = np.arange(32)
        ref = np.square(z).reshape(-1, 4, 32)
        for distance in (16, 8, 4, 2, 1):
            ref += ref[:, :, lane ^ distance]
        totals = (ref[:, 0] + ref[:, 2]) + (ref[:, 1] + ref[:, 3])
        shifted = np.square(z).reshape(-1, 32, 4)
        for distance in (4, 2, 1):
            shifted += shifted[:, lane ^ distance, :]
        actual = (shifted[:, :, 0] + shifted[:, :, 2]) + (shifted[:, :, 1] + shifted[:, :, 3])
        for distance in (16, 8):
            actual += actual[:, lane ^ distance]
        np.testing.assert_array_equal(totals.view("u4"), actual.view("u4"))

    def test_paired_half_write(self):
        words = np.random.default_rng(97).integers(0, 2**32, (32, 4), dtype=np.uint32)
        peers = words[np.arange(32) ^ 16]
        low = (words[:16] & 0xffff) | (peers[:16] << 16)
        high = (words[16:] & 0xffff0000) | (peers[16:] >> 16)
        combined = np.stack((low, high), axis=2).reshape(16, 8).view("u2").reshape(16, 8, 2)
        source = words.view("u2").reshape(2, 16, 8)
        np.testing.assert_array_equal(combined, source.transpose(1, 2, 0))

    def test_padded_lds_transpose(self):
        # Every 8-half WMMA slice reads its own feature and eight distinct tokens.
        lds = np.full(128*17, -1)
        for tid in range(256):
            sr, st = (tid % 16)*8, tid//16
            for i in range(8):
                index = (sr+i)*16 + sr + st
                self.assertEqual(lds[index], -1)
                lds[index] = (sr+i)*16 + st
        for feature in range(128):
            for half in (0, 8):
                offset = feature*16 + (feature & ~7) + half
                self.assertEqual(offset % 8, 0)
                np.testing.assert_array_equal(lds[offset:offset+8], feature*16+half+np.arange(8))

    def test_exact_comparison(self):
        for dtype in (np.float16, np.float32):
            expected = np.array([[0., -0., 1.]], dtype=dtype)
            actual = expected.copy()
            self.assertEqual(b.compare("out", actual, expected)["out_different"], 0)
            actual[0, 1] = 0
            actual[0, 2] = np.nan
            r = b.compare("out", actual, expected)
            self.assertEqual((r["out_different"], r["out_nonfinite"], r["out_first"]), (2, 1, "(0, 1)"))

    def test_independent_pairs(self):
        labels = ["one", "two", "three"]
        pairs = []
        for pair, name, order in b.schedule(labels, 6):
            pairs.append(dict(pair=pair, variant=name, order=order, a_us=pair, b_us=1, delta_us=1-pair,
                              speedup=pair, speedup_pct=(pair-1)*100, a_host_us=pair+1, b_host_us=2))
        self.assertEqual(len(pairs), 18)
        rows = b.summarize(pairs, 6)
        self.assertEqual([r["variant"] for r in rows], labels)
        for row in rows:
            self.assertEqual((row["n"], row["speedup_pct"], row["AB_pct"], row["BA_pct"]), (6, 250, 200, 300))
        with self.assertRaises(ValueError):
            b.summarize(pairs[:-1], 6)


if __name__ == "__main__":
    unittest.main()

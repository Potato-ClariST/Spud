"""CPU-only layout, tail coverage and reference checks."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("half_bench", Path(__file__).with_name("bench.py"))
b = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = b
spec.loader.exec_module(b)


def indices(case, fold, narrow):
    # Enumerate wave addresses independently of the HIP compiler.
    waves = np.arange(case.grid[0]*8, dtype=np.int64)[:, None]
    element = np.arange(256)[None, :]
    if narrow:
        element = (element//4 % 2)*128 + element//8*4 + element % 4
    width, per = 256//fold, case.k//256
    full = waves < case.t//fold*fold*per
    row = np.where(full, waves//(per*fold)*fold + element//width, waves//per)
    col = np.where(full, waves%(per*fold)*width + element%width, waves%per*256 + np.arange(256))
    valid = np.broadcast_to(row < case.t, col.shape)
    row, col = np.broadcast_to(row, col.shape)[valid], col[valid]
    src = row*case.pitch + col
    dst = (col//case.span * case.t + row)*case.span + col%case.span
    return src, dst


class HalfTests(unittest.TestCase):
    def test_negative_event_is_diagnostic(self):
        for event in (-37.5218764, 0., 14., float("nan")):
            r = b.timing({"host_us": 13.33125, "event_us": event})
            self.assertFalse(r["event_valid"])
            self.assertEqual(r["host_us"], 13.33125)
            if np.isfinite(event):
                self.assertEqual(r["event_us"], event)
        self.assertTrue(b.timing({"host_us": 13., "event_us": 9.})["event_valid"])
        with self.assertRaises(ValueError):
            b.timing({"host_us": 0., "event_us": 9.})

    def test_geometry(self):
        self.assertEqual(b.Case("pack", 1024, 4096).grid, (2048, 1))
        self.assertEqual(b.Case("pairs", 473, 2048).grid, (473, 1))
        self.assertEqual(b.Case("norm", 1024, 6656).grid, (1024, 1))
        for k, pitch in [(255, 256), (512, 256), (256, 257)]:
            with self.assertRaises(ValueError):
                b.Case("pack", 1, k, pitch)
        for spec in ("129:256,129:256:256", "1:128", "8193:256", "129:256:259"):
            with self.assertRaises(ValueError):
                b.plan(["pack"], spec)
        plan = b.plan(list(b.BASE))
        self.assertEqual(len(plan), len({c.name for c in plan}))

    def test_tail_and_strides(self):
        for op, fold in (("pack", 4), ("pack", 16), ("pairs", 2), ("pairs", 4)):
            for t, k, pitch in [(1, 256, 260), (7, 256, 260), (17, 768, 772), (33, 2048, 2048),
                                (129, 256, 260), (17, 6656, 6660)]:
                case = b.Case(op, t, k, pitch)
                reference = np.arange(t*pitch).reshape(t, pitch)[:, :k].reshape(t, -1, case.span)
                for narrow in (False, True):
                    src, dst = indices(case, fold, narrow)
                    self.assertEqual(src.size, t*k)
                    self.assertLess(src.max(), (t-1)*pitch+k)
                    np.testing.assert_array_equal(np.bincount(dst, minlength=t*k), np.ones(t*k))
                    actual = np.full(t*k, -1)
                    actual[dst] = src
                    np.testing.assert_array_equal(actual, reference.transpose(1, 0, 2).reshape(-1))

    def test_glu_muse_geometry(self):
        self.assertEqual(b.Case("glu", 1024, 19968).grid, (9984, 1))
        with self.assertRaises(ValueError):
            b.Case("glu", 127, 19968, 19972)
        for fold in (1, 4, 16):
            case = b.Case("glu", 17, 19968)
            src, dst = indices(case, fold, True)
            reference = np.arange(case.t*case.k).reshape(case.t, -1, 16)
            actual = np.full(case.t*case.k, -1)
            actual[dst] = src
            np.testing.assert_array_equal(actual, reference.transpose(1, 0, 2).reshape(-1))

    def test_glu_finite_sentinels(self):
        for t, k in b.GLU_EDGES:
            case = b.Case("glu", t, k, probe=True)
            _, rows, _ = b.data(case, 120130)
            up = b.glu_up(case, rows, 120130)
            np.testing.assert_array_equal(up[:10], np.ones(10))
            # Both sigmoid and the tanh gate have magnitude at most one.
            limit = np.max(np.abs(rows.reshape(-1) * up / np.float32(16.)))
            self.assertEqual(limit, 65504.)

    def test_edge_input(self):
        case = b.Case("pack", 17, 2048, 2052, True)
        flat, rows, gain = b.data(case, 12)
        self.assertEqual(flat.size, (case.t-1)*case.pitch+case.k)
        self.assertTrue(np.isnan(flat[:-case.k].reshape(-1, case.pitch)[:, case.k:]).all())
        words = b.reference(case, rows, gain, np.float32(1e-6), np.float32(0.))
        self.assertEqual(words.shape, (128, 17, 16))
        self.assertEqual(words[0, 0, :10].tolist(),
                         [0, 0x8000, 0, 1, 0x8001, 0x400, 0x3c00, 0x3c02, 0x7bff, 0xfbff])

    def test_fp64_reference(self):
        # Compare a direct scalar replay of lane history and both XOR trees.
        case = b.Case("norm", 3, 6656)
        _, inputs, gain = b.data(case, 79)
        eps, bias = np.float32(1e-6), np.float32(1.)
        actual = b.normalized(inputs, gain, eps, bias)

        def wave(items):
            while len(items) > 1:
                n = len(items)//2
                items = [x+y for x, y in zip(items[:n], items[n:])]
            return items[0]

        for i, row in enumerate(inputs):
            lanes = []
            for j in range(256):
                total = 0.
                for x in row[j::256]:
                    total += float(x)*float(x)
                lanes.append(total)
            sum64 = wave([wave(lanes[w:w+32]) for w in range(0, 256, 32)])
            variance = np.float32(sum64)/np.float32(case.k) + eps
            inv = np.float32(1.)/np.float32(float(variance)**.5)
            expected = (row*inv)*(gain+bias)
            np.testing.assert_array_equal(expected.view("u4"), actual[i].view("u4"))


if __name__ == "__main__":
    unittest.main()

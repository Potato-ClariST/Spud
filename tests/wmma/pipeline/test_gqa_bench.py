"""CPU-only checks for gqa_bench. No HIP device or module is required."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

import gqa_bench as g
import gqa_capture as capture


def partials(rows):
    y = np.full((rows, 16, 264), g.SENTINEL, dtype="<u4").view("<f4")
    y[..., :257] = 0
    y[..., 257] = 1
    return y


class Cases(unittest.TestCase):
    def test_windows(self):
        cases = g.windows(None, None)
        self.assertEqual([(c.first, c.rows, c.dense) for c in cases],
                         [(1, 473, 473), (1, 2060, 2051), (1, 8192, 2051), (65537, 8192, 0)])
        self.assertEqual(g.windows([473], ["65536:2048:same"]),
                         [g.Case(0, 473), g.Case(65536, 2048, "same")])
        for spec in ("-1:128", "0:127", "0:8193", "262017:128", "0:128:x"):
            with self.assertRaises(ValueError):
                g.windows(None, [spec])
        with self.assertRaises(ValueError):
            g.windows([128], ["0:128"])

    def test_page_table(self):
        for case in g.PROBES:
            ids = g.positions(case, np.random.default_rng(42))
            self.assertEqual(ids.shape, (case.rows-case.dense, 2052))
            for i, row in enumerate(ids):
                n = case.first+case.dense+i
                pages = row[:2048].reshape(512, 4)
                self.assertTrue((pages[:, 0] % 4 == 0).all())
                self.assertTrue((np.diff(pages, axis=1) == 1).all())
                self.assertTrue((pages[1:, 0] > pages[:-1, 0]).all())
                self.assertLess(int(pages[-1, -1]), n//4*4)
                np.testing.assert_array_equal(row[2048:2048+n%4], np.arange(n//4*4, n))
                self.assertTrue((row[2048+n%4:2051] == 0).all())
            if case.policy == "same":
                self.assertTrue((ids[:, :2048] == ids[0, :2048]).all())
            if case.policy == "last":
                self.assertTrue((ids[0, :2044] == ids[1, :2044]).all())
                self.assertTrue((ids[0, 2044:2048] != ids[1, 2044:2048]).all())

    def test_q8_layout_seed(self):
        case = g.Case(2048, 131)
        q, cache, ids = g.make_inputs(case, 7)
        self.assertEqual(q.strides[0], 8192*4)
        self.assertEqual(cache.strides, (1088, 272, 34, 1))
        scales = cache[..., :2].view("<f2")
        self.assertTrue(np.isfinite(scales).all() and (scales > 0).all())
        codes = cache[..., 2:].view("i1")
        self.assertGreaterEqual(int(codes.min()), -127)
        self.assertTrue((np.abs(codes).max(axis=-1) == 127).all())
        for x, y in zip((q, cache, ids), g.make_inputs(case, 7)):
            self.assertTrue(x.flags.c_contiguous)
            self.assertTrue(np.array_equal(x, y))

    def test_mask_and_peak_oracles(self):
        for case in g.PROBES[:3]:
            q, cache, ids = g.make_inputs(case, 19)
            y = partials(case.rows)
            if case.probe == "mask":
                v = cache[:, 2, 0, :2].view("<f2")[:, 0].astype("f8") * 127
                for i in range(case.rows):
                    n = case.first+i
                    selected = v[max(0, n//4-512)*4:n]
                    y[i, :8, :256] = selected.sum()
                    y[i, 8:, :256] = -selected.sum()
                    y[i, :, 257] = len(selected)
            else:
                for i in range(case.rows):
                    # Maxima below 2^14 relative to the current peak are lazy.
                    first = 16 if q[i, 0, 0] > q[i, 0, 1] else 32
                    y[i, :, 256] = 16 if i >= first else 0
            g.oracle(case, y, ids)
            y[17, 7, 256] += 1
            with self.assertRaises(ValueError):
                g.oracle(case, y, ids)

    def test_nonfinite_scope(self):
        for case in g.PROBES[3:8]:
            _, _, ids = g.make_inputs(case, 8)
            y = partials(case.rows)
            if case.probe == "flag":
                y[[case.dense+1, case.dense+4, -1], :, 257] = np.nan
            elif case.probe == "future_inf":
                y[17:, :8, :256] = np.nan
            else:
                y[0, :8, :256] = np.nan
                if case.probe == "key_nan":
                    y[0, :8, 257] = np.nan
            g.oracle(case, y, ids)
            y[1, 8, 257] = np.nan
            with self.assertRaises(ValueError):
                g.oracle(case, y, ids)

    def test_bits_and_padding(self):
        ref = partials(2)
        ref[1, 1, 1] = np.nan
        y = ref.copy()
        self.assertTrue(g.compare(y, ref)["ok"])
        y[0, 0, 0] = -0.
        y.view("<u4")[1, 1, 1] ^= 1
        self.assertEqual(g.compare(y, ref)["different"], 2)
        y.view("<u4")[0, 1, 0] = g.SENTINEL
        y[0, 0, 258] = 0
        result = g.compare(y, ref)
        self.assertFalse(result["ok"])
        self.assertEqual((result["padding_changed"], result["unwritten"]), (1, 1))

    def test_capture_page_geometry(self):
        for case, pairs, shared in ((g.Case(4094, 129, "same"), 64, 64),
                                    (g.Case(4095, 128, "last"), 64, 0),
                                    (g.Case(2050, 129, "same"), 63, 63),
                                    (g.Case(0, 129), 0, 0)):
            ids = g.positions(case, np.random.default_rng(7))
            for r, row in enumerate(ids):
                n = case.first+case.dense+r
                row[2048+n%4:2051] = 0xFFFFFFFF  # stale entries must be ignored
            info = capture.page_stats(case, ids)
            self.assertEqual((info["sparse_pairs"], info["shared_pairs"]), (pairs, shared))
        case = g.Case(4094, 129, "same")
        for col in (0, 5, 2044, 2050, 2051):
            ids = g.positions(case, np.random.default_rng(7))
            ids[0, col] = 0xFFFFFFFF
            with self.assertRaises(ValueError):
                capture.page_stats(case, ids)

    def test_capture_uses_raw_only_for_named_window(self):
        case = capture.Capture(4094, 129, "captured")
        arrays = g.make_inputs(g.Case(4094, 129), 42)
        original = g.make_inputs

        def check(argv):
            self.assertEqual(g.windows(None, None), [case])
            self.assertIs(g.make_inputs(case, 7), arrays)
            self.assertIsNot(g.make_inputs(g.PROBES[0], 7), arrays)
            raise RuntimeError("simulated failure")

        with patch.object(g, "main", check), self.assertRaises(RuntimeError):
            capture.replay(case, arrays, [])
        self.assertIs(g.make_inputs, original)
        self.assertEqual(len(g.windows(None, None)), 4)


class MockDevice:
    """Fixed elapsed times distinguish old and newly linked controls."""
    module = "new"
    guards = 0

    @staticmethod
    def upload(a):
        return a.copy()

    @staticmethod
    def buf(size):
        return np.empty(size, np.uint8)

    @staticmethod
    def call(name, dst, value, size):
        assert name == "hipMemset" and dst.size == size.value
        dst.fill(value)

    def kernel(self, name, grid, threads, q, cache, ids, first, dense, dst):
        assert grid == (2, len(q)) and threads == 32 and first == 1 and dense == len(q)
        module = self.module

        def job():
            y = dst.view("<f4").reshape(len(q), 16, 264)
            y[..., :257] = 0
            y[..., 257] = 1
            if name == "gqax_fail":
                y[0, 0, 2] = -0.
            return 12 if module == "old" else 10 if name == g.FAST else 8

        job.name = name
        job.blocks_per_cu = 3
        return job

    @staticmethod
    def elapsed(jobs, count):
        us = jobs[0]()
        return dict(event_us=us, host_us=us+1)

    def check(self):
        self.guards += 1

    @staticmethod
    def download(p, shape, dtype=np.float32):
        return p.view(dtype).reshape(shape).copy()

    def clear(self):
        pass


class Trials(unittest.TestCase):
    def test_variants(self):
        names = [g.FAST, "gqax_pair", "gqax_pages"]
        self.assertEqual(g.symbols(names, ["pages", "gqax_pair"]), names[1:][::-1])
        for requested in (["pair", "gqax_pair"], ["missing"]):
            with self.assertRaises(ValueError):
                g.symbols(names, requested)

    def test_pairs_and_exclusions(self):
        records = {k: dict(kernel=g.FAST if k in ("control", "linked_fast") else k,
                           module_sha256="old" if k == "control" else "new")
                   for k in ("control", "linked_fast", "gqax_pair", "gqax_fail")}
        for rounds in (0, 1, 6):
            rows, failed, pairs = [], set(), []
            gpu = MockDevice()
            with contextlib.redirect_stdout(io.StringIO()):
                g.run_case(gpu, records, "old", g.Case(0, 128), 1, rounds, 1, failed, pairs, rows.append)
            self.assertEqual(gpu.guards, len(rows))
            self.assertEqual(failed, {"gqax_fail"})
            self.assertEqual(gpu.module, "new")
            self.assertEqual(len(pairs), 2*rounds)
            self.assertEqual(sum(r["phase"] == "check" for r in rows), 4)
            self.assertEqual(sum(r["phase"] == "warmup" for r in rows), 3 if rounds else 0)
            timed = [x for x in rows if x["phase"] == "time"]
            for i, p in enumerate(pairs):
                a, b = timed[2*i:2*i+2]
                self.assertEqual(a["arm"]+b["arm"], p["order"])
                self.assertEqual((a["position"], b["position"]), (0, 1))
                self.assertEqual(p["order"], "AB" if p["pair"]%2 else "BA")
                self.assertNotIn("gqax_fail", (a["variant"], b["variant"]))
            if rounds:
                summary = g.summarize(pairs, rounds)
                self.assertEqual([r["speedup"] for r in summary], [1.2, 1.5])
                self.assertEqual([r["n"] for r in summary], [rounds, rounds])
                self.assertEqual(summary[0]["screen"], rounds == 1)
            if rounds == 6:
                with self.assertRaises(ValueError):
                    g.summarize(pairs[:-1], rounds)


if __name__ == "__main__":
    unittest.main()

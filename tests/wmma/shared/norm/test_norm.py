"""CPU ownership and rounding checks. No HIP device is needed."""
import importlib.util
from io import StringIO
import json
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("shared_norm_driver", Path(__file__).with_name("bench.py"))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def exchange(x):
    lanes = np.arange(32)
    for bit in (1, 2, 4):
        high = (lanes & (4*bit)) != 0
        for i in range(8):
            if i & bit:
                continue
            a, b = x[:, i].copy(), x[:, i+bit].copy()
            remote = np.where(high, a, b)[lanes ^ (4*bit)]
            x[:, i] = np.where(high, remote, a)
            x[:, i+bit] = np.where(high, b, remote)
    return x


def butterfly(v, shifts):
    for shift in shifts:
        v = v + v[..., np.arange(32) ^ shift]
    return v


def load_local(name):
    driver.load_harness()
    spec = importlib.util.spec_from_file_location(name+"_test", Path(__file__).with_name(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NormTests(unittest.TestCase):
    def test_s2_sources(self):
        s2 = load_local("s2")
        root = Path(__file__).resolve().parents[4]/"crates/spud"
        files = dict(s2.sources(root))
        self.assertEqual(set(files), set(s2.SOURCES))
        self.assertIn(b"SHARED_NORM(normx_tile_io, true, StreamBoth, true)", files["norm.hip"])
        self.assertNotIn(b"normx_mix_dual", files["norm.hip"])

    def test_transpose_and_packing(self):
        lane = np.arange(32)
        visit = []
        for wave in range(8):
            col = wave*32+(lane//4)*256+(lane%4)*8
            old_lane = wave*32+(lane%4)*8+lane//4
            self.assertTrue(np.all(col % 32 == lane % 4 * 8))
            view = col[:, None]+np.arange(8)
            visit.extend(view.ravel())
            np.testing.assert_array_equal(exchange(view), old_lane[:, None]+256*np.arange(8))
        self.assertEqual(sorted(visit), list(range(2048)))

    def test_tree(self):
        rng = np.random.default_rng(27055)
        lane = np.arange(32)
        for _ in range(64):
            partial = np.exp2(rng.uniform(-80, 80, (8, 32))).astype("<f4")
            old, new = [], []
            for v in partial:
                old.append(butterfly(v, (16, 8, 4, 2, 1))[0])
                new.append(butterfly(v[(lane%4)*8+lane//4], (2, 1, 16, 8, 4))[0])
            expected = butterfly(np.pad(old, (0, 24)), (16, 8, 4, 2, 1))
            got = butterfly(np.tile(new, 4), (4, 2, 1))
            np.testing.assert_array_equal(expected.view("<u4"), got.view("<u4"))

    def test_ownership(self):
        trial = driver.load_harness()
        for n in (2, 127, 129, 473, 512, 524, 768, 895, 1023):
            for name in driver.VARIANTS:
                blocks, rows = trial.grid(name, n)
                group = driver.GROUPS.get(name, 1)
                self.assertEqual((blocks*group, rows), (4*n, 1))
                b = np.arange(blocks)*group
                np.testing.assert_array_equal(b//4, (b+group-1)//4)
            self.assertEqual(trial.grid(trial.CODE, n), (n, 1))
            b = np.arange(4*n)
            col = np.arange(0, 2048, 128)
            groups = (b[:, None] % 4)*16 + col//128
            addresses = groups*(n+64) + b[:, None]//4
            self.assertEqual(np.unique(addresses).size, 64*n)
            self.assertTrue(np.all(addresses % (n+64) < n))

    def test_round_to_even(self):
        ties = np.arange(-127, 127, dtype="<f4") + np.float32(.5)
        random = np.random.default_rng(7701).uniform(-127.1, 127.1, 100000).astype("<f4")
        values = np.concatenate([ties, np.nextafter(ties, np.float32(-np.inf)),
                                 np.nextafter(ties, np.float32(np.inf)), random])
        biased = (values + np.float32(12582912)).view("<u4") & 255
        np.testing.assert_array_equal(biased, np.rint(values).astype("<i4") & 255)

    def test_weighted_reference(self):
        weighted = load_local("weighted")
        rng = np.random.default_rng(188)
        v, w = rng.standard_normal((2, 3), dtype="<f4")
        x = np.zeros((1, 3, weighted.K), dtype="<f4")
        x[0, :, 0] = v
        y = weighted.reference(x, w, np.ones(weighted.K, dtype="<f4"), np.float32(1.e-5))
        mix = (v[0]*w[0]+v[1]*w[1])+v[2]*w[2]
        self.assertEqual(int(mix.view("<u4")), 0x3fc03a60)
        variance = np.float32(float(mix)**2)/np.float32(weighted.K)+np.float32(1.e-5)
        inv = np.float32(1)/np.float32(np.sqrt(float(variance)))
        self.assertEqual(y[0, 0], mix*inv)
        self.assertFalse(y[0, 1:].any())

    def test_weighted_pair(self):
        weighted = load_local("weighted")
        rng = np.random.default_rng(422)
        k, eps = weighted.K, np.float32(1.e-5)
        w = rng.standard_normal((2, 3), dtype="<f4")
        g = rng.standard_normal((2, k), dtype="<f4")
        for n in (1, 3, 9, 129):
            x = rng.standard_normal((n*3, k), dtype="<f4")
            x[0:3, :32] = -0.
            expected = [weighted.reference(x.reshape(n, 3, k), wi, gi, eps) for wi, gi in zip(w, g)]
            # Model the two outputs sharing one set of stream loads, then
            # collapsing the eight double partials without zero padding.
            triples = [w[:, i, None, None]*x[None, i::3] for i in range(3)]
            mixed = triples[0] + triples[1] + triples[2]
            stripes = mixed.astype("<f8").reshape(2, n, 12, 8, 32)
            local = np.add.accumulate(stripes*stripes, axis=2)[:, :, -1]
            totals = butterfly(local, (16, 8, 4, 2, 1))[..., 0]
            square = butterfly(np.tile(totals, 4), (4, 2, 1))[..., 0]
            var = square.astype("<f4") / np.float32(k) + eps
            inv = np.float32(1) / np.sqrt(var.astype("<f8")).astype("<f4")
            got = (mixed*inv[..., None])*g[:, None, :]
            np.testing.assert_array_equal(got.view("<u4"), np.stack(expected).view("<u4"))

    def test_chain_trace(self):
        chain = load_local("chain")
        out = StringIO()
        print(json.dumps(dict(stage="inject", host_us=123.5)), file=chain.ChainTrace(out), flush=True)
        self.assertEqual(json.loads(out.getvalue()), dict(stage="chain", launches_per_sample=4, host_us=123.5))


if __name__ == "__main__":
    unittest.main()

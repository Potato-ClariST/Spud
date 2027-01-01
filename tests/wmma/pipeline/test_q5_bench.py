"""CPU-only tests for the Q5_K replay planner, raw comparisons and pairing."""
import io
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import q5_bench as q


class Planning(unittest.TestCase):
    def test_stock_and_trial_tail_boundaries(self):
        control, new = Path("base.co"), Path("new.co")
        groups = [("", new, ["q5x_pair", "q5x_pair_full"])]
        for t in (473, 512, 1435, 2060, 4096, 8192):
            full = t % 512 == 0
            for k, rows in q.SHAPES.values():
                arms = q.arms(control, groups, {}, k, rows, t)
                self.assertEqual(arms["fp"].kernel, q.FULL if full else q.BASE)
                self.assertEqual("q5x_pair_full" in arms, full)
                self.assertEqual("masked" in arms, full)
                for a in arms.values():
                    self.assertEqual(a.grid(k, rows, t), (rows//64, (t+511)//512))
        with self.assertRaises(ValueError):
            q.Arm(control, q.BASE).grid(192, 2048, 128)
        self.assertEqual(q.arms(control, [("", new, ["q5x_pair_full"])], {}, 2048, 12288, 473), {})

    def test_selection_and_overrides(self):
        names = ["q5x_pair", "q5x_pair_full"]
        self.assertEqual(q.variants(["q5x_pair"], names), names)
        self.assertEqual(q.variants(names, names), names)
        self.assertEqual(q.variants(names[:1], names, True), names[:1])
        with self.assertRaises(ValueError):
            q.variants(["q5x_unknown"], names)
        custom = q.tiles(["pair:64:256:128"])
        plan = q.arms(Path("a"), [("", Path("b"), names)], custom, 2048, 12288, 256)
        self.assertEqual(plan["fp"].kernel, q.BASE)
        self.assertEqual(plan["q5x_pair_full"].grid(2048, 12288, 256), (192, 1))
        for bad in (["bad:0:512:256"], ["bad:64:512:250"], ["same:64:256:128"]*2):
            with self.assertRaises(ValueError):
                q.tiles(bad)

    def test_previous_aliases(self):
        a, b = Path("a.co"), Path("b.co")
        current = ("", a, ["q5x_fold"])
        previous = ("previous_", b, ["q5x_fold"])
        arms = q.arms(a, [current, previous], {}, 4096, 2048, 1435)
        self.assertEqual(arms["q5x_fold"].module, a)
        self.assertEqual(arms["previous_q5x_fold"].module, b)
        self.assertEqual(len(q.arms(a, [current, ("previous_", a, ["q5x_fold"])],
                                    {}, 4096, 2048, 1435)), 2)

    def test_balanced_six_rounds_and_screen(self):
        for count in (2, 3, 6, 8):
            modes = tuple(range(count))
            orders = list(q.orders(modes, 6))
            self.assertEqual(len(orders), 6)
            for order in orders:
                self.assertCountEqual(order, modes)
            for a, b in itertools.combinations(modes, 2):
                self.assertEqual(sum(o.index(a) < o.index(b) for o in orders), 3)
            self.assertEqual(list(q.orders(modes, 1)), [modes])
        with self.assertRaises(ValueError):
            list(q.orders("ab", 3))
        argv = ["data", "--module", "test.co", "--out", "result"]
        self.assertEqual(q.arguments(argv).rounds, 6)
        self.assertEqual(q.arguments(argv+["--screen"]).rounds, 1)

    def test_bind_same_symbol_different_handles(self):
        a, b = Path("a.co"), Path("b.co")
        def load(name, ptr, path):
            self.assertEqual(name, "hipModuleLoad")
            ptr._obj.value = 2
        fake = SimpleNamespace(module=q.P(1), call=load)
        fake.kernel = lambda *args: (fake.module.value, fake.abi, args[2])
        fn = q.bind(fake, a, {a: "abi_a", b: "abi_b"}, {})
        self.assertEqual(fn(q.Arm(b, "q5x_fold"), (1, 1)), (2, "abi_b", 256))
        self.assertEqual(fn(q.Arm(a, "q5x_fold"), (1, 1)), (1, "abi_a", 256))
        self.assertEqual(fake.module.value, 1)


class Accuracy(unittest.TestCase):
    def test_input_and_pack(self):
        x = q.activation(3, 0, 256, 64, 257)
        np.testing.assert_array_equal(x, q.activation(3, 0, 256, 64, 257))
        self.assertFalse(np.array_equal(x, q.activation(3, 1, 256, 64, 257)))
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertGreaterEqual(np.abs(x[x != 0]).min(), 1/1024)
        p = (x/16).astype("<f2").view("<u2").reshape(257, 16, 16).transpose(1, 0, 2).copy()
        q.check_pack(x, p)
        p[-1, -1, -1] ^= 1
        with self.assertRaisesRegex(ValueError, "pack differs"):
            q.check_pack(x, p)

    def test_signed_zero_nan_inf_and_poison(self):
        ref = np.zeros((2, 3), dtype="<u4")
        q.check_output(ref)
        q.check_output(ref.copy(), ref)
        for bits in (0x80000000, 0x7fc00000, 0x7f800000, 0xffffffff):
            out = ref.copy()
            out[-1, -1] = bits
            with self.assertRaisesRegex(ValueError, "changed=1"):
                q.check_output(out, ref)
        with self.assertRaisesRegex(ValueError, "sentinel=6"):
            q.check_output(np.full_like(ref, 0xffffffff))

    def test_abi_check_precedes_hip(self):
        path = Path("fake.co")
        with patch.object(Path, "read_text", return_value=""), patch.object(q, "sha", return_value="mock"):
            with self.assertRaisesRegex(ValueError, "wrong ABI"):
                q.read_isa(path, {q.BASE: q.ABI[q.PACK]}, {q.BASE: 256})


class FakeDevice:
    name = "no GPU"
    def __init__(self):
        self.buffers = []
        self.poison = False

    def buf(self, n):
        arr = np.full(n, 0xa5, dtype="u1")
        self.buffers.append(arr)
        return arr

    def upload(self, a):
        return a.view("u1").ravel().copy()

    def download(self, source, shape, dtype):
        return source.view(dtype).reshape(shape).copy()

    def call(self, name, dest, value, n):
        assert name == "hipMemset" and dest.nbytes == n.value
        dest.fill(value)

    def elapsed(self, jobs, repeat=1):
        for job in jobs:
            job()
        return dict(host_us=502., event_us=498.)

    def check(self):
        pass

    def clear(self):
        self.buffers.clear()

    def kernel(self, arm, grid, *args):
        def launch():
            if arm.kernel == q.PACK:
                src, out, k, pitch, t = args
                assert k == pitch and grid == ((t*k+2047)//2048, 1)
                x = src.view("<f4").reshape(t, -1, 16)
                out.view("<f2")[:] = (x.transpose(1, 0, 2)/16).ravel()
            else:
                weight, half, out, rows, k, t, first = args
                assert first == 0 and grid == (rows//64, (t+511)//512)
                assert weight.size == rows*k//256*176 and half.size == t*k*2
                assert out.size == t*rows*4
                if not (self.poison and arm.kernel.startswith("q5x")):
                    out.fill(0)
        launch.name, launch.blocks_per_cu = arm.kernel, 2
        return launch


class Driver(unittest.TestCase):
    def simulate(self, poison):
        gpu = FakeDevice()
        gpu.poison = poison
        module = Path("fake.co")
        info = dict(t=7, k=256, rows=64)
        plan = q.arms(module, [("", module, ["q5x_pair"])], {}, 256, 64, 7)
        isa = {(module, name): dict(module_sha256="mock", vgpr=1, sgpr=2, lds=32, spill=0, private=0, scratch=0)
               for name in (q.PACK, q.BASE, "q5x_pair")}
        self.stream = io.StringIO()
        return q.measure(gpu, gpu.kernel, module, plan, isa, self.stream, info,
                         np.zeros((64, 176), "u1"), q.activation(3, 0, 256, 64, 7), 6, True)

    def test_both_stages_retain_warmups(self):
        rows = self.simulate(False)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["vs_fp"] == 1. and r["rounds"] == 6 for r in rows))
        for row in rows:
            if row["mode"] != "fp":
                self.assertEqual((row["AB_vs_fp"], row["BA_vs_fp"]), (1., 1.))
        self.assertEqual({r["stage"] for r in rows}, {"matrix", "pack_matrix"})
        raw = list(q.raw_table(SimpleNamespace(open=lambda **kw: io.StringIO(self.stream.getvalue()))))
        self.assertEqual(sum(e["sample"] == "warm" for e in raw), 24)
        self.assertEqual(sum(e["sample"] == "measured" for e in raw), 72)
        self.assertEqual(len(raw), 99)

    def test_fails_before_timing_missing_output(self):
        with self.assertRaisesRegex(ValueError, "sentinel=448"):
            self.simulate(True)
        last = json.loads(self.stream.getvalue().splitlines()[-1])
        self.assertEqual((last["mode"], last["status"]), ("q5x_pair", "failed"))


if __name__ == "__main__":
    unittest.main()

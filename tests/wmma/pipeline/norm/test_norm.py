"""CPU checks for the reduction tree, physical layouts and L0 pairing."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("norm_bench", Path(__file__).with_name("bench.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def xor_sum(x, axis, masks):
    for m in masks:
        x = x + x.take(np.arange(x.shape[axis]) ^ m, axis=axis)
    return x


class LayoutTests(unittest.TestCase):
    def test_schedule(self):
        for arms in [(trial.HC, *trial.GATES), (trial.NORM, *trial.NORMS)]:
            orders = list(trial.orders(arms, 6))
            for i in range(0, 6, 2):
                self.assertEqual(orders[i], orders[i+1][::-1])
            for name in arms[1:]:
                self.assertEqual(sum(q.index(name) < q.index(arms[0]) for q in orders), 3)

    def test_stream_ownership(self):
        for n in (2, 127, 128, 129, 524, 767, 768, 895, 1023):
            for name in trial.NORMS:
                blocks = trial.grid(name, n)[0]
                if name == "normx_reuse":
                    owned = [i//4*8+i%4+j for i in range(blocks) for j in (0, 4) if i//4*2+j//4 < n]
                elif name == "normx_order":
                    owned = [i//32*32+i%8*4+i%32//8 if (i//32+1)*32 <= blocks else i
                             for i in range(blocks)]
                else:
                    count = {"normx_pair": 2, "normx_zip": 2, "normx_quad": 4, "normx_wave": 8}.get(name, 1)
                    owned = [i*count+j for i in range(blocks) for j in range(count)
                             if name != "normx_wave" or i*count+j < n*4]
                self.assertEqual(sorted(owned), list(range(n*4)), (name, n))

    def test_injection_addresses(self):
        t = np.arange(256)[:, None]
        h = np.arange(2)[None, :]
        old, coalesced = 2*t+h, t+256*h
        # The old failed schedule mixed these two maps. Token zero has
        # zero values, so the first damaged float4 starts at byte 32784.
        values = np.arange(512)
        observed = np.empty_like(values)
        observed[coalesced] = values[old]
        self.assertEqual(8192*4 + np.flatnonzero(observed != values)[0]*16, 32784)
        for cols in (old, coalesced):
            observed.fill(-1)
            observed[cols] = values[cols]
            self.assertTrue(np.array_equal(observed, values))

    def test_hc_batched_ownership(self):
        for n in (128, 129, 255, 256, 257, 524, 768, 895, 1023):
            for name in trial.GATES:
                x, y = trial.grid(name, n)
                self.assertEqual(x, 128)
                batches = 2 if name in ("hcx_batch", "hcx_batch_cols") else 1
                tokens = [i*128*batches+j*128+w*16+e for i in range(y) for j in range(batches)
                          for w in range(8) for e in range(16)]
                self.assertEqual([p for p in tokens if p < n], list(range(n)))

    def test_rms_tree(self):
        # The stripe-local FMAs stay identical. Exercise rounding-sensitive
        # intermediate sums spanning a broad range of positive magnitudes.
        rng = np.random.default_rng(84731)
        ss = np.exp2(rng.uniform(-70, 80, (128, 256))).astype("<f4")
        ss[0] = 0
        old = xor_sum(ss.reshape(-1, 8, 32), 2, (16, 8, 4, 2, 1))[:, :, 0]
        reference = xor_sum(np.pad(old, ((0, 0), (0, 24))), 1, (16, 8, 4, 2, 1))[:, 0]
        for cols in (2, 4, 8):
            grouped = ss.reshape(-1, 8, 32//cols, cols)
            step = xor_sum(grouped, 2, [i for i in (8, 4, 2, 1) if i < 32//cols])
            local = xor_sum(step, 3, [i for i in (4, 2, 1) if i < cols])[:, :, :, 0]
            self.assertTrue(np.array_equal(old, local[:, :, 0]))
            if cols == 8:
                wave = xor_sum(local.reshape(-1, 32), 1, (16, 8, 4))
                self.assertTrue((wave == reference[:, None]).all())

    def test_d4_scale(self):
        # Two full binades cover every mantissa twice. FP64 represents
        # the residual exactly and models the final fused multiply-add.
        r = np.float32(1/127)
        for start in range(0x3f000000, 0x40000000, 1 << 20):
            a = np.arange(start, start+(1 << 20), dtype="<u4").view("<f4")
            y = a*r
            e = (a.astype("<f8") - 127*y.astype("<f8")).astype("<f4")
            corrected = (y.astype("<f8") + e.astype("<f8")*float(r)).astype("<f4")
            self.assertTrue(np.array_equal(corrected, a / np.float32(127)))

    def test_q8_transpose(self):
        storage = {}
        for tid in range(256):
            k = tid % 8
            for j in (0, 1):
                r = tid//8 + j*32
                for h in range(4):
                    slot = h//2*128 + r//16*32 + h%2*16 + r%16
                    self.assertNotIn((k, slot), storage)
                    storage[k, slot] = (r, h)
        for k in range(8):
            for lane in range(32):
                for stream in range(4):
                    for part in range(2):
                        self.assertEqual(storage[k, stream*32+lane+128*part],
                                         (16*stream+lane%16, 2*part+lane//16))

    def test_padding_and_signed_zero(self):
        raw = np.zeros((2, 129+64, 144), dtype=np.uint8)
        raw[:, 129:] = 0xa5
        trial.check_d4(raw, 129)
        raw[-1, -1, -1] = 0
        with self.assertRaisesRegex(ValueError, "padding"):
            trial.check_d4(raw, 129)
        with self.assertRaises(ArithmeticError):
            trial.compare("zero", np.array([-0.], dtype="<f4"), np.zeros(1, dtype="<f4"))


if __name__ == "__main__":
    unittest.main()

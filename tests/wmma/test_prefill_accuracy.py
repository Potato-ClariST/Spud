"""CPU checks for fixed-routing FP64 and native-code diagnostics."""
from types import SimpleNamespace
import unittest

import numpy as np

from prefill_accuracy import grouped, metrics, quantize, round_half, select_rows, swiglu, unpack, weights


class Tests(unittest.TestCase):
    def test_positive_and_negative_half_ties(self):
        v = np.zeros((1, 64), dtype="f4")
        v[0, :7] = [127., .5, -.5, 1.5, -1.5, np.nextafter(np.float32(.5), 0, dtype="f4"), 0.]
        q = quantize(v)
        self.assertEqual(q.codes[0, 0, :7].tolist(), [127, 1, -1, 2, -2, 0, 0])
        self.assertEqual(q.scale.tolist(), [[1., 0.]])
        np.testing.assert_array_equal(q.values()[0, 32:], 0)
        with self.assertRaises(ValueError):
            quantize(v[:, :63])
        v[0, 0] = np.inf
        with self.assertRaises(ValueError):
            quantize(v)

    def test_signed_center_and_partial_group_sum(self):
        code = np.tile(np.arange(32), (1, 2, 1))
        scale = np.array([[.125, .25]])
        offset = np.array([[-.75, -.25]])
        w = weights(code, scale, offset, 16)
        self.assertEqual(w.codes[0, 0].tolist(), list(range(-16, 16)))
        np.testing.assert_array_equal(w.native, w.exact)
        np.testing.assert_array_equal(w.half, w.exact)
        a = np.tile(np.r_[np.arange(-16, 15), 127.], 2)
        q = quantize(np.array([a, -a]))
        np.testing.assert_array_equal(grouped(q, w), q.values()@w.exact.T)
        y = grouped(quantize(np.full((1, 64), 0.1)), w)
        alt = grouped(quantize(np.full((1, 64), 0.1)), w, stored_sum=True)
        self.assertFalse(np.array_equal(y, alt))

    def test_fp16_intermediates_and_stable_sigmoid(self):
        # Scale must round before multiplication. 1 + 2^-11 is a half tie.
        v = weights(np.full((1, 1, 32), 3), np.array([[1+2.**-11]]), np.zeros((1, 1)), 0)
        self.assertEqual(v.half[0, 0], 3.)
        self.assertNotEqual(round_half(v.exact)[0, 0], v.half[0, 0])
        np.testing.assert_allclose(swiglu(np.array([[-1000., 0., 1000.], [16., 16., 16.]])),
                                   [0., 0., 1000.])

    def test_reader_check_and_weight_bits(self):
        # Make one nonzero K32 group in each block with known fields. The
        # synthetic reader supplies tiny codebooks and a separate expected row.
        for fmt, size in (("Q4_K", 144), ("Q5_K", 176), ("IQ4_XS", 136),
                          ("IQ3_S", 110), ("IQ3_XXS", 98)):
            raw = np.zeros((1, size), dtype="u1")
            raw[0, :2].view("<f2")[0] = .125
            expected = np.zeros((1, 256), dtype="f4")
            if fmt in ("Q4_K", "Q5_K"):
                # Group 5 uses upper two scale bits from the first four bytes.
                raw[0, 2:4].view("<f2")[0] = .25
                raw[0, [5, 9, 13]] = [128, 64, 0x23]
                raw[0, -64:-32] = 0x70
                if fmt == "Q5_K":
                    raw[0, 16:48] = 32
                expected[0, 160:192] = .125*35*(23 if fmt == "Q5_K" else 7)-.25*18
            elif fmt == "IQ4_XS":
                raw[0, [2, 4]] = [3, 1]
                raw[0, 8:24] = 2
                expected[0, :16] = .125*17*2
            else:
                raw[0, 2] = 5
                if fmt == "IQ3_S":
                    raw[0, [66, 74, 106]] = [1, 10, 3]
                    expected[0, :4] = .125*7*np.array([1, -3, 5, -7])
                else:
                    raw[0, 66:70].view("<u4")[0] = (4 << 28) | 10
                    expected[0, :4] = .125*2.25*np.array([1, -3, 5, -7])
            grid = np.zeros((512, 4), dtype="i4")
            grid[261 if fmt == "IQ3_S" else 5] = [1, 3, 5, 7]

            class Reader:
                IQ2_XXS = SimpleNamespace(ksigns=bytes(range(128)))
                IQ4_NL = SimpleNamespace(kvalues=tuple(range(16)))
                IQ3_XXS = IQ3_S = SimpleNamespace(grid=grid)

                @staticmethod
                def dequantize(data, kind):
                    return expected

            # Use a hashable type to look up the block size, as GGML does.
            tp = type("Kind", (), {"name": fmt})
            Reader.GGML_QUANT_SIZES = {tp: (256, size)}
            w = unpack(Reader, raw, tp)
            np.testing.assert_array_equal(w.native, expected)
            expected[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "decoder discrepancy"):
                unpack(Reader, raw, tp)

    def test_distinct_pairs(self):
        desc = np.array([[0, 0, 1], [2, 1, 64], [2, 65, 2]], dtype="u4")
        pairs = np.r_[0, np.arange(66)*256+2].astype("u4")
        selected = select_rows(desc, pairs)
        self.assertEqual(selected[0], [0])
        self.assertEqual(selected[2][-3:], [63, 64, 65])
        self.assertEqual(len(selected[2]), 10)
        pairs[-1] = 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select_rows(desc, pairs)
        pairs[-1] = 3
        with self.assertRaisesRegex(ValueError, "mapping"):
            select_rows(desc, pairs)

    def test_zero_norm_undefined(self):
        self.assertEqual(metrics(np.ones(2), np.zeros(2))["rel_l2"], "N/A")
        self.assertEqual(metrics(np.zeros(2), np.ones(2))["cosine"], "N/A")
        with self.assertRaises(ValueError):
            metrics(np.array([np.nan]), np.zeros(1))


if __name__ == "__main__":
    unittest.main()

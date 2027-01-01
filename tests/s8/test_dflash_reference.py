"""Small analytic cases for the optional NumPy DFlash2 reference."""
import unittest

try:
    import numpy as np
except ModuleNotFoundError as e:
    raise unittest.SkipTest("DFlash2 reference needs NumPy") from e

import dflash_reference as ref


class DraftMath(unittest.TestCase):
    def test_q6_nibbles_high_bits_and_signed_scales(self):
        raw = np.zeros((2, 210), dtype=np.uint8)
        raw[:, :128] = 0xA3
        raw[:, 128:192] = 0b11100100
        raw[:, 192:208] = np.arange(1, 17)
        raw[1, 192:208] = 255
        raw[:, 208:] = np.array([.5, 1], dtype="<f2").view(np.uint8).reshape(2, 2)
        expected = np.repeat([-29, -13, 10, 26] * 2, 32)
        first, second = ref.q6_blocks(raw)
        np.testing.assert_array_equal(first, expected * np.repeat(np.arange(1, 17), 16) / 2)
        np.testing.assert_array_equal(second, -expected)

    def test_convolution_has_no_anchor_predecessor(self):
        values = np.array([[1, 2], [3, 4], [5, 6]])
        weights = np.array([[[1, 1], [7, 8]], [[1, 1], [2, 3]], [[5, 5], [1, 2]]])
        np.testing.assert_array_equal(ref.conv(values, weights), [[1, 2], [5, 10], [28, 38]])

    def test_neox_splits_each_head_at_64(self):
        x = np.ones((2, 256), dtype=np.float32)
        x[:, 128:] *= -1
        pos = 2048
        rot = ref.rotated(x, np.ones(128), pos)
        p = np.arange(pos, pos + 2)
        np.testing.assert_allclose(rot[:, 0, 0], np.cos(p) - np.sin(p), atol=2e-6)
        np.testing.assert_allclose(rot[:, 1, 64], -np.cos(p) - np.sin(p), atol=2e-6)

    def test_causal_window_drops_old_context_per_query(self):
        # Zero queries give a uniform average over the visible values.
        q = np.zeros((8, 16, 128))
        k = np.zeros((ref.WINDOW + len(q), 2, 128))
        v = k.copy()
        v[:, 0, :] = np.arange(len(k))[:, None]
        v[:, 1, :] = np.arange(len(k))[:, None] * -2
        out = ref.attention(q, k, v)
        expected = np.arange(len(q)) + (ref.WINDOW + 1) / 2
        np.testing.assert_array_equal(out[:, [0, 1023, 1024, 2047]], expected[:, None] * [1, 1, -2, -2])

    def test_selector_uses_previous_choice_and_only_top_16(self):
        pred = np.array([[0], [1], [-1]])
        succ = np.zeros((17, 1))
        succ[1], succ[2], succ[16] = 2, -1, 500

        def weight(name, idx):
            return (pred if "predecessor" in name else succ)[idx]

        scores = np.zeros((3, 17))
        # Candidate 16 would win the first row if the tie break included it.
        self.assertEqual(ref.select(weight, scores, np.ones((3, 1)), 1), [1, 1, 1])
        self.assertEqual(ref.select(weight, scores, np.ones((3, 1)), 2), [2, 2, 2])
        scores[0, 1] = 4
        self.assertEqual(ref.select(weight, scores, np.ones((3, 1)), 2), [1, 1, 1])

    def test_comparison_rejects_one_bad_slot(self):
        expected = np.ones((ref.WINDOW, 8))
        actual = expected.copy()
        self.assertEqual(ref.compare("kv", expected, actual), 0)
        for wrong in (1.01, np.nan, np.inf):
            actual[-1] = wrong
            with self.assertRaises(ValueError):
                ref.compare("kv", expected, actual)

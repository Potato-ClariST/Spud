import json
import unittest

from fixed_routes import read_samples


class FixedRoutesTest(unittest.TestCase):
    def setUp(self):
        self.lines = []
        for gate, down in (("Q4_K", "Q5_K"), ("Q5_K", "Q6_K"), ("IQ4_XS", "Q4_K")):
            for width, unique, mixed in ((2, 13, 4), (4, 20, 5)):
                for tier, mapped in (("mixed", mixed), ("vram", 0), ("mapped", unique)):
                    for i in range(1, 10):
                        data = dict(gate=gate, down=down, width=width, tier=tier, mapped=mapped,
                                    unique=unique, sample=i, kernels_us=[
                                        ["window_groups", 1], ["window_gu", i],
                                        ["pack_glu", 2], ["window_down", 9 if i < 5 else 1]])
                        self.lines.append("fixed_route " + json.dumps(data))

    def test_median_uses_paired_totals(self):
        result = read_samples(["running 1 test", *self.lines])
        self.assertEqual(len(result), 18)
        self.assertEqual(result["Q4_K", "Q5_K", 2, "mixed", 13, 4],
                         [1, 5, 2, 1, 13])

    def test_logs_from_before_the_shared_activation(self):
        old = [line.replace("pack_glu", "decode_swiglu_pack") for line in self.lines]
        self.assertEqual(read_samples(old), read_samples(self.lines))

    def test_incomplete_or_duplicated(self):
        for lines in (self.lines[1:], self.lines[9:], self.lines + self.lines[:1]):
            with self.assertRaises(ValueError):
                read_samples(lines)

    def test_wrong_dispatch_or_time(self):
        for wrong in ('["window_down", -1]', '["window_groups", 1]'):
            lines = self.lines.copy()
            lines[0] = lines[0].replace('["window_down", 9]', wrong)
            with self.assertRaises(ValueError):
                read_samples(lines)

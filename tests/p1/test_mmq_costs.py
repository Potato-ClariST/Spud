import json
import unittest

from mmq_costs import summarize


class MmqCosts(unittest.TestCase):
    def setUp(self):
        base = dict(gate="Q4_K", down="Q6_K", variant="paired", pairs=16, repeat=4)
        timer = dict(launches=8, submit_us=4, sync_us=16)
        group = dict(timer, kernels={"mmq_tile_q4_64": timer})
        self.rows = [dict(base, round=i, window_us=us, costs=None)
                     for i, us in enumerate([40, 44, 120])]
        self.rows.append(dict(base, round=3, costs={"quantized_matmul": group}, window_us=500))

    def report(self):
        return summarize("MMQ " + json.dumps(r) for r in self.rows)

    def test_profile_fences_excluded_from_wall_median(self):
        row, = self.report()["results"]
        self.assertEqual(row["median_us"], 11)
        self.assertEqual(row["launches"], 2)
        self.assertEqual(row["operations"][0]["mean_us"], 2.5)
        self.assertEqual(row["operations"][0]["total_us"], 5)

    def test_partial_windows_and_nonintegral_counts_fail(self):
        second = self.rows.pop(1)
        with self.assertRaises(ValueError):
            self.report()
        self.rows.insert(1, second)
        self.rows[-1]["repeat"] = 3
        with self.assertRaises(ValueError):
            self.report()

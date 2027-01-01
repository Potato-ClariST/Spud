import unittest

from verify_costs import summarize


class VerifyCosts(unittest.TestCase):
    def setUp(self):
        self.v = dict(windows=21, rows=63, sampled_windows=2, interval=20,
                      invalid_times=0, skipped_launches=0, clock_khz=100000,
                      marker_us=1.3, logical_bytes=60, grouped_bytes=40,
                      mapped_routes=6, mapped_groups=4,
                      kernels={"decode_top8": dict(calls=80, gpu_us=100),
                               "window_gu": dict(calls=80, gpu_us=300)},
                      projections={"window_gu": {"0": dict(calls=30, gpu_us=60),
                                                 "1": dict(calls=50, gpu_us=240)}})

    def test_projection_bins_are_not_added_twice(self):
        result = summarize(self.v)
        self.assertEqual(result["gpu_us_per_window"], 200)
        self.assertEqual(result["kernels"][0]["share_pct"], 75)

    def test_bad_coverage_and_impossible_reuse(self):
        for key, value in (("invalid_times", 1), ("skipped_launches", 1),
                           ("sampled_windows", 1), ("grouped_bytes", 19)):
            with self.assertRaises(ValueError):
                summarize(dict(self.v, **{key: value}))

    def test_previous_window_overlap(self):
        v = dict(self.v, previous_mapped_bytes=30, repeated_mapped_bytes=12)
        self.assertEqual(summarize(v)["previous_window_overlap_pct"], 30.0)
        for previous, repeated in [(30, 31), (41, 30), (20, -1)]:
            with self.assertRaises(ValueError):
                summarize(dict(v, previous_mapped_bytes=previous, repeated_mapped_bytes=repeated))
        with self.assertRaises(ValueError):
            summarize(dict(self.v, repeated_mapped_bytes=1))
        zero = dict(v, logical_bytes=0, grouped_bytes=0, mapped_routes=0, mapped_groups=0,
                    previous_mapped_bytes=0, repeated_mapped_bytes=0)
        self.assertIsNone(summarize(zero)["previous_window_overlap_pct"])

    def test_expert_residency(self):
        v = dict(self.v, expert_routes=20160, expert_groups=16000)
        summary = summarize(v)
        self.assertEqual(summary["resident_group_pct"], 99.975)
        self.assertEqual(summary["mapped_bytes_per_window"], 1.9)
        for key, bad in (("expert_routes", 100), ("expert_groups", 20160), ("expert_groups", 0)):
            with self.assertRaises(ValueError):
                summarize(dict(v, **{key: bad}))

    def test_four_row_verifier(self):
        self.assertEqual(summarize(self.v)["group_rows"], 3)
        v = dict(self.v, rows=84, group_rows=4, mapped_routes=16, grouped_bytes=15,
                 expert_routes=26880, expert_groups=6720)
        self.assertEqual(summarize(v)["gpu_us_per_window"], 200)
        with self.assertRaises(ValueError):
            summarize(dict(v, grouped_bytes=14))
        with self.assertRaises(ValueError):
            summarize(dict(v, group_rows=5))

    def test_per_expert_histograms(self):
        v = dict(self.v, group_rows=4, expert_routes=20160, expert_groups=16000,
                 expert_runs=[11840, 4160, 0, 0], mapped_runs=[2, 2, 0, 0],
                 pass_runs=[11840, 4160, 0, 0, 0, 0, 0, 0])
        self.assertEqual(summarize(v)["mapped_runs"], [2, 2, 0, 0])
        for key, bad in (("expert_runs", [16000, 0, 0, 0]), ("mapped_runs", [3, 0, 1, 0]),
                         ("pass_runs", [0] * 8), ("mapped_runs", None)):
            with self.assertRaises(ValueError):
                summarize(dict(v, **{key: bad}))

    def test_two_tiles_one_pass(self):
        from expert_runs import aggregate

        # Three eight-row passes, with every routed expert repeated in both tiles.
        v = dict(self.v, windows=3, sampled_windows=2, interval=2, rows=24, group_rows=4,
                 expert_routes=7680, expert_groups=1920, mapped_routes=8, mapped_groups=2,
                 grouped_bytes=15, expert_runs=[0, 0, 0, 1920], mapped_runs=[0, 0, 0, 2],
                 pass_runs=[0] * 7 + [960])
        result = aggregate([v, v])
        self.assertEqual(result["pass_runs_8"], 1920)
        self.assertEqual(result["expert_runs_4"], 3840)
        self.assertEqual(result["mapped_runs_4"], 4)
        self.assertEqual(result["gu_us"], 150)
        self.assertEqual(result["all_us"], 200)
        with self.assertRaises(ValueError):
            aggregate([self.v])

    def test_incomplete_projection_bins(self):
        del self.v["projections"]["window_gu"]["0"]
        with self.assertRaises(ValueError):
            summarize(self.v)

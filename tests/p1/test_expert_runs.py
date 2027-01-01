import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expert_runs import aggregate, same_answers, window_counts


class WindowCounts(unittest.TestCase):
    def setUp(self):
        # A three-row prefix can stop after only the first two-row pass.
        self.first = dict(rounds=1, planned_rows=[0, 0, 1], verify_passes=1,
                          passes_by_width=[0, 1], verified_rows=2)
        self.second = dict(rounds=2, planned_rows=[1, 0, 1], verify_passes=3,
                           passes_by_width=[2, 1], verified_rows=4)

    def test_planned_and_executed_work(self):
        self.assertEqual(window_counts([self.first, self.second]),
                         dict(planned_rows_1=1, planned_rows_2=0, planned_rows_3=2,
                              passes_by_width_1=2, passes_by_width_2=2))

    def test_runs_of_one_pack_need_the_same_answers(self):
        with tempfile.TemporaryDirectory() as out:
            def run(name, manifest, digests):
                folder = Path(out) / name
                folder.mkdir()
                (folder / "diagnostic.json").write_text(json.dumps(dict(manifest=manifest, digests=digests)))
                return folder
            a, b = run("a", "q4", ["1", "2"]), run("b", "q4", ["1", "2"])
            other, q8 = run("c", "iq4", ["3", "4"]), run("d", "q4", ["1", "5"])
            same_answers([a, other, b])
            with self.assertRaisesRegex(ValueError, "different answers"):
                same_answers([a, other, q8])

    def test_inconsistent_counts(self):
        for change in (dict(planned_rows=[0, 1]), dict(planned_rows=[-1, 1, 1]),
                       dict(verified_rows=3), dict(verify_passes=2), dict(rounds=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                window_counts([self.first | change, self.second])

    @patch("expert_runs.summarize")
    def test_overlap_uses_bytes_instead_of_averaging_percentages(self, _):
        common = dict(windows=2, sampled_windows=1, kernels={}, expert_runs=[1],
                      mapped_runs=[1], pass_runs=[1])
        a = dict(common, logical_bytes=100, grouped_bytes=100,
                 previous_mapped_bytes=60, repeated_mapped_bytes=40)
        b = dict(common, logical_bytes=400, grouped_bytes=300,
                 previous_mapped_bytes=200, repeated_mapped_bytes=20)
        self.assertEqual(aggregate([a, b])["previous_window_overlap_pct"], 15.0)
        del b["previous_mapped_bytes"]
        with self.assertRaises(ValueError):
            aggregate([a, b])

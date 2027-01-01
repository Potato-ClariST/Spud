"""Offline checks for the rotating long-context evaluation."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import bench_long_holdout as hold


class HoldoutTests(unittest.TestCase):
    def test_archives_rotate_without_changing_the_comparison_pair(self):
        first = hold.archive(1)
        self.assertEqual(first, hold.archive(1))
        self.assertNotEqual(first[1], hold.archive(3)[1])
        for index, marker in ((1, "(ESCALATED)"), (2, "(RESERVED)")):
            text, answer = hold.archive(index)
            self.assertEqual(text.count(marker), hold.COUNT)
            self.assertEqual(len(set(answer)), hold.COUNT)
            selected = [line for line in text.splitlines() if marker in line]
            for line, row in zip(selected, answer):
                self.assertTrue(all(field in line for field in row.split(",")))
        with self.assertRaises(ValueError):
            hold.archive(0)

    def test_grade_rejects_duplicates_reordering_and_missing_rows(self):
        rows = ["A,B,12", "C,D,34"]
        self.assertTrue(hold.grade("A, B, 12\nC, D, 34\n", rows)["exact"])
        for invalid, hits in ((rows[:1], 1), (rows[::-1], 2), (rows + rows, 2), (["A,B,13"], 0)):
            result = hold.grade("\n".join(invalid), rows)
            self.assertFalse(result["exact"])
            self.assertEqual(result["hits"], hits)

    def test_short_or_truncated_input_never_starts_a_worker(self):
        profile = json.dumps(dict(profile_status="applied", settings=dict(ctx=262144)))
        for n in (64000, hold.MINIMUM, 262144 - 4095):
            with patch.object(hold.subprocess, "check_output", side_effect=[
                    profile, json.dumps(dict(tokens=[0] * n))]) as query, patch.object(hold, "open_worker") as worker:
                with self.assertRaisesRegex(ValueError, "prompt size"):
                    hold.run(Path("cli"), Path("model"), "Dense", Path("out"), 1, "test", [])
                self.assertIn("--show", query.call_args_list[0].args[0])
                worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()

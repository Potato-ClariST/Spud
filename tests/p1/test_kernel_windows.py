import unittest

from kernel_windows import read_windows


class WindowsTest(unittest.TestCase):
    def test_records_all_choices_and_retains_slowdowns(self):
        lines = [f'window "window_q8_k2048" 512 {n} ns [100, 90, 110, 120]' for n in (2, 3, 4)]
        rows = list(read_windows(lines))
        self.assertEqual(len(rows), 9)
        self.assertEqual([r["elapsed_change_pct"] for r in rows[:3]], [-10, 10, 20])
        self.assertEqual(rows[3]["inputs"], 2048)
        self.assertEqual(rows[3]["columns"], 3)
        self.assertEqual(rows[3]["threads"], 32)

    def test_validates_sweep(self):
        lines = [f"conv_unit {n} ns [300, 200]" for n in range(2, 9)]
        self.assertEqual(len(list(read_windows(lines))), 7)
        for bad in ([], lines[:-1], lines + lines[:1], [lines[0].replace("300", "0"), *lines[1:]]):
            with self.assertRaises(ValueError):
                list(read_windows(bad))

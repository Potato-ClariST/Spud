"""Offline validation of cold, cached and diagnostic series."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_phase_f import BASELINE, TURN, audit, series


class PhaseF(unittest.TestCase):
    def runs(self):
        for index, side in series(3):
            turn = dict.fromkeys(TURN, 1.0)
            turn.update(sha256=BASELINE[0], generated=BASELINE[1],
                        total_s=index + (0.25 if side == "A" else 0))
            yield dict(cold=dict(turn, cached=0), retry=dict(turn, cached=69998),
                       warmup="ok", source="v2", mode="mtp-2", pair=index,
                       side=side, binary_sha256=side, flags=[], min_gbps=400)

    def test_differences_follow_arm_even_when_order_reverses(self):
        rows = list(self.runs())
        self.assertEqual("".join(row["side"] for row in rows), "ABBAAB")
        result = audit(rows, 3)
        self.assertEqual(result["cold/total_s"]["paired_deltas"], [-0.25] * 3)
        self.assertEqual(result["cold/total_s"]["A"]["median"], 2.25)
        self.assertNotIn("retry/prefill_tps", result)

    def test_reject_unmatched_or_instrumented_results(self):
        for key, bad in (("probe", "verify"), ("min_gbps", 399), ("binary_sha256", "new"), ("flags", ["extra"]),
                         ("warmup", "changed"), ("source", "gguf"), ("pair", 4), ("mode", "off")):
            rows = list(self.runs())
            rows[-1][key] = bad
            with self.assertRaises(ValueError):
                audit(rows, 3)
        for field, bad in (("sha256", "drift"), ("generated", 99), ("cached", 1)):
            rows = list(self.runs())
            rows[1]["retry"][field] = bad
            with self.assertRaises(ValueError):
                audit(rows, 3)
        with self.assertRaises(ValueError):
            audit(list(self.runs())[:-1], 3)

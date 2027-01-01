import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_draft import Observation, analyze, observation, summarize


class DraftCosts(unittest.TestCase):
    def test_nonstandard_widths_and_weighted_time(self):
        # An independent draft with 11 candidates and a four-row verifier.
        wide = Observation(12, .12, (0,) * 11 + (1,), 11, 3, 12, .02, .09, 18_000_000)
        short = Observation(2, .04, (0, 1), 1, 1, 2, .01, .03, 10_000_000)
        result = summarize([short, wide])
        self.assertEqual(result["accepted_prefix"], [0, 1] + [0] * 9 + [1])
        self.assertEqual(result["tokens_per_pass"], 3.5)
        self.assertEqual(result["tokens_per_round"], 7)
        self.assertEqual(result["proposals_per_round"], 6)
        self.assertAlmostEqual(result["draft_ms_per_round"], 15)
        self.assertEqual(result["decode_tps"], 87.5)
        self.assertEqual(result["mapped_mb_per_token"], 2)

    def test_worker_formats_and_skips(self):
        base = dict(generated=4, decode_tps=100, mapped_bytes=12)
        stats = dict(proposed=3, verified_rows=4, draft_s=.006, verify_s=.024)
        mtp = dict(base, speculation="mtp-2", mtp=dict(stats, accepted=[1, 1, 0]))
        block = dict(base, speculation="dflash2", dflash2=dict(
            stats, accepted_prefix=[0, 0, 1, 0], rounds=1, verify_passes=2))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker.log"
            rows = [mtp, block, dict(mtp, stop_rollback=True), dict(block, generated=1)]
            path.write_text("Startup\n" + "".join(f"Metrics {json.dumps(m)}\n" for m in rows))
            result = analyze(path)
        self.assertEqual(result["skipped"], 2)
        for value in result["modes"].values():
            self.assertEqual(value["tokens_per_pass"], 1.5)
            self.assertEqual(value["verify_ms_per_token"], 8)
        self.assertEqual(result["modes"]["dflash2"]["tokens_per_round"], 3)
        self.assertEqual(result["modes"]["mtp-2"]["tokens_per_round"], 1.5)
        self.assertEqual(result["modes"]["mtp-2"]["draft_ms_per_round"], 3)
        self.assertEqual(result["modes"]["dflash2"]["draft_ms_per_round"], 6)

    def test_inconsistent_counters(self):
        with self.assertRaisesRegex(ValueError, "histogram"):
            observation(dict(generated=4, dflash2=dict(accepted_prefix=[1, 1], rounds=1)))
        with self.assertRaisesRegex(ValueError, "more than proposed"):
            Observation(4, .04, (0, 0, 0, 1), 2, 1, 4, .01, .03, 0)
        with self.assertRaisesRegex(ValueError, "passes"):
            Observation(4, .04, (1,), 0, 3, 2, .01, .03, 0)


if __name__ == "__main__":
    unittest.main()

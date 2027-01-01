"""Standalone accounting for matched, opt-in prefill latency samples."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from shared_results import capture_counts, matched, summarize


def sample(n,side,delta=1):
    return dict(side=side,task="2k",pair=n,order="AB" if n%2 else "BA",
                stage="repeat" if n>4 else "speed",status="recorded",input_sha256="abc",
                request_sha256="one",exe_sha256="bin",recorder_sha256="rec",round_id=1,
                profile="p",prompt=2000,output_limit=128,greedy=True,tokens_sha256=side,
                delivered=127,prefill_tps=100+(delta if side=="B" else 0))


class Paired(unittest.TestCase):
    def test_matching(self):
        rows=[sample(n,s) for n in range(1,7) for s in "AB"]
        rows[2].update(status="prefix reuse")
        rows[5].update(input_sha256="other")
        rows[10].update(delivered=110)
        pairs=list(matched(rows))
        s=next(s for s in summarize(pairs) if s["metric"]=="prefill_tps")
        self.assertEqual((s["attempted"],s["valid"],s["same_ids"],s["same_length"]),(6,4,0,3))
        self.assertEqual(s["sign"],"positive")
        self.assertAlmostEqual(s["pct_median"],1)

    def test_warmup_profiles(self):
        rows=[sample(1,"A"),dict(sample(1,"B"),stage="costs"),dict(sample(1,"B"),task="warm")]
        self.assertEqual([p["status"] for p in matched(rows)],["missing launch"])

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            list(matched([sample(1,"A"),sample(1,"A")]))

    def test_no_picking(self):
        rows=[sample(n,s,1 if n<4 else -1) for n in range(1,5) for s in "AB"]
        s=next(iter(summarize(list(matched(rows)))))
        self.assertEqual(s["sign"],"mixed")
        self.assertEqual(s["diff_min"],-1)

    def test_trace(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/"live").mkdir()
            (p/"live"/"worker.log").write_text(
                "i8-prefill geometry IQ3_S 2060 100 7 1 2 3 4 true\n"
                "i8-prefill pack tokens=2060 bytes=9\n"
                "i8-prefill geometry IQ3_S 2060 50 4 1 2 3 4 true\n"
                "i8-prefill reuse tokens=2060 bytes=9\n"
                "i8-prefill geometry IQ4_XS 2060 55 5 1 2 3 4 false\n")
            r,=capture_counts(p)
            self.assertEqual((r["hits"],r["fp16"],r["pack"],r["reuse"],r["eligible_pairs"],r["all_pairs"]),
                             (2,1,1,1,150,205))


if __name__=="__main__":
    unittest.main()

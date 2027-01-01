"""CPU checks for the Wave32 oracle and the rules for comparing measured runs."""
import json
from pathlib import Path
import tempfile
import unittest

from followups import generate
from replay import timing
from report import classify, delivered, evidence, paired


class Exports(unittest.TestCase):
    def test_shards_preserve_quoted_records(self):
        from tables import publish_parts, read_csv
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "runs.csv"
            src.write_bytes(b'run,notes\n1,"a,b"\n2,"x\ny"\n3,c\n')
            publish_parts(src, limit=20)
            parts = sorted(src.with_suffix("").glob("part-*.csv"))
            self.assertEqual(len(parts), 3)
            self.assertTrue(all(p.stat().st_size <= 20 for p in parts))
            self.assertEqual([r for p in parts for r in read_csv(p)], read_csv(src))


class Delivery(unittest.TestCase):
    def test_sparse_counts(self):
        self.assertNotIn("decode_tps", timing({1: 1, 3: 3}, 4, 10))
        sample = timing({1: 1, 3: 3, 4: 7}, 4, 10)
        self.assertEqual(sample["decode_tps"], .5)
        self.assertNotIn("p95_ms", sample)

    def test_accepted_burst(self):
        sample = timing({1: 1, 2: 2, 3: 2, 4: 3}, 4, 100)
        self.assertEqual(sample["decode_tps"], 1.5)
        self.assertEqual(sample["p99_ms"], 1000)
        self.assertNotIn("decode_tps", timing({1: 1}, 1, 100))

    def test_terminal_not_delivered(self):
        r = dict(generated=4, arrivals={"1": 2., "2": 3., "3": 4.}, wall_s=10, finish="stop")
        self.assertEqual(delivered(r, "spud", "Dense", False)["decode_tps"], 1)
        self.assertIsNone(delivered(r, "spud", "Qwen4", False)["decode_tps"])
        self.assertEqual(delivered(r, "spud", "Qwen4", True)["delivered"], 3)
        r["arrivals"]["4"] = 9
        r["ids"] = [5, 6, 7, 248046]
        self.assertEqual(delivered(r, "strata", "Qwen4", False)["decode_tps"], 1)
        self.assertEqual(len(r["arrivals"]), 4)

    def test_classification(self):
        self.assertEqual(classify("unknown model architecture: nemochonk"), "unsupported")
        self.assertEqual(classify("hipErrorOutOfMemory"), "oom")
        self.assertEqual(classify("no startup"), "failed")
        self.assertEqual(classify("optimizer fallback"), "fallback")
        self.assertEqual(classify("DXGI margin fell to 492 MiB, need 512\nError: Spud trial failed."),
                         "insufficient DXGI margin")
        self.assertEqual(classify("Error: no valid matching profile"), "missing profile")

    def test_companion_counts_belong_to_one_request(self):
        log = ("DMTP-5 loaded: example\n[ncx] MTP_STATS used=5 accepted=6 drafted=11 cycles=9 emitted=18\n"
               "[ncx] spec: pred 0/0 accepted, lookup 3/5 accepted, 19 tokens in 400 ms")
        base = dict(engine="strata", family="NemoChonk", mode="server", generated=19, delivered=18)
        measured = base.copy()
        evidence(measured, dict(done="DONE 19 101 10 20 stop 6 11 0"), log)
        self.assertEqual(measured["rounds"], 9)
        self.assertEqual(measured["delivered_per_round"], 2)
        self.assertEqual(measured["lookup_accepted"], 3)
        self.assertEqual(measured["accepted"], 6)
        evidence(base, dict(done="DONE 19 101 10 20 stop 0 0 0"), log)
        self.assertEqual(base["verified"], "unconfirmed")
        self.assertNotIn("rounds", base)


class WindowCorpus(unittest.TestCase):
    def test_draft_and_verification_widths_are_independent(self):
        from widths import widths
        d = dict(draft_calls_by_rows=[0]*7+[1], draft_s_by_rows=[0]*7+[0.4],
                 width=4, passes_by_width=[0,1,0,1], verify_s_by_width=[0,0.1,0,0.5],
                 verify_passes=2, verified_rows=6, rounds=1, proposed=7, accepted=5,
                 draft_s=0.4, verify_s=0.6)
        row = widths(d, 2)
        self.assertEqual(row["draft_n8"], 1)
        self.assertEqual(row["verify_n8"], 0)
        self.assertEqual(row["half_verify_t8_wall_ratio"], 1)
        self.assertAlmostEqual(row["half_draft_t8_wall_ratio"], 2/1.8)
        for k, bad in (("verified_rows", 7), ("verify_passes", 1), ("verify_s", 0.4)):
            with self.assertRaises(ValueError):
                widths(dict(d, **{k: bad}), 2)

    def test_terminal_boundary(self):
        from independent import valid_window
        ids = list(range(512))
        self.assertFalse(valid_window(ids[:-1]))
        for token in (248044, 248046):
            for i in (256, 508, 510, 511):
                test = ids.copy()
                test[i] = token
                self.assertEqual(valid_window(test), i == 511)

    def test_resample_only_bad_input(self):
        from independent import numeric_block, valid_window
        from random import Random
        from replay import digest
        class Fixed(Random):
            def randrange(self, *args):
                return 600 if args == (24, 601) else super().randrange(*args)
        sequence = list(range(1113))
        sequence[600+508] = 248046
        a, row = numeric_block(Fixed(1), "en", lambda _: sequence, 3)
        self.assertTrue(valid_window(a))
        self.assertEqual(a, sequence[row["offset"]:row["offset"]+512])
        self.assertEqual(row["digest"], digest(a))
        self.assertEqual(row["language"], "en")
        self.assertEqual(row["i"], 3)
        self.assertEqual((a, row), numeric_block(Fixed(1), "en", lambda _: sequence, 3))
        sequence[600+508] = 1108
        self.assertEqual(numeric_block(Fixed(1), "en", lambda _: sequence, 3)[0], sequence[600:1112])
        with self.assertRaises(ValueError):
            numeric_block(Fixed(1), "en", lambda _: [248046]*1113, 3)


class Pairs(unittest.TestCase):
    @staticmethod
    def rows(count):
        return [dict(task="story", variant="gs", family="Qwen4", run=f"r{i}-{s}", delivered=128,
                     side=s, pair=i, verified="off",
                     status="recorded", exe_sha256=s, mode="off", input_sha256="abc",
                     request_sha256="def", prompt=1234, output_limit=128,
                     start_unix=i*10+int((s == "b") == bool(i % 2)),
                     prefill_tps=120 if s == "b" else 100)
                for i in range(1, count+1) for s in "ab"]

    def test_order_count_identity(self):
        rows = self.rows(3)
        self.assertEqual(next(paired(rows))["decision"], "B")
        rows[-1]["input_sha256"] = "changed"
        self.assertEqual(next(paired(rows))["n"], 2)
        rows[3]["start_unix"] += 2
        self.assertEqual(next(paired(rows))["n"], 1)
        with self.assertRaises(ValueError):
            next(paired(rows + [rows[0]]))

    def test_extend_and_unconfirmed(self):
        rows = self.rows(5)
        for r in rows[1::2]:
            r["prefill_tps"] = 102
        self.assertTrue(next(paired(rows[:6]))["extend"])
        self.assertEqual(next(paired(rows[:6]))["decision"], "未能分辨")
        self.assertEqual(next(paired(rows))["decision"], "B")
        rows[3]["verified"] = "unconfirmed"
        self.assertEqual(next(paired(rows))["decision"], "未能分辨")

    def test_shared_control(self):
        rows = self.rows(3)
        others = [dict(r, run=r["run"] + "-draft", side="c" if r["side"] == "a" else "d") for r in rows]
        result = [q for q in paired(rows + others) if q["metric"] == "prefill_tps"]
        self.assertEqual(len(result), 3)
        self.assertTrue(all(q["n"] == 3 for q in result))

    def test_followup_uses_matching_sides_without_repeating_a_shared_case(self):
        cases = {f"{i}{side}": dict(variant="gs", side=side, pair=i, tasks=["story", "code", "rust"])
                 for i, sides in ((1, "acbd"), (2, "dbca")) for side in sides}
        def entry(label, t, n, more):
            return dict(comparison=label, variant="gs", metric="ttft_s", task=t, n=n, extend=more)
        data = [entry("Auto", "story", 3, True), entry("Auto", "rust", 3, False),
                entry("Strata DFlash-2 / Spud Auto", "code", 2, False),
                entry("DFlash-2", "story", 5, True),
                entry("Fixed OFF", "rust", 3, True)]
        schedule = list(generate({"cases": cases}, data)["cases"].values())
        self.assertEqual([x["side"] for x in schedule], list("bcaacb"))
        self.assertEqual(schedule[0]["tasks"], ["story", "code"])
        self.assertEqual([x["pair"] for x in schedule], [4]*3 + [5]*3)
        self.assertEqual(cases["1b"]["tasks"], ["story", "code", "rust"])
        fixed = {k: dict(c, comparison="Fixed OFF") for k, c in cases.items() if c["side"] in "ab"}
        replay = list(generate({"cases": fixed}, data)["cases"].values())
        self.assertEqual([x["side"] for x in replay], list("baab"))
        self.assertEqual([x["tasks"] for x in replay], [["rust"]]*4)

    def test_missing_events_and_changed_modes(self):
        rows = self.rows(3)
        rows[-1]["mode"] = "different"
        self.assertEqual(next(paired(rows))["decision"], "未能分辨")
        rows[-1]["status"] = "prefix reuse"
        self.assertEqual(next(paired(rows))["n"], 2)


class Reference(unittest.TestCase):
    def test_grade_tool_json_and_stop(self):
        from development import grade, prompts
        cases = list(prompts())
        self.assertEqual(len({c[0] for c in cases}), 20)
        key = {"sku": "AX-308"}
        calls = [{"index": 0, "function": {"name": "check_stock", "arguments": '{"sku":'}},
                 {"index": 0, "function": {"arguments": '"AX-308"}'}}]
        self.assertTrue(grade("greedy-tool-en", "", calls, "tool_calls", key))
        self.assertFalse(grade("greedy-tool-en", "", calls+calls, "tool_calls", key))
        self.assertFalse(grade("greedy-json-en", '{"x":1}', [], "stop", {"x": True}))
        self.assertFalse(grade("greedy-json-en", '{"x":0,"x":1}', [], "stop", {"x": 1}))
        self.assertFalse(grade("greedy-code-hk", "geca", [], "length", "geca"))

    def test_routes_order_set_and_rank_are_distinct(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required")
        from quality import routes
        with tempfile.TemporaryDirectory() as folder:
            a, b = (Path(folder)/n for n in ("a", "b"))
            data = np.arange(16, dtype="u1")
            data.tofile(a)
            data[:2] = [1, 0]
            data[15] = 18
            data.tofile(b)
            stats = routes(a, b, 1, layers=2)
            self.assertEqual(stats["exact_set"], .5)
            self.assertEqual(stats["exact_order"], 0)
            self.assertEqual(stats["mean_overlap"], 15/16)
            self.assertEqual(stats["top1"], .5)
            data[1] = data[0]
            data.tofile(b)
            with self.assertRaises(ValueError):
                routes(a, b, 1, layers=2)

    def test_scoring_uses_all_255_transitions_and_rejects_truncation(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required")
        from quality import score
        with tempfile.TemporaryDirectory() as folder:
            a, b, out = (Path(folder)/n for n in ("base", "trial", "scores"))
            sample = np.tile(np.arange(6, dtype="<f4"), (255, 1))
            sample.tofile(a)
            sample.tofile(b)
            ids = [0]*257+[5]*255
            result = score(a, b, ids, 6, out)
            self.assertEqual(result["targets"], 255)
            self.assertEqual(result["kl"]["max"], 0)
            self.assertEqual(result["top1"]["min"], 1)
            sample[-1, 0] = 10
            sample.tofile(b)
            self.assertAlmostEqual(score(a, b, ids, 6, out)["top1"]["mean"], 254/255)
            sample[0, 0] = np.nan
            sample.tofile(b)
            score(a, b, ids, 6, out)
            self.assertNotIn("trial_ppl", json.loads(out.read_text()))
            sample[:-1].tofile(b)
            with self.assertRaises(ValueError):
                score(a, b, ids, 6, out)

    def test_ocp_rounding(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required by the isolated GPU trial")
        from probe import encode, table
        x = np.array([0., -0., 1., 1.0625, 1.1875, 1e5], dtype="f4")
        code, y = encode(x, "fp8")
        self.assertEqual(list(code[:2]), [0, 128])
        self.assertEqual(list(y[2:]), [1., 1., 1.25, 448.])
        self.assertEqual(table("bf8")[-1], 57344.)


if __name__ == "__main__":
    unittest.main()

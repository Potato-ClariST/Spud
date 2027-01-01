import copy
import json
import unittest

import bench_dflash as bench


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.suite = bench.b.load_suite()
        self.ref = next(iter(json.loads((bench.b.ROOT / "baseline.json").read_bytes()).values()))
        self.cfg = copy.deepcopy(self.ref["settings"])
        self.cfg["configured_depth"] = self.cfg["Serving settings"]["speculation"] = "off"
        self.digests = self.ref["digests"].copy()
        self.rows = [
            dict(cached=0, stop_rollback=False, greedy=True, expert_history_seeded=False,
                 speculation="off", limit=body["max_tokens"], generated=body["max_tokens"],
                 mapped_bytes=1000, ttft_s=.5, total_s=4., decode_tps=100.)
            for name in self.suite["order"] for body in [self.suite["requests"][name]]
        ]

    def evaluate(self, **options):
        return bench.evaluate(self.suite, self.ref, "plain", self.cfg, self.digests, self.rows, **options)

    def test_pool_intervals_without_warmup(self):
        self.rows[0]["decode_tps"] = 1
        self.rows[1]["decode_tps"] = 50
        result = self.evaluate()
        self.assertEqual(result["long"]["tokens"], 2550)
        self.assertAlmostEqual(result["long"]["decode_tps"], 100 / 1.1)
        self.assertAlmostEqual(result["short"]["decode_tps"], 100)

    def test_reject_warmup_change_or_different_settings(self):
        self.digests[0] = "wrong"
        with self.assertRaisesRegex(ValueError, "digest"):
            self.evaluate()
        self.digests[0] = self.ref["digests"][0]
        self.cfg["gpu_experts"] += 1
        with self.assertRaisesRegex(ValueError, "placement"):
            self.evaluate()

    def test_logged_switches_must_match_the_request(self):
        # The log line of serve/loader.rs. The frozen baseline has no switches.
        serving = self.cfg["Serving settings"]
        off = dict(window_cache=False, replay_delta=False, gpu_sampling=False, decode_promote=False)
        serving.update(off)
        self.evaluate()
        with self.assertRaisesRegex(ValueError, "settings"):
            self.evaluate(window_cache=True)
        serving["window_cache"] = True
        self.evaluate(window_cache=True)
        for key in off:
            serving.update(off, **{key: True})
            with self.subTest(key), self.assertRaisesRegex(ValueError, "settings"):
                self.evaluate()

    def test_replies_of_the_default_kernels_have_their_own_lengths(self):
        for ref in json.loads((bench.b.ROOT / "baseline.json").read_bytes()).values():
            for kernels, other in (("q8", "fp16"), ("fp16", "q8")):
                entry = bench.b.expected(ref, kernels)
                rows = [dict(copy.deepcopy(row), prompt_kernels=kernels) for row in self.rows]
                for name, row in zip(self.suite["order"][1:], rows[1:]):
                    score = entry["scores"][name]
                    row["generated"] = score["intervals"] // score["runs"] + 1
                cfg = copy.deepcopy(ref["settings"])
                cfg["configured_depth"] = cfg["Serving settings"]["speculation"] = "off"
                cfg["Kernel settings"]["q8_prompt"] = kernels == "q8"
                with self.assertRaisesRegex(ValueError, "digest"):
                    bench.evaluate(self.suite, ref, "plain", cfg, bench.b.expected(ref, other)["digests"], rows)
                wrong = copy.deepcopy(cfg)
                wrong["Kernel settings"]["q8_prompt"] = kernels != "q8"
                with self.assertRaisesRegex(ValueError, "kernel settings"):
                    bench.evaluate(self.suite, ref, "plain", wrong, entry["digests"], rows)
                scores = bench.evaluate(self.suite, ref, "plain", cfg, entry["digests"], rows)
                self.assertEqual(scores["code"]["tokens"], entry["scores"]["code"]["intervals"])
                rows[1]["generated"] -= 1
                with self.subTest(ref["pack"]), self.assertRaisesRegex(ValueError, "workload changed"):
                    bench.evaluate(self.suite, ref, "plain", cfg, entry["digests"], rows)

    def test_reject_unmatched_work(self):
        for key, value in [("cached", 1), ("expert_history_seeded", True), ("generated", 15),
                           ("decode_tps", float("nan")), ("speculation", "mtp-2")]:
            old = self.rows[1][key]
            self.rows[1][key] = value
            with self.assertRaises(ValueError):
                self.evaluate()
            self.rows[1][key] = old

    def test_window_cache_uses_totals_and_checks_coverage(self):
        row = dict(self.rows[1], generated=4, speculation="mtp-2",
                   mtp=dict(accepted=[0, 0, 1], proposed=2, verified_rows=3,
                            draft_s=.001, verify_s=.01))
        counters = dict(hits=1, fills=3, hit_bytes=256, written_bytes=1024)
        cached = dict(row, window_cache=counters)
        self.assertEqual(bench.score("mtp", [cached, cached])["window_cache"],
                         {k: 2 * v for k, v in counters.items()})
        for change in [row, dict(row, window_cache=counters | {"hit_bytes": 0}),
                       dict(row, window_cache=counters | {"fills": -1})]:
            with self.assertRaisesRegex(ValueError, "cache"):
                bench.score("mtp", [cached, change])

    def test_one_draft_round_can_require_multiple_target_passes(self):
        row = dict(self.rows[1], generated=9, speculation="dflash2",
                   dflash2=dict(accepted_prefix=[0] * 7 + [1], rounds=1, proposed=7,
                                verify_passes=3, verified_rows=8, draft_s=.004, verify_s=.04))
        result = bench.score("adaptive", [row])
        self.assertEqual(result["tokens_per_round"], 8)
        self.assertAlmostEqual(result["tokens_per_pass"], 8 / 3)
        self.assertEqual(result["verify_ms_per_token"], 5)

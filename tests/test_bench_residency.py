import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench_phase_f_residency as paired
import bench_residency as bench
import report_phase_f as report


class FixedReplay(unittest.TestCase):
    def setUp(self):
        self.suite = bench.load_suite()
        self.rows = [
            dict(cached=0, stop_rollback=False, greedy=True, expert_history_seeded=False,
                 ctx=65536, speculation="mtp-2", mtp=dict(proposed=2, verify_s=.002),
                 limit=self.suite["requests"][name]["max_tokens"], generated=11,
                 refresh_s=.001, mapped_bytes=1000, ttft_s=.5, total_s=.6, decode_tps=100.)
            for name in self.suite["order"]
        ]

    def test_grouping_and_pooling(self):
        self.rows[0]["decode_tps"] = 1
        self.rows[1]["decode_tps"] = 50
        scores = bench.summarize(self.suite, self.rows)
        self.assertEqual(scores["long"]["runs"], 10)
        self.assertEqual(scores["short"]["runs"], 4)
        self.assertEqual(scores["all"]["runs"], 14)
        self.assertAlmostEqual(scores["code"]["decode_tps"], 75)
        self.assertAlmostEqual(scores["long"]["decode_tps"], 100 / 1.1)
        self.assertAlmostEqual(scores["short"]["decode_tps"], 100)

    def test_changed_input_or_order_requires_new_version(self):
        with tempfile.TemporaryDirectory() as out:
            f = Path(out) / "changed.json"
            for change in ("order", "tool", "sampling"):
                suite = copy.deepcopy(self.suite)
                if change == "order":
                    suite["order"].reverse()
                elif change == "tool":
                    suite["requests"]["code"]["tools"].pop()
                else:
                    suite["requests"]["code"]["temperature"] = .7
                f.write_text(json.dumps(suite))
                with self.assertRaises(ValueError):
                    bench.load_suite(f)

    def test_reject_partial_cached_or_invalid_results(self):
        with self.assertRaises(ValueError):
            bench.summarize(self.suite, self.rows[:-1])
        for key, value in [("cached", 1), ("greedy", False), ("ctx", 8192),
                           ("decode_tps", float("nan")), ("speculation", "off")]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                bench.summarize(self.suite, rows)

    def test_a_paired_switch_may_differ_but_nothing_else(self):
        ref = bench.automatic(next(iter(json.loads((bench.ROOT / "baseline.json").read_bytes()).values())))
        off = copy.deepcopy(ref)
        off["settings"]["Serving settings"]["window_cache"] = False
        with self.assertRaisesRegex(ValueError, "Serving settings"):
            bench.compare(off, ref)
        bench.compare(off, ref, ("window_cache",))
        off["settings"]["Serving settings"]["gpu_sampling"] = False
        with self.assertRaisesRegex(ValueError, "Serving settings"):
            bench.compare(off, ref, ("window_cache",))

    def test_settings_come_from_the_worker_that_served(self):
        row = {k: 1 for k in bench.SETTINGS}
        attempts = [(True, "first"), (False, "last")]
        with tempfile.TemporaryDirectory() as out:
            log = Path(out) / "worker.log"
            log.write_text("GPU | gfx1201 wave32 | HIP 1\n" + "".join(
                f'Kernel settings {json.dumps({"id": name})}\nServing settings {json.dumps({"rolling_experts": on})}\n'
                for on, name in attempts), encoding="utf8")
            found = bench.configuration(log, [row])
        self.assertEqual(found["Kernel settings"], {"id": "last"})
        self.assertEqual(found["Serving settings"], {"rolling_experts": False})

    def test_the_kernels_of_a_series_come_from_settings_and_requests(self):
        cases = [  # q8_prompt of the settings (absent without a value), kernels of the requests, result
            ({}, [None, None], "q8"), ({}, ["fp16", "fp16"], None), ({}, ["q8", None], "q8"),
            (dict(q8_prompt=True), ["q8", "q8"], "q8"), (dict(q8_prompt=False), ["fp16", "fp16"], "fp16"),
            (dict(q8_prompt=True), ["q8", None], None), (dict(q8_prompt=True), [None, None], None),
            (dict(q8_prompt=True), ["q8", "fp16"], None), (dict(q8_prompt=True), ["fp16", "fp16"], None),
            (dict(q8_prompt=False), ["q8", "q8"], None), (dict(q8_prompt=False), ["fp32", "fp32"], None),
            (None, ["fp16", "fp16"], "fp16"), (None, [None, None], "q8"), (None, ["fp16", None], None),
            (dict(q8_prompt=None), [None, None], None), (dict(q8_prompt=0), ["fp16", "fp16"], None),
            (dict(q8_prompt=1), ["q8", "q8"], None), (dict(q8_prompt="false"), ["q8", "q8"], None),
            ({}, [["q8"], ["q8"]], None), ({}, [], None)]
        for settings, named, expected in cases:
            rows = [{} if name is None else dict(prompt_kernels=name) for name in named]
            lines = [] if settings is None else ["Kernel settings {}", "Kernel settings " + json.dumps(settings)]
            lines += ["Metrics " + json.dumps(row) for row in rows]
            with self.subTest(settings=settings, named=named):
                for call in (lambda: bench.api.prompt_kernels(settings, rows), lambda: bench.api.logged_kernels(lines)):
                    if expected:
                        self.assertEqual(call(), expected)
                    else:
                        with self.assertRaisesRegex(ValueError, "prompt kernels"):
                            call()

    def test_a_record_needs_one_kind_of_prompt_kernels(self):
        ref = bench.automatic(next(iter(json.loads((bench.ROOT / "baseline.json").read_bytes()).values())))
        settings = ref["settings"]
        for row in self.rows:
            row.update({k: settings[k] for k in bench.SETTINGS}, prompt_kernels="fp16",
                       prefill_ple_wait_s=0, startup_min_gpu_gb_s=500)
        with tempfile.TemporaryDirectory() as out:
            log, model = Path(out) / "worker.log", Path(out) / "x.spud"
            model.write_bytes(b"SPUDPACK" + bytes(24) + bytes.fromhex(ref["manifest"]))
            def record(**kernels):
                logged = dict(settings["Kernel settings"], **kernels)
                log.write_text(f'{settings["device"]} | HIP 1\nKernel settings {json.dumps(logged)}\n'
                               f'Serving settings {json.dumps(settings["Serving settings"])}\n', encoding="utf8")
                return bench.record(self.suite, model, model, log, ref["digests"], self.rows)
            self.assertEqual(record()["settings"], settings)
            with self.assertRaisesRegex(ValueError, "kernel settings"):
                record(q8_prompt=True)
            self.rows[2]["prompt_kernels"] = "q8"
            with self.assertRaisesRegex(ValueError, "mixed or unknown"):
                record()

    def test_the_exporter_accepts_a_cache_trial_and_nothing_else(self):
        ref = bench.automatic(next(iter(json.loads((bench.ROOT / "baseline.json").read_bytes()).values())))
        self.assertTrue(bench.cache_enabled(ref["settings"], []))
        rows = []
        for pair, side in report.series(3):
            row = dict(copy.deepcopy(ref), pair=pair, side=side, window_cache=side == "B")
            row["settings"]["Serving settings"]["window_cache"] = side == "B"
            rows.append(row)
        with tempfile.TemporaryDirectory() as out:
            def export():
                (Path(out) / "runs.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
                return list(report.everyday(Path(out), "residency"))
            self.assertEqual([r["window_cache"] for r in export()], [int(s == "B") for _, s in report.series(3)
                                                                     for _ in range(4)])
            # Reversed arms are consistent, but not the trial.
            for row in rows:
                row["window_cache"] = row["settings"]["Serving settings"]["window_cache"] = row["side"] == "A"
            with self.assertRaisesRegex(ValueError, "window cache"):
                export()
            # Neither are two equal arms, once the runner says what it ran.
            for row in rows:
                row["window_cache"] = row["settings"]["Serving settings"]["window_cache"] = True
            self.assertEqual(len(export()), 24)
            for row in rows:
                row["cache_trial"] = True
            with self.assertRaisesRegex(ValueError, "window cache"):
                export()
            for mark in (dict(cache_trial=False), {}):
                rows[0] = {k: v for k, v in rows[0].items() if k != "cache_trial"} | mark
                with self.assertRaisesRegex(ValueError, "mixed trials"):
                    export()
            rows[0]["cache_trial"] = True
            for row in rows:
                row["window_cache"] = row["settings"]["Serving settings"]["window_cache"] = row["side"] == "B"
            self.assertEqual(len(export()), 24)
            serving = rows[3]["settings"]["Serving settings"]
            for key, message in (("window_cache", "window cache"), ("gpu_sampling", "settings")):
                serving[key] = not serving[key]
                with self.assertRaisesRegex(ValueError, message):
                    export()
                serving[key] = not serving[key]

    def test_only_builds_that_take_a_value_switch_the_cache_off(self):
        for usage, flags in (("--window-cache[=<BOOL>]", ["--window-cache=false"]), ("--window-cache\n", [])):
            with patch.object(paired.subprocess, "run") as run:
                run.return_value.stdout = usage
                self.assertEqual(paired.window_cache_flags("spud.exe", "A"), flags)
                self.assertEqual(paired.window_cache_flags("spud.exe", "B"), ["--window-cache"])

    def test_reference_is_comparable_only_for_matching_runs(self):
        refs = json.loads((bench.ROOT / "baseline.json").read_bytes())
        self.assertEqual(len(refs), 2)
        for manifest, ref in refs.items():
            self.assertEqual(manifest, ref["manifest"])
            current = bench.automatic(ref)
            self.assertNotEqual(current["digests"], ref["digests"])
            self.assertEqual(len(current["digests"]), len(ref["digests"]))
            for name, entry in (("fp16", current), ("q8", ref)):
                logged = {"Kernel settings": dict(q8_prompt=name == "q8")}
                self.assertEqual(bench.expected(ref, bench.prompt_kernels([dict(prompt_kernels=name)] * 2, logged)), entry)
            self.assertEqual(bench.prompt_kernels([{}], {"Kernel settings": {}}), "q8")
            for logged, rows in ((False, [dict(prompt_kernels="fp16"), {}]), (False, [dict(prompt_kernels="fp32")]),
                                 # A worker that logs the switch names the kernels of every request.
                                 (True, [dict(prompt_kernels="q8"), {}]), (True, [{}])):
                with self.assertRaisesRegex(ValueError, "mixed or unknown prompt kernels"):
                    bench.prompt_kernels(rows, {"Kernel settings": dict(q8_prompt=logged)})
            for usage, command, digests, passes in (
                    ("--q8-prompt\n", [], current["digests"], True), ("--q8-prompt\n", [], ref["digests"], False),
                    ("--q8-prompt\n", ["--q8-prompt"], ref["digests"], True), ("", [], ref["digests"], True),
                    ("--q8-prompt\n", ["--q8-prompt"], current["digests"], False)):
                with patch.object(bench.subprocess, "run") as run:
                    run.return_value.stdout = usage
                    if passes:
                        bench.require_current("spud.exe", command, ref, digests)
                    else:
                        with self.assertRaisesRegex(ValueError, "prompt kernels"):
                            bench.require_current("spud.exe", command, ref, digests)
            self.assertTrue(current["settings"]["Serving settings"]["window_cache"])
            with self.assertRaisesRegex(ValueError, "digests"):
                bench.compare(current, ref)
            with self.assertRaisesRegex(ValueError, "automatic settings"):
                bench.compare(dict(current, digests=ref["digests"]), ref)
            self.assertEqual(ref["suite"], bench.SUITE_DIGEST)
            self.assertEqual(len(ref["digests"]), len(self.rows))
            self.assertEqual(ref["scores"]["long"]["intervals"], 2550)
            for key in ("manifest", "suite", "digests", "settings", "scores"):
                bad = copy.deepcopy(ref)
                if key == "settings":
                    bad[key]["gpu_experts"] += 1
                elif key == "scores":
                    bad[key]["all"]["intervals"] -= 1
                else:
                    bad[key] = None
                with self.assertRaises(ValueError):
                    bench.compare(bad, ref)


if __name__ == "__main__":
    unittest.main()

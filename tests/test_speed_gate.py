"""The reference only moves after a confirmed change and a successful cold long check."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from contextlib import nullcontext
import json

import bench_long_tasks as runner

from speed_gate import TASKS, evaluate, load, sample, save, summary, validated


def quick():
    return {name: dict(model="mock", profile_key="auto", exe_sha256="v1", input_sha256=name,
                       output_limit=128, request_sha256="body-"+name,
                       timings=dict(prefill_tps=1000, decode_tps=100),
                       worker=dict(ttft_s=1.2, prompt=1500, generated=128, cached=0)) for name in TASKS}


def long(round_id):
    return dict(round=round_id, model="mock", profile_key="auto", exe_sha256="v1",
                worker=dict(prompt=70000, cached=0), score=dict(exact=True), finish="stop")


class SpeedGate(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.state = self.out / "reference.json"
        self.original = validated(summary(quick()), long(2))
        save(self.state, self.original)

    def test_accumulates_and_rechecks_only_the_affected_task(self):
        for pct in [2, 4, 6, 8, 9.99, 10]:
            rows = quick()
            rows["story"]["timings"]["decode_tps"] += pct
            repeat = Mock(side_effect=rows.__getitem__)
            verify = Mock(side_effect=long)
            evaluate(self.state, self.out, rows, repeat, verify)
            if pct < 10:
                repeat.assert_not_called()
                verify.assert_not_called()
                self.assertEqual(load(self.state), self.original)
            else:
                repeat.assert_called_once_with("story")
                verify.assert_called_once_with(3)
                self.assertEqual(load(self.state)["round"], 3)
        self.assertEqual(load(self.state)["tasks"]["story"]["decode_tps"], 110)
        repeat.reset_mock()
        verify.reset_mock()
        evaluate(self.state, self.out, rows, repeat, verify)
        repeat.assert_not_called()
        verify.assert_not_called()

    def test_ttft_is_lower_better_and_a_spike_does_not_advance(self):
        rows = quick()
        rows["math"]["worker"]["ttft_s"] = 1.08
        verify = Mock(side_effect=long)
        evaluate(self.state, self.out, rows, quick().__getitem__, verify)
        verify.assert_not_called()
        evaluate(self.state, self.out, rows, rows.__getitem__, verify)
        verify.assert_called_once_with(3)
        self.assertEqual(load(self.out / "gate.json")["gains"], ["math.ttft_s"])

    def test_one_slowdown_cannot_be_hidden_by_other_gains(self):
        rows = quick()
        rows["story"]["timings"]["prefill_tps"] = 1500
        rows["math"]["worker"]["ttft_s"] = 1.32
        rows["code"]["timings"]["decode_tps"] = 90
        verify = Mock(side_effect=long)
        with self.assertRaisesRegex(ValueError, "regression"):
            evaluate(self.state, self.out, rows, rows.__getitem__, verify)
        self.assertEqual(load(self.out / "gate.json")["regressions"], ["math.ttft_s", "code.decode_tps"])
        self.assertEqual(load(self.state), self.original)
        verify.assert_not_called()

    def test_wrong_or_incomplete_long_result_keeps_reference(self):
        rows = quick()
        rows["code"]["timings"]["prefill_tps"] = 1100
        for patch in [dict(round=6), dict(exe_sha256="stale"), dict(finish="length"),
                      dict(score=dict(exact=False)), dict(worker=dict(prompt=65536, cached=0)),
                      dict(worker=dict(prompt=70000, cached=2))]:
            with self.assertRaises(ValueError):
                evaluate(self.state, self.out, rows, rows.__getitem__, lambda n: dict(long(n), **patch))
            self.assertEqual(load(self.state), self.original)
        fresh = self.out / "empty.json"
        evaluate(fresh, self.out, rows, Mock(), long)
        self.assertEqual(load(fresh)["round"], 1)

    def test_runner_reuses_the_live_worker_on_confirmed_gain(self):
        cli = self.out / "binary"
        cli.write_bytes(b"test")
        model = Path("mock")
        saved = dict(profile_status="applied", settings=dict(ctx=262144), profile_key="auto", speculation="off")
        candidates = quick()
        candidates["story"]["timings"]["decode_tps"] = 115
        old = quick()
        for row in old.values():
            row["input_sha256"] = runner.digest([0] * 1500)
        save(self.state, validated(summary(old), long(2)))
        live = Mock()
        first = quick()["story"]
        batch = [first, *candidates.values(), candidates["story"]]
        for row in batch:
            row.update(finish="length")
            row["worker"]["speculation"] = "off"

        def verify(cli, model, family, out, rnd, handle, *args):
            self.assertIs(handle, live)
            return dict(long(rnd), exe_sha256=runner.sha256(cli.read_bytes()).hexdigest())

        with patch.object(runner, "tokens", return_value=[0]*1500), \
                patch.object(runner.subprocess, "check_output", return_value=json.dumps(saved)), \
                patch.object(runner, "open_worker", return_value=nullcontext(live)) as opened, \
                patch.object(runner, "startup"), patch.object(runner, "check_mode"), \
                patch.object(runner, "measure", side_effect=[(r, "") for r in batch]) as measures, \
                patch.object(runner.holdout, "prepare"), \
                patch.object(runner.holdout, "run_live", side_effect=verify) as check:
            runner.run(cli, model, "Dense", self.out, "spud", [], gate=self.state)
        opened.assert_called_once()
        self.assertEqual(measures.call_count, 5)
        check.assert_called_once()
        self.assertEqual(load(self.state)["round"], 3)

    def test_reject_incomparable_probes(self):
        for key, value in [("profile_key", "other"), ("input_sha256", "bad"), ("request_sha256", "bad")]:
            rows = quick()
            rows["story"][key] = value
            with self.assertRaises(ValueError):
                evaluate(self.state, self.out, rows, Mock(), Mock())
        for key, value in [("cached", 1), ("ttft_s", float("nan")), ("generated", 127)]:
            row = quick()["math"]
            row["worker"][key] = value
            with self.assertRaises(ValueError):
                sample(row)


if __name__ == "__main__":
    unittest.main()

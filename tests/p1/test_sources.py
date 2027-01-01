"""Offline checks for paired source audit and authenticated replay."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_dynamic_experts as replay
import report_sources as report


class Sources(unittest.TestCase):
    def matrix(self):
        rows = []
        for mode, source, label in report.pairs(5):
            mtp = mode == "mtp-2"
            sha, n = report.BASELINE if mtp else ("b" * 64, 120)
            turn = dict.fromkeys(report.TURN, 1.0)
            if mtp:
                turn.update(dict.fromkeys(report.MTP, 2.0), accepted=[1, 2, 3])
            turn.update(sha256=sha, generated=n, min_dxgi_margin=1, min_host_free=2048 << 20)
            rows.append(dict(label=label, mode=mode, source=source, warmup="a", owners={}, reserved={},
                             binary_sha256="x", cold=dict(turn, cached=0), retry=dict(turn, cached=69998),
                             **dict.fromkeys(report.START, 1.0 if source == "v2" else 2.0)))
        return rows

    def test_pair_order_and_per_mode_baseline(self):
        rows = self.matrix()
        summary = report.audit(rows)
        self.assertEqual(summary["paired"]["off/startup/ready_s"]["gguf_minus_v2"], [1] * 5)
        for broken in [rows[:-1], rows[::-1], rows[:4]]:
            with self.assertRaises(ValueError):
                report.audit(broken)
        for key, value in [("owners", {"pinned": 1}), ("warmup", "changed"),
                           ("binary_sha256", "changed")]:
            broken = self.matrix()
            broken[2][key] = value
            with self.assertRaises(ValueError):
                report.audit(broken)
        for key, value in [("cached", 0), ("sha256", "changed"), ("min_dxgi_margin", -1)]:
            broken = self.matrix()
            broken[-1]["retry"][key] = value
            with self.assertRaises(ValueError):
                report.audit(broken)

    def test_a_paired_series_takes_one_pack(self):
        from bench_sources import check
        for name in replay.ANSWERS.values():
            rows = self.matrix()
            for row in rows:
                if row["mode"] == "mtp-2":
                    row["reference"] = name
            if name == "UD-Q4_K_XL q8":
                for i, row in enumerate(rows):
                    check(rows[:i], row)
                report.audit(rows)
            else:
                with self.assertRaisesRegex(ValueError, "UD-Q4_K_XL"):
                    check([], rows[0])

    def test_the_report_reads_the_kernels_from_every_worker_log(self):
        import runpy
        script = Path(report.__file__)
        q8, fp16 = (True, "q8"), (False, "fp16")
        for switch, named, valid in (q8 + (True,), fp16 + (False,), (True, None, False), (None, None, True)):
            rows = self.matrix()
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                for row in rows:
                    row["common"] = [*report.COMMON, "--q8-prompt"]
                    # Only the last worker differs from the others.
                    logged, name = (switch, named) if row is rows[-1] else q8
                    settings = {} if logged is None else dict(q8_prompt=logged)
                    turns = [dict(turn, prefill_ple_jobs=[], prefill_ple_pages=0,
                                  **({} if name is None else dict(prompt_kernels=name)))
                             for turn in ({}, row["cold"], row["retry"])]
                    (folder / row["label"]).mkdir()
                    (folder / row["label"] / "worker.log").write_text("\n".join(
                        ["Kernel settings " + json.dumps(settings)] + ["Metrics " + json.dumps(t) for t in turns]),
                        encoding="utf8")
                runs, out = folder / "runs.jsonl", folder / "out.json"
                runs.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
                with self.subTest(switch=switch, named=named), patch("sys.stdout"), \
                        patch.object(sys, "argv", [str(script), str(runs), str(out)]):
                    if valid:
                        runpy.run_path(str(script), run_name="__main__")
                    else:
                        with self.assertRaisesRegex(ValueError, "prompt kernels"):
                            runpy.run_path(str(script), run_name="__main__")
                    self.assertEqual(out.exists(), valid)

    def test_the_report_names_the_flags_that_ran(self):
        rows = self.matrix()
        self.assertEqual(report.audit(rows)["flags"], report.COMMON)
        ran = [*report.COMMON, "--q8-prompt"]
        for row in rows:
            row["common"] = ran
        self.assertEqual(report.audit(rows)["flags"], ran)
        del rows[3]["common"]
        with self.assertRaises(ValueError):
            report.audit(rows)
        # A series from before the field can be extended with the same flags.
        for row in rows[:12]:
            row.pop("common", None)
        for row in rows[12:]:
            row["common"] = list(report.COMMON)
        self.assertEqual(report.audit(rows)["flags"], report.COMMON)

    def test_a_worker_records_its_common_flags(self):
        from argparse import Namespace
        import bench_sources
        args = Namespace(cli="spud", pack=Path("x.spud"), out=Path(tempfile.mkdtemp()), allocations=True)
        self.addCleanup(shutil.rmtree, args.out)
        logged = dict(owners=dict(gpu_fixed=1), reserved=dict(gpu_required=1), verify_s=1, load_and_probe_s=1,
                      elapsed_s=1, min_gpu_gb_s=1)
        with patch.object(bench_sources, "recorded_kernels", return_value=["--q8-prompt"]), \
                patch.object(bench_sources, "record", return_value=logged), \
                patch.object(bench_sources, "server") as server:
            server.return_value.__enter__.return_value = (1, "key")
            result = bench_sources.worker(args, "a", "v2", "off", gpu_experts=2048)
        command = server.call_args[0][0]
        self.assertEqual(result["common"][-1], "--q8-prompt")
        self.assertIn("2048", result["common"])
        self.assertEqual(command[-len(result["common"]):], result["common"])

    def test_health_uses_same_key_as_stream_and_checks_status(self):
        from argparse import Namespace
        opts = Namespace(plain=True, port=0, log=None)
        with patch.object(replay.http.client, "HTTPConnection") as client, \
                patch.dict(os.environ, SPUD_API_KEY="fixture"), patch.object(replay, "streaming") as stream:
            response = BytesIO(json.dumps(dict(status="ok", busy=False, queued=0)).encode())
            response.status = 200
            client.return_value.getresponse.return_value = response
            stream.return_value = [dict(choices=[dict(delta=dict(content="test"), finish_reason="stop")],
                                        usage=dict(prompt_tokens=69999), timings=dict(speculation="off"))]
            replay.replay(opts, {})
            client.return_value.request.assert_called_with("GET", "/health", headers={"Authorization": "Bearer fixture"})
            stream.assert_called_once_with(0, "fixture", {})
            response.status = 401
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                replay.replay(opts, {})

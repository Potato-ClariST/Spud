"""CPU-only checks for check_long_context placement controls."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_long_context as replay


class Placement(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(cli="spud", model="model.spud", trust_verified=True,
                                    profile_environment="p0-test", experts=None, fixed_tile=None)
        self.profile = dict(profile_key="a" * 64, profile_status="applied", environment="p0-test",
                            effective_gpu_experts=2450, speculation="mtp-2",
                            settings=dict(ctx=262144, kv_v="q8", prefill_chunk=2048, gpu_experts=2450,
                                          threads=6, ple_queue_depth=4, host_headroom_mib=2048))

    def test_fixed_and_automatic_controls(self):
        self.assertEqual(replay.placement_flags(2700, 4096),
                         ["--prefill-chunk", "4096", "--gpu-experts", "2700"])
        self.assertEqual(replay.placement_flags(2700, None),
                         ["--auto-prefill", "--auto-gpu-experts", "2700"])
        for tile in (512, 1024, 2048):
            row = dict(prefill_tile=tile, gpu_experts=2400)
            self.assertTrue(replay.placement_matches(row, 2400, tile))
            self.assertFalse(replay.placement_matches(row, 2400, None))
            self.assertFalse(replay.placement_matches(row, 2400, 4096))
        for tile, experts, fixed, automatic in [(4096, 2700, True, True), (4096, 2500, False, True),
                                                (8192, 2700, False, True), (4096, 2800, False, False),
                                                (2048, 2700, False, False)]:
            row = dict(prefill_tile=tile, gpu_experts=experts)
            self.assertEqual(replay.placement_matches(row, 2700, 4096), fixed)
            self.assertEqual(replay.placement_matches(row, 2700, None), automatic)

    def test_profile_command_and_read_only_preflight(self):
        self.assertEqual(replay.serve_command(self.args)[6:],
                         ["--no-auto-tune", "--trust-verified", "--environment", "p0-test"])
        self.args.q8_prompt = True
        self.assertIn("--q8-prompt", replay.serve_command(self.args))
        self.args.q8_prompt = False
        with patch.object(subprocess, "check_output", return_value=json.dumps(self.profile)) as run:
            self.assertEqual(replay.saved_profile(self.args), self.profile)
            run.assert_called_once_with(["spud", "optimize", "--model", "model.spud",
                                         "--environment", "p0-test", "--show"], timeout=90)
            for change in (dict(profile_status="default"), dict(profile_status="replanned"),
                           dict(environment="other"), dict(effective_gpu_experts=2400),
                           dict(settings=dict(self.profile["settings"], kv_v="q4"))):
                run.return_value = json.dumps(dict(self.profile, **change))
                with self.assertRaises(ValueError):
                    replay.saved_profile(self.args)
            run.side_effect = subprocess.CalledProcessError(1, "optimize --show")
            with patch.object(replay.api, "server") as server, self.assertRaises(subprocess.CalledProcessError):
                replay.measure(self.args, "32k-parcel", 32768, {}, [])
            server.assert_not_called()

    def test_every_request_runs_the_logged_prompt_kernels(self):
        row = dict(prompt=131072, generated=6, ctx=262144, limit=128, greedy=True, thinking=False, kv_k="q8", kv_v="q8",
                   speculation="mtp-2", elastic=True, mtp=dict(vocab_policy="adaptive"), min_host_free=2,
                   host_headroom=1, min_dxgi_margin=1, prefill_tile=8192, gpu_experts=2700)

        def measure(logged, *kernels, q8=False):
            args = MagicMock(profile_environment=None, ctx=262144, experts=2700, fixed_tile=8192, q8_prompt=q8,
                             exact_scores=False, replay_delta=False, prefill_loan=False, legacy_rdna4=False,
                             wmma_scores=False, trust_verified=False, check_bandwidth=False)
            args.cli.read_bytes.return_value = b"cli"
            settings = dict(rdna4=True, wmma_scores=True, **({} if logged is None else dict(q8_prompt=logged)))
            logs, frames = ["Kernel settings " + json.dumps(settings)], []
            for cached, mode in zip((0, 131071), kernels, strict=True):
                metrics = dict(row, cached=cached, **({} if mode is None else dict(prompt_kernels=mode)))
                logs.append(logs[-1] + "\nMetrics " + json.dumps(metrics))
                usage = dict(prompt_tokens=131072, completion_tokens=6, prompt_tokens_details=dict(cached_tokens=cached))
                choice = dict(delta=dict(content="123456"), finish_reason="stop")
                frames.append([dict(usage=usage, timings=dict(prefill_tps=100), choices=[choice])])
            args.out.__truediv__.return_value.read_text.side_effect = logs
            with patch.object(replay.api, "server") as server, \
                    patch.object(replay.api, "streaming", side_effect=frames):
                server.return_value.__enter__.return_value = (1, "key")
                return replay.measure(args, "128k-parcel", 131072, {}, ["123456"])

        measure(False, "fp16", "fp16")
        measure(True, "q8", "q8", q8=True)
        measure(None, None, None)
        for logged, kernels, q8 in ((False, ("fp16", "q8"), False), (True, ("q8", "fp16"), True),
                                    (True, ("q8", "q8"), False), (False, ("fp16", "fp16"), True),
                                    (True, ("q8", None), True), (True, (None, None), True)):
            with self.subTest(logged=logged, kernels=kernels), self.assertRaises(ValueError):
                measure(logged, *kernels, q8=q8)

    def test_smaller_capacity_must_retain_the_whole_request(self):
        self.assertEqual([replay.prompt_tokens(k) for k in (32, 128, 256)], [32768, 131072, 262016])
        replay.check_capacity(262144, [32, 128, 256], "saved")
        replay.check_capacity(32896, [32], None)
        for cap, sizes, profile in ((32895, [32], None), (65536, [32, 128], None),
                                    (65536, [32], "saved"), (1048577, [256], None)):
            with self.assertRaises(ValueError):
                replay.check_capacity(cap, sizes, profile)
        self.args.profile_environment = None
        self.args.ctx, self.args.fixed_tile, self.args.experts = 65536, 2048, 4800
        self.args.legacy_rdna4 = self.args.wmma_scores = self.args.exact_scores = False
        cmd = replay.serve_command(self.args)
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "65536")

    def test_profile_evidence_and_reload_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            raw = json.dumps(self.profile).encode()
            path.write_bytes(raw)
            profile = dict(self.profile, profile_path=str(path))
            lines = ["Using mtp-2 profile with 2450 GPU experts"]
            kernels = dict(wide_experts=True, stage_16=True)
            self.assertEqual(replay.check_profile_startup(profile, lines, kernels),
                             dict(profile_key="a" * 64, profile_sha256=hashlib.sha256(raw).hexdigest()))
            with self.assertRaises(ValueError):
                replay.check_profile_startup(profile, lines, dict(wide_experts=False, stage_16=False))
            for log in ([], ["Ignoring invalid placement profile"] + lines,
                        lines + ["Using mtp-2 profile with 2300 GPU experts"]):
                with self.assertRaises(ValueError):
                    replay.check_profile_startup(profile, log, kernels)
            path.write_text(json.dumps(dict(self.profile, profile_key="b" * 64)), encoding="utf8")
            with self.assertRaises(ValueError):
                replay.check_profile_startup(profile, lines, kernels)

    def test_profile_placement_matches_all_recorded_fields(self):
        row = dict(prefill_tile=2048, gpu_experts=2450, threads=6, ple_queue_depth=4, host_headroom=2048 << 20)
        self.assertTrue(replay.placement_matches(row, None, None, self.profile))
        for key in row:
            changed = dict(row, **{key: row[key] - 1})
            self.assertFalse(replay.placement_matches(changed, None, None, self.profile), key)


if __name__ == "__main__":
    unittest.main()

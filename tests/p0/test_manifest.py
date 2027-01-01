"""Run with python -B -m unittest discover -s tests/p0 -p test_manifest.py."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import manifest


class ReplayManifest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.name = "256k-multi"
        self.prompt = manifest.CASES[self.name]
        body = dict(messages=[dict(role="user", content="private prompt\n測試")], temperature=0,
                    reasoning_effort="off", stream=True, max_tokens=128)
        expected = ["111111", "222222", "333333", "444444", "555555"]
        self.request = dict(body=body, expected=expected, prompt=self.prompt, request_sha256=manifest.digest(body))
        row = dict(cached=0, generated=128, ctx=262144, prompt=self.prompt, limit=128, greedy=True,
                   thinking=False, kv_k="q8", kv_v="q8", speculation="mtp-2", elastic=True,
                   mtp=dict(vocab_policy="adaptive"), prefill_tile=8192, gpu_experts=2700,
                   threads=8, ple_queue_depth=16, host_headroom=1, min_host_free=2, min_dxgi_margin=0,
                   output=" ".join(expected) + "\nprivate reply", hits=5, found=expected, exact=True,
                   choices_sha256="c" * 64)
        self.result = dict(case=self.name, binary_sha256="b" * 64, expected=expected,
                           model=r"C:\Users\private\UD-IQ4_XS-Q8.spud", request_sha256=manifest.digest(body),
                           command=["--environment", "private"], cold=row, retry=dict(row, cached=self.prompt - 1),
                           same_choices=True, same_output=True)

    def snapshot(self):
        for suffix, obj in [("request.json", self.request), ("json", self.result)]:
            (self.root / f"{self.name}.{suffix}").write_text(json.dumps(obj), encoding="utf8")
        return manifest.build(self.root, self.root, [self.name])

    def test_portable_snapshot(self):
        self.assertEqual(self.prompt, 262016)
        log = ['private | gfx1201 wave32 | HIP 123', 'Kernel settings {"rdna4":true,"private":"data"}']
        log += ["Metrics " + json.dumps(self.result[k]) for k in ("cold", "retry")]
        (self.root / f"{self.name}.log").write_text("\n".join(log), encoding="utf8")
        data = self.snapshot()
        self.assertEqual(data, self.snapshot())
        self.assertNotIn("private", json.dumps(data))
        self.assertNotIn("111111", json.dumps(data))
        self.assertIsNone(data["provenance"]["reported_commit"])
        record = data["cases"][self.name]
        self.assertEqual(record["log"]["arch"], "gfx1201")
        self.assertEqual(record["log"]["kernel_flags"], {"rdna4": True})
        self.assertEqual(record["retry"]["cached"], 262015)
        self.result["cold"]["min_dxgi_margin"] = 1
        with self.assertRaisesRegex(ValueError, "worker metrics"):
            self.snapshot()

    def test_modified_prompt(self):
        self.request["body"]["messages"][0]["content"] += "x"
        with self.assertRaisesRegex(ValueError, "request digest"):
            self.snapshot()

    def test_requested_and_effective_placement(self):
        self.result["command"] += ["--auto-gpu-experts", "2850", "--auto-prefill", "--no-profile"]
        auto = self.snapshot()
        row = auto["cases"][self.name]
        self.assertEqual(row["requested"]["experts_mode"], "auto")
        self.assertEqual(row["requested"]["auto_gpu_experts"], 2850)
        self.assertEqual(row["settings"]["gpu_experts"], 2700)
        self.assertEqual(row["requested"]["prefill_mode"], "auto")
        self.result["command"] += ["--gpu-experts=2700", "--prefill-chunk", "8192"]
        fixed = self.snapshot()
        args = fixed["cases"][self.name]["requested"]
        self.assertEqual((args["experts_mode"], args["prefill_mode"]), ("fixed", "fixed"))
        self.assertEqual(manifest.compare(auto, fixed)["changed_fields"][self.name], ["requested"])
        self.assertNotIn("private", json.dumps(fixed))
        del self.result["command"]
        self.assertIsNone(self.snapshot()["cases"][self.name]["requested"])

    def test_invalid_result(self):
        original = self.result
        for field, value in (("output", "wrong"), ("cached", 0), ("choices_sha256", "a" * 64),
                             ("choices_sha256", "bad"), ("gpu_experts", 1), ("min_host_free", 0)):
            with self.subTest(field=field, value=value):
                self.result = copy.deepcopy(original)
                self.result["retry"][field] = value
                with self.assertRaises(ValueError):
                    self.snapshot()

    def test_matching_profile_and_fixed_flags(self):
        self.result.update(profile_sha256="f" * 64, command=["--no-auto-tune"])
        flags = self.snapshot()["cases"][self.name]["requested"]
        self.assertEqual(flags["experts_mode"], "profile")
        self.result["command"] += ["--gpu-experts", "2700"]
        with self.assertRaisesRegex(ValueError, "overrides"):
            self.snapshot()
        del self.result["profile_sha256"]
        self.result["command"] += ["--prefill-chunk", "4096"]
        with self.assertRaisesRegex(ValueError, "lock"):
            self.snapshot()

    def test_the_prompt_kernels_are_part_of_the_evidence(self):
        def run(kernels, logged=None, flag=False):
            self.result["command"] = ["--no-profile"] + ["--q8-prompt"] * flag
            for key in ("cold", "retry"):
                self.result[key].pop("prompt_kernels", None)
                if kernels:
                    self.result[key]["prompt_kernels"] = kernels
            log = ["Kernel settings " + json.dumps(dict(rdna4=True) if logged is None else
                                                   dict(rdna4=True, q8_prompt=logged))]
            log += ["Metrics " + json.dumps(self.result[k]) for k in ("cold", "retry")]
            (self.root / f"{self.name}.log").write_text("\n".join(log), encoding="utf8")
            return self.snapshot()
        old, q8, fp16 = run(None), run("q8", True, True), run("fp16", False)
        self.assertEqual(manifest.compare(old, q8)["changed_fields"][self.name], [])
        self.assertEqual(manifest.compare(old, fp16)["changed_fields"][self.name], ["prompt_kernels"])
        self.assertEqual(manifest.compare(fp16, q8)["changed_fields"][self.name], ["prompt_kernels"])
        for bad in (("fp16", True), ("q8", False), ("fp16", False, True), ("fp32", False), ("q8", True),
                    ("fp16", None, True), (None, True, True)):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "prompt kernels"):
                run(*bad)
        # The log itself names the kernels of both requests.
        run("fp16", False)
        log = self.root / f"{self.name}.log"
        text = log.read_text(encoding="utf8")
        log.write_text("".join(text.rsplit(', "prompt_kernels": "fp16"', 1)), encoding="utf8")
        self.assertNotEqual(log.read_text(encoding="utf8"), text)
        with self.assertRaisesRegex(ValueError, "worker metrics differ"):
            self.snapshot()
        self.result["retry"]["prompt_kernels"] = "q8"
        self.result["cold"]["prompt_kernels"] = "fp16"
        with self.assertRaisesRegex(ValueError, "prompt kernels"):
            self.snapshot()

    def test_compare_different_build(self):
        baseline = self.snapshot()
        self.assertIsNone(baseline["cases"][self.name]["log"])
        self.result["binary_sha256"] = "d" * 64
        for key in ("cold", "retry"):
            self.result[key]["gpu_experts"] -= 100
        delta = manifest.compare(baseline, self.snapshot())
        self.assertTrue(delta["provenance_changed"])
        self.assertEqual(delta["changed_fields"], {self.name: ["settings"]})
        for key in ("cold", "retry"):
            self.result[key]["output"] += "!"
        with self.assertRaisesRegex(ValueError, "output differs"):
            manifest.compare(baseline, self.snapshot())


if __name__ == "__main__":
    unittest.main()

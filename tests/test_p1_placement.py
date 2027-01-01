import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from bench_spud_long import check_mode, startup


class Placement(unittest.TestCase):
    def test_expected_live_count(self):
        settings = dict(gpu_experts=1472, ctx=262144)
        saved = dict(settings=settings, profile_status="applied", speculation="mtp-2")
        worker = SimpleNamespace(log=Mock())
        for planned, wrong in ((1472, 2465), (2465, 1472)):
            if planned != settings["gpu_experts"]:
                saved["effective_gpu_experts"] = planned
            worker.log.read_text.return_value = f"Using mtp-2 profile with {planned} GPU experts"
            startup(worker, "Qwen4", saved)
            check_mode(dict(settings, speculation="mtp-2", gpu_experts=planned), "Qwen4", "mtp-2", saved)
            worker.log.read_text.return_value = f"Using mtp-2 profile with {wrong} GPU experts"
            with self.assertRaises(ValueError):
                startup(worker, "Qwen4", saved)
            with self.assertRaises(ValueError):
                check_mode(dict(settings, speculation="mtp-2", gpu_experts=wrong), "Qwen4", "mtp-2", saved)

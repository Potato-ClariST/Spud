"""Run with python -B -m unittest discover -s tests/p1. No binaries or model needed."""
import copy
import json
import unittest
from unittest.mock import patch

import plan


class Matrix(unittest.TestCase):
    def test_frozen_inputs_and_switches(self):
        cases = list(plan.cases())
        self.assertEqual(len({c.name for c in cases}), len(cases))
        self.assertEqual(sum(c.legacy is not None for c in cases), 11)
        self.assertTrue(any(c.host == 12288 and not c.fits for c in cases))
        with patch.object(plan.subprocess, "run") as run, patch.object(plan, "check_plan"):
            run.return_value.stdout = b"{}"
            for case in cases:
                for legacy in [False, True]:
                    plan.run("spud", "model", case, "env", legacy)
                    cmd = run.call_args.args[0]
                    self.assertEqual("--audit-memory" in cmd, not legacy)
                    self.assertEqual("--explain" in cmd, not legacy)
                    self.assertTrue({"--simulate-gpu-mib", "--simulate-host-mib", "--no-profile"} <= set(cmd))
                    self.assertEqual("--gpu-experts" in cmd, case.experts is not None)

    def test_audit_rejects_compensating_errors_and_missing_layers(self):
        keys = ["gpu_required", "host_required", "index", "verify_states"]
        audit = dict(matches=True, units="bytes", totals=dict.fromkeys(keys, 1),
                     deltas=dict.fromkeys(keys, 0), layers=[dict(layer=i) for i in range(40)])
        plan.check_audit(audit)
        for change in [dict(matches=False), dict(deltas={}), dict(layers=audit["layers"][:-1]),
                       dict(deltas=dict(audit["deltas"], index=1, verify_states=-1))]:
            with self.assertRaises(ValueError):
                plan.check_audit(dict(audit, **change))

    def test_loans_are_checked_as_views_of_existing_reservations(self):
        w = dict(working=dict(offset=0, bytes=16), mtp_tail=dict(offset=16, bytes=0),
                 expert_staging=dict(offset=16, bytes=8), routing=dict(offset=24, bytes=0),
                 quant=dict(offset=24, bytes=16), stage_slots=2, stage_slot_bytes=4)
        views = {name: dict(regions=1, region_bytes=16, protected_prefix=8, tail_offset=8,
                            alias_bytes_per_region=8, slots=1) for name in ("kv", "index", "working", "quant")}
        resources = dict(scope="placement_reservations", events_observed=False, gpu=dict(scratch=40),
                         host=dict(pinned_staging=8), balanced_loans=dict(extra_bytes=0, slot_bytes=8, views=views))
        shared = dict(resources=resources, workspace=w, measured_peaks=False)
        placement = dict(gpu_required=40, host_required=8, reserve=dict(gpu_scratch=40),
                         balance=dict(kv_slots=1, index_slots=1, scratch_slots=2))
        plan.check_resources(shared, placement)
        for item, key, value in [(views["index"], "protected_prefix", 9), (w["quant"], "offset", 23),
                                 (resources["balanced_loans"], "extra_bytes", 8), (resources["gpu"], "scratch", 48),
                                 (resources, "events_observed", True)]:
            with self.subTest(key=key), patch.dict(item, {key: value}), self.assertRaises(ValueError):
                plan.check_resources(shared, placement)

    def test_placement_comparison_rejects_unexpected_switches(self):
        case = plan.Case("fixed")
        old = {"placement": {"kernels": {"stream_experts": True}}}
        new = copy.deepcopy(old)
        plan.compare(case, new, old)
        for change in ({"stream_experts": False}, {"unknown": False}):
            changed = copy.deepcopy(new)
            changed["placement"]["kernels"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan.compare(case, changed, old)
            with self.assertRaises(ValueError):
                plan.compare(case, old, changed)

    def test_only_the_automatic_expert_split_may_move(self):
        old = dict(budget=dict(gpu_cap=100, host_available=75),
                   placement=dict(gpu_experts=2, cpu_experts=8, gpu_expert_bytes=20,
                                  gpu_required=100, host_required=80, host_deficit=5, reserve={"kv_q8": 1}))
        new = copy.deepcopy(old)
        new["budget"]["gpu_cap"] += 10
        new["placement"].update(gpu_experts=3, cpu_experts=7, gpu_expert_bytes=30,
                                gpu_required=110, host_required=70, host_deficit=0)
        auto = plan.Case("auto", experts=None)
        plan.compare(auto, new, old)
        with self.assertRaises(ValueError):
            plan.compare(plan.Case("fixed"), new, old)
        new["placement"]["reserve"]["kv_q8"] += 1
        with self.assertRaises(ValueError):
            plan.compare(auto, new, old)


if __name__ == "__main__":
    unittest.main()

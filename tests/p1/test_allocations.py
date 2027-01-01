"""Offline post-load accounting checks, run with unittest discovery in tests/p1."""
import json
import unittest
from unittest.mock import patch

import allocations as a


class AllocationChecks(unittest.TestCase):
    def setUp(self):
        exchange = 2 * a.ROW_BYTES
        self.owners = dict(gpu_fixed=500, host_experts=100, mapped_experts=60, pageable_experts=40,
                           mapped_mailbox=4, mapped_routing=6, mapped_total=70, pinned_exchange=exchange,
                           pinned_staging=10, pinned_only=exchange + 10, pinned_total=exchange + 80)
        overhead = 66163712 + 131 * a.MIB + 65536
        self.reserved = dict(gpu_required=500, host_required=exchange + 140, host_scratch=exchange + 30,
                             ple_cache_and_staging=10, expert_staging=10, server_overhead=overhead,
                             host_with_server=exchange + 140 + overhead)
        self.live = dict(dxgi_used=540, dxgi_budget=560, host_free=200, working_set=180,
                         private_bytes=210, process_peak_working_set=185, process_peak_commit=220)
        self.snapshot = dict(schema=1, units="bytes", scope="post_load", owners=self.owners,
                             reserved=self.reserved, observed=self.live, path="private")
        row = dict(gpu_allocated=500, host_experts=100, peak_dxgi=580, min_host_free=150,
                   min_dxgi_margin=4, host_headroom=120, peak_working_set=190, peak_commit=230,
                   prefill_tile=2, elastic=True, output="private")
        self.data = dict(binary_sha256="a" * 64, request_sha256="b" * 64, cold=row,
                         retry=dict(row, peak_dxgi=545), profile_key="private")
        rates = dict(min_gb_s=1, median_gb_s=2, max_gb_s=3)
        batch = dict(cpu_pinned_scan=rates, pinned_h2d=rates, pinned_d2h=rates, path="private")
        self.transfer = dict(samples=3, warmup=1, small=dict(batch, rows=1, bytes=a.ROW_BYTES),
                             large=dict(batch, rows=2, bytes=exchange))

    def lines(self):
        return ["Startup allocations " + json.dumps(self.snapshot),
                "Startup transfers " + json.dumps(self.transfer),
                *["Metrics " + json.dumps(self.data[key]) for key in ("cold", "retry")]]

    def test_public_fields_and_changing_dxgi(self):
        report = a.verify(self.data, self.lines())
        self.assertNotIn('"private"', json.dumps(report))
        self.assertEqual(report["owners"]["pinned_total"], 2 * a.ROW_BYTES + 80)
        self.assertEqual(report["retry"]["peak_dxgi"], 545)

    def test_pageable_exchange_does_not_claim_pinned_rates(self):
        self.owners.update(pageable_exchange=2 * a.ROW_BYTES, pinned_exchange=0,
                           pinned_only=10, pinned_total=80)
        with self.assertRaises(ValueError):
            a.verify(self.data, self.lines())
        self.transfer = dict(status="unknown", reason="pageable_exchange")
        report = a.verify(self.data, self.lines())
        self.assertEqual(report["owners"]["pinned_total"], 80)
        self.assertEqual(report["transfers"], self.transfer)

    def test_direct_transfers_only_pin_metadata(self):
        self.reserved.update(host_staging=10, expert_staging=200)
        self.assertEqual(a.verify(self.data, self.lines())["owners"]["pinned_staging"], 10)
        for key, value in (("host_staging", 11), ("expert_staging", 9)):
            with patch.dict(self.reserved, {key: value}), self.assertRaises(ValueError):
                a.verify(self.data, self.lines())

    def test_each_accounting_identity_and_guard(self):
        for obj, key in [(self.owners, "mapped_total"), (self.owners, "pinned_staging"),
                         (self.owners, "pageable_experts"), (self.reserved, "gpu_required"),
                         (self.reserved, "host_with_server"), (self.reserved, "expert_staging"),
                         (self.live, "dxgi_budget"), (self.data["cold"], "min_host_free"),
                         (self.data["retry"], "peak_commit"), (self.data["retry"], "host_experts")]:
            with self.subTest(key=key), patch.dict(obj, {key: 0}), self.assertRaises(ValueError):
                a.verify(self.data, self.lines())

    def test_pack_traffic_and_retry_are_request_local(self):
        q = dict(packs=1, consumers=3, saved_packs=2, input_elements=4096, input_bytes=16384,
                 packed_bytes=4608, saved_input_bytes=32768, saved_packed_bytes=9216,
                 max_scratch_bytes=66 * 64 * 36, pack_host_us=1.0, sharing_enabled=True)
        self.data["cold"].update(prompt=2, cached=0, q8_prompt=q)
        self.data["retry"].update(prompt=2, cached=1, q8_prompt=dict.fromkeys(q, 0))
        self.data["retry"]["q8_prompt"]["sharing_enabled"] = True
        result = a.verify(self.data, self.lines())
        self.assertEqual(result["cold"]["q8_prompt"]["saved_packs"], 2)
        for key, bad in [("consumers", 2), ("saved_input_bytes", 0), ("saved_packed_bytes", 0),
                         ("max_scratch_bytes", 4608), ("pack_host_us", -1), ("sharing_enabled", False)]:
            with self.subTest(key=key), patch.dict(q, {key: bad}), self.assertRaises(ValueError):
                a.verify(self.data, self.lines())
        with patch.dict(self.data["retry"], q8_prompt=q), self.assertRaises(ValueError):
            a.verify(self.data, self.lines())

    def test_incomplete_or_unrelated_log(self):
        lines = self.lines()
        for log in (lines[1:], [lines[0], *lines[2:]], lines + lines):
            with self.assertRaises(ValueError):
                a.verify(self.data, log)
        self.transfer["large"]["bytes"] -= 1
        with self.assertRaises(ValueError):
            a.verify(self.data, self.lines())
        self.data["cold"]["min_host_free"] += 1
        with self.assertRaises(ValueError):
            a.verify(self.data, lines)


if __name__ == "__main__":
    unittest.main()

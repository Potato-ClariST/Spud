"""Fail closed for incomplete or displaced isolated search results."""
import unittest
from copy import deepcopy

from optimize import direct_selection, follow, selection


class Selection(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for count in (8,16):
            sample = dict(ctx=8192,gpu_experts=count,cached=0,speculation="off",min_dxgi_margin=512<<20,
                          generated=64,tokens_sha256="a"*64)
            self.rows.append(dict(ctx=8192,min_margin_mib=512,reference_gb_s=450,valid=True,
                health=dict(gpu_experts=count,rejected=None,min_gpu_gb_s=280,
                            min_dxgi_margin_mib=512,slow_bytes=0),
                samples=[dict(sample,decode_tps=v) for v in (count,100,1)]))
        self.pick=dict(ctx=8192,experts=16,median_decode_tps=16)

    def test_median_and_early_stop(self):
        self.assertEqual(selection(self.rows,self.pick,8192,[8,16]),self.pick)
        last=self.rows[-1]
        last["valid"]=False
        last["health"]["slow_bytes"]=4096
        pick=dict(ctx=8192,experts=8,median_decode_tps=8)
        self.assertEqual(selection(self.rows,pick,8192,[8,16,24]),pick)
        with self.assertRaises(ValueError):
            selection(self.rows,self.pick,8192,[8,16])

    def test_health_and_output_evidence(self):
        for k,v in (("slow_bytes",1),("min_gpu_gb_s",None),("rejected","late pressure"),
                    ("min_dxgi_margin_mib",511)):
            rows=deepcopy(self.rows)
            rows[1]["health"][k]=v
            with self.assertRaises(ValueError):
                selection(rows,self.pick,8192,[8,16])
        for k,v in (("tokens_sha256","different"),("ctx",4096),("generated",63),
                    ("cached",1),("speculation","ngram"),("decode_tps",0)):
            rows=deepcopy(self.rows)
            rows[1]["samples"][0][k]=v
            with self.assertRaises(ValueError):
                selection(rows,self.pick,8192,[8,16])
        with self.assertRaises(ValueError):
            selection(self.rows,self.pick,8192,[8,16,24])


    def test_transient_pressure(self):
        self.rows[0]["samples"][1]["min_dxgi_margin"]-=1
        with self.assertRaises(ValueError):
            selection(self.rows,self.pick,8192,[8,16])

    def test_verification(self):
        for row in self.rows:
            row["mode"]="mtp-2"
            for sample in row["samples"]:
                sample.update(speculation="mtp-2",mtp=dict(proposed=30,verified_rows=51))
        self.pick["mode"]="mtp-2"
        self.assertEqual(selection(self.rows,self.pick,8192,[8,16],"mtp-2"),self.pick)
        with self.assertRaises(ValueError):
            selection(self.rows,self.pick,8192,[8,16])
        self.rows[0]["samples"][1]["mtp"]["verified_rows"]=0
        with self.assertRaises(ValueError):
            selection(self.rows,self.pick,8192,[8,16],"mtp-2")

    def test_feedback(self):
        pressure = dict(hip_free=1<<30, dxgi_budget=3<<30, dxgi_used=1<<30)
        rows = [dict(health=dict(gpu_experts=n, scans=[{}]*3), pressure_loaded=pressure,
                     valid=n<80, **{"next":nxt}) for n,nxt in [(100,50), (50,74), (74,None)]]
        self.assertEqual(follow(rows,[40,100],False), [100,50,74])
        with self.assertRaises(ValueError):
            follow(rows[:-1],[40,100],False)
        rows[2]["health"]["gpu_experts"]=50
        with self.assertRaises(ValueError):
            follow(rows,[40,100],False)
        pressure["hip_free"]=1
        with self.assertRaises(ValueError):
            follow(rows,[40,100],False)

    def test_direct(self):
        scan = dict(reference_gb_s=400, min_gb_s=250, slow_bytes=0, bytes=1000)
        rows = []
        for cap, rate in [(10,100), (20,101)]:
            settings = dict(gpu_mib=cap, ctx=8192, prefill_chunk=1024, kv_v="q8", ngram=True)
            samples = [dict(prompt=2112, cached=0, generated=192, tokens_sha256="a"*64,
                            prefill_tps=2000, decode_tps=rate) for _ in range(3)]
            rows.append(dict(settings=settings, mode="ngram", ok=True, gpu_allocated=cap*1000,
                             before=scan.copy(), scan=scan.copy(), after=scan.copy(),
                             samples=samples, score_s=32768/2000+1024/rate, min_dxgi_margin_mib=512))

        def check(data, index=0):
            return direct_selection(data, rows[index]["settings"], 8192, [10,20], 1024, True)

        self.assertEqual(check(rows), rows[0]["settings"])
        with self.assertRaises(ValueError):
            check(rows, 1)
        with self.assertRaises(ValueError):
            check(rows[:1])
        for phase in ("before", "scan", "after"):
            bad = deepcopy(rows)
            bad[1][phase]["slow_bytes"] = 1
            with self.assertRaises(ValueError):
                check(bad)
        for key, val in (("min_dxgi_margin_mib",511), ("score_s",0), ("mode","off")):
            bad = deepcopy(rows)
            bad[0][key] = val
            with self.assertRaises(ValueError):
                check(bad)
        bad = deepcopy(rows)
        bad[0]["samples"][1]["tokens_sha256"] = "b"*64
        with self.assertRaises(ValueError):
            check(bad)


if __name__ == "__main__":
    unittest.main()

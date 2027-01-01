"""CPU checks for the experiment recorder. No weights or GPU required."""
from pathlib import Path
import tempfile
import unittest

import measure
import diagnose
import publish
import q4
from replay import load
from report import delivered, write
from series import check_launches, required
from shared_results import matched


class Measurements(unittest.TestCase):
    def setUp(self):
        self.spec=Path(__file__).parent/"recipes"
        self.targets=load(self.spec/"p3-selection.json")

    def test_plan(self):
        plan=load(self.spec/"p3-balanced.json")
        orders=plan["sequence"]
        for letter in plan["arms"]:
            self.assertEqual(sorted(s.index(letter) for s in orders),list(range(6)))
        self.assertTrue(all(abs(s.index("A")-s.index("F"))==1 for s in orders))
        for schedule in (orders,load(self.spec/"p3-drift-recheck.json")["sequence"],q4.ORDERS):
            for a,b in zip(schedule[::2],schedule[1::2]):
                self.assertEqual(a,b[::-1])

    def test_q4_scope(self):
        full=required(q4.ARMS["F"],self.targets,"speed",measure.FORMAL)
        gate=required(q4.ARMS["F"],self.targets,"gate",())
        self.assertEqual(set(full),{"mixed","sparse","hc","hcdown","scan","conv"})
        self.assertEqual(set(full)-set(gate),{"sparse","conv"})

    def test_no_missing_or_unrequested_launch(self):
        with tempfile.TemporaryDirectory() as name:
            out=Path(name)
            body='pipeline launched "hcx_cols" slot=512 grid=128x6 u3=0 u4=0 u5=0 u6=768 u8=0 u7=0\n'
            (out/"worker.log").write_text(body,encoding="utf8")
            job=dict(settings={"SPUD_PIPELINE":"hc"},need_slots=["hc"])
            self.assertEqual(check_launches(out,job)[0]["grid_y"],6)
            with self.assertRaises(ValueError):
                check_launches(out,dict(job,need_slots=["hc","hcdown"]))
            with self.assertRaises(ValueError):
                check_launches(out,dict(settings={"SPUD_PIPELINE":"base"},need_slots=[]))

    def test_eos(self):
        sample=dict(generated=4,finish="stop",arrivals={"1":.25,"2":.375,"3":.5},wall_s=.75)
        row=delivered(sample,"spud","Qwen4",True)
        self.assertEqual(row["delivered"],3)
        self.assertEqual(row["decode_tps"],8.)
        self.assertEqual(row["ttft_s"],.25)
        self.assertEqual(row["p95_ms"],125.)

    def test_prefill_accounting(self):
        for k in ("q5x_lap","p16_q5_full","p16_q5"):
            self.assertEqual(diagnose.category(k),"q5")
        for k in ("balanced_inline_10","fp_fast_10","input_fast_12"):
            self.assertEqual(diagnose.category(k),"iq3_gate_up")
        self.assertNotIn(diagnose.category("iq3_pack_rows"),diagnose.WEIGHTS)
        self.assertNotIn(diagnose.category("gqax_align_deep"),diagnose.WEIGHTS)

    def test_invalid_and_duplicate(self):
        a=dict(task="2k",side="A",stage="speed",order="AB",pair=1,status="recorded",
               input_sha256="same",request_sha256="same",exe_sha256="same",profile="same",prompt=2061,
               round_id=18,output_limit=128,greedy=True,recorder_sha256="same",tokens_sha256="same",
               delivered=128,prefill_tps=100.)
        b=dict(a,side="B",request_sha256="different")
        self.assertIn("request_sha256",list(matched([a,b]))[0]["status"])
        self.assertEqual(list(matched([a]))[0]["status"],"missing launch")
        with self.assertRaises(ValueError):
            list(matched([a,b,b]))

    def test_drift_order_guard(self):
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)/"pairs.csv"
            for numbers,expect in (((2,3,4,5),"positive"),((2,4,3,5),"insufficient"),
                                   ((-1,2,2,4),"mixed")):
                rows=[dict(task=topic,variant=arm,pair=i+3,status="recorded",order="AB" if i%2==0 else "BA",
                           same_ids=True,same_length=True,prefill_tps_a=100.,prefill_tps_b=100.+n,
                           prefill_tps_diff=n,prefill_tps_pct=n)
                      for arm in "QGSHF" for topic in measure.FORMAL[1:] for i,n in enumerate(numbers)]
                write(f,rows)
                out=publish.sensitivity(publish.read(f))
                scores=[v for v in out if v["metric"]=="prefill_tps"]
                self.assertEqual(len(scores),35)
                self.assertEqual({v["direction"] for v in scores},{expect})


if __name__=="__main__":
    unittest.main()

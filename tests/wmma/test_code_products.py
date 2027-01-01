"""Synthetic controls. Never open the sealed data for a unit test."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from assessment import ABSENT, FAIL, PASS, nearest, populations, quality, speed, verdict
from code_bench import activation_sample, check_split, e4_int
from replay import code_probe_env
from report import dispatch
from reuse import half_route


class CodeProducts(unittest.TestCase):
    def test_half_control_geometry(self):
        self.assertEqual(half_route(3,2048,129),("p16_q8_4",128,256))
        self.assertEqual(half_route(3,2048,512),("p16_q8_full",256,512))
        self.assertEqual(half_route(5,2048,2048),("p16_q5_full",256,512))
        self.assertEqual(half_route(6,512,2048),("p16_q6",256,512))
        self.assertEqual(half_route(7,2048,128),("reuse_half_7",256,512))
        self.assertEqual(half_route(7,2048,512),("p16_iq4_full",256,512))
        self.assertEqual(half_route(23,2048,512),("reuse_half_23",256,512))

    def test_exact_recombination(self):
        check_split()
        codes = np.arange(-16,17)
        np.testing.assert_array_equal(e4_int(codes), codes)
        np.testing.assert_array_equal(e4_int([-127,-19,-17,17,19,127]), [-128,-20,-16,16,20,128])
        with self.assertRaises(ValueError):
            e4_int([0.5])

    def test_pack_half_sum(self):
        x = np.array([[-127,127,.5,-.5,17]+[1]*27],dtype="f4")
        packed = np.zeros((1,1,36),dtype="u1")
        packed[...,4:] = np.array([-127,127,1,-1,17]+[1]*27, dtype="i1").view("u1")
        packed[...,:4] = np.array([1.,44.],dtype="<f2").view("u1")
        stats,direct,reduced,sums = activation_sample(x,packed)
        self.assertEqual(stats["activation_code_mismatch"],0)
        self.assertEqual(direct[0,4],17)
        self.assertEqual(reduced[0,4],16)
        self.assertEqual(sums.item(),44)
        packed[0,0,3] ^= 1
        with self.assertRaises(ValueError):
            activation_sample(x,packed)

    def test_trial_binary_and_role(self):
        with patch.dict(os.environ, {}, clear=True):
            case = dict(code_probe="i8",window_fp8="both")
            for cmd in ("spud.exe","spud-qa.exe"):
                with self.assertRaises(ValueError):
                    code_probe_env([cmd],case)
            with self.assertRaises(ValueError):
                code_probe_env(["spud-codes.exe"],{"code_probe":"i8"})
            code_probe_env(["spud-codes.exe"],case)
            self.assertEqual(os.environ["SPUD_CODE_PROBE"],"i8")
            with self.assertRaises(ValueError):
                code_probe_env(["spud-panels.exe"],case)
            with self.assertRaises(ValueError):
                code_probe_env(["spud-codes.exe"],dict(case,code_probe="i8p"))
            code_probe_env(["spud-panels.exe"],dict(case,code_probe="i8p"))
            self.assertEqual(os.environ["SPUD_CODE_PROBE"],"i8p")

    def test_fused_half_sum_does_not_round_twice(self):
        x = np.zeros((1,32),dtype="f4")
        x[0,:2] = [-2.242997646331787, -.03532279655337334]
        packed = np.zeros((1,1,36),dtype="u1")
        packed[0,0,4:6] = np.array([-127,-2],dtype="i1").view("u1")
        packed[...,:4] = np.array([0.0176544189453125,-2.279296875],dtype="<f2").view("u1")
        stats,*_ = activation_sample(x,packed)
        self.assertEqual(stats["sum_double_round_changes"],1)

    def test_signed_five_bit_compensation(self):
        q = np.arange(32,dtype=np.int32)
        x = np.arange(-128,128,dtype=np.int32).reshape(-1,32)
        # Exercise nonzero scale, affine offset and both signs of the sum.
        w = 3*q-11
        np.testing.assert_array_equal(x @ w, 3*(x @ e4_int(q-16))+(16*3-11)*x.sum(axis=1))

    def test_ternary_signed_eighth(self):
        ternary = np.array([-1,0,1])
        for sign in (-1,1):
            code = ternary*8+sign
            np.testing.assert_array_equal(e4_int(code)/8, ternary+sign/8)

    def test_head_q8_reference_superblock(self):
        x = np.zeros((1,256),dtype="f4")
        x[0,0],x[0,32],x[0,64] = 127., 2.5, -1.5
        packed = np.zeros((1,8,36),dtype="u1")
        packed[...,:2] = np.array([1],dtype="<f2").view("u1")
        packed[0,:3,2:4] = np.array([127,2,-2],dtype="<f2").view("u1").reshape(-1,2)
        packed[0,:3,4] = np.array([127,2,-2],dtype="i1").view("u1")
        _,reference,_,_ = activation_sample(x,packed,True)
        self.assertEqual(reference[0,32],2)
        with self.assertRaises(ValueError):
            activation_sample(x,packed)

    def test_detect_fallback(self):
        both = dict(window_fp8="both",code_probe="i8")
        log = 'WMMA trial dispatch draft "code_i8_3" K=2048\n'
        self.assertFalse(dispatch(both,log)["dispatch_confirmed"])
        log += 'WMMA trial dispatch verify "code_i8_4" K=2048\n'
        self.assertTrue(dispatch(both,log)["dispatch_confirmed"])
        self.assertFalse(dispatch(dict(window_fp8="both"),log)["dispatch_confirmed"])
        ds = dict(window_fp8="both",code_probe="ds")
        self.assertFalse(dispatch(ds,log)["dispatch_confirmed"])
        self.assertTrue(dispatch(ds,log.replace("i8_4","ds_4"))["dispatch_confirmed"])
        self.assertFalse(dispatch(both,log.replace("i8_4","e4_4"))["dispatch_confirmed"])


class Decision(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(verdict(None,0),ABSENT)
        self.assertEqual(verdict(float("nan"),0),ABSENT)
        self.assertEqual(verdict(0,0,False,False),ABSENT)
        self.assertEqual(verdict(8,8,True),PASS)
        self.assertEqual(verdict(7.999,8,True),FAIL)
        self.assertEqual(verdict(0.51,0.5),FAIL)
        self.assertEqual(nearest(range(1,101),99),99)

    def test_duplicate_is_not_sample(self):
        row = dict(group="quality", category="code",task="t",arm="base")
        with self.assertRaises(ValueError):
            populations([row,row])

    def test_greedy_requires_complete_output(self):
        r = dict(group="quality",category="reason",lang="en",sample=False,task="x",input_sha256="a",
                 tokens_sha256="y",finish="length",correct=False,errors="",accepted=4,proposed=10)
        rows = [dict(r,arm=k) for k in ("plain","base","verify")]
        policy = dict(minimum_each_task_each_mode=1,task_drop_pp=0.5,acceptance_drop_pp=1,
                      minimum_proposals=11,greedy_exact_pct=100,minimum_greedy_pairs=1)
        out = []
        quality(rows,policy,out)
        self.assertEqual(next(s["decision"] for s in out if s["group"]=="plain-verify"),FAIL)
        self.assertEqual(next(s["decision"] for s in out if s["metric"]=="acceptance_drop"),ABSENT)

    def test_alternation_and_gap_counts(self):
        rows = []
        for i in range(8):
            for rep in range(1,6):
                for arm in ("base","verify"):
                    rows.append(dict(group="speed",task=f"speed-222-en-{i}",arm=arm,label=f"pair{rep}",
                        start=int((arm=="verify")==bool(rep%2)),input_sha256=str(i),errors="",prompt=2010,
                        gaps=[1]*255,prefill_tps=1,decode_tps=110 if arm=="verify" else 100,
                        ttft_s=.5,wall_s=3,vram_mib=10,ram_mib=20,proposed=512,accepted=250))
        policy = dict(ambiguous_pairs=5,regression_pct=2,decode_gain_pct=8,p95_regression_pct=5,
                      p99_regression_pct=6,minimum_gaps=10000,extra_vram_mib=256,extra_ram_mib=512,
                      acceptance_drop_pp=1,minimum_proposals=10000,extra_pcie_pct=2)
        out,stats = [],[]
        speed(rows,policy,out,stats)
        self.assertEqual(next(v["n"] for v in out if v["group"]=="speed-222-en" and v["metric"]=="p99_ms"),10200)
        self.assertEqual(next(v["decision"] for v in out if v["group"]=="speed-222-en" and v["metric"]=="decode_tps"),PASS)
        self.assertEqual(next(v["decision"] for v in out if v["group"]=="speed-904-en"),ABSENT)
        rows[0]["start"]=2
        with self.assertRaises(ValueError):
            speed(rows,policy,[],[])


if __name__ == "__main__":
    unittest.main()

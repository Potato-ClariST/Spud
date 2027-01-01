"""CPU-only contract checks. Running these does not load a HIP runtime."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.int8 import bench
from shared.int8.spec import BASE, CODE, DENSE, DOWN, LARGE, MIX, MMQ, NORM, PAIR, REF, ROWS, TILE, UP
from shared.int8.spec import abi, geometry, shape


class Contract(unittest.TestCase):
    def test_panel_layout(self):
        # The two LDS maps must be bijective in each 32-code group.
        for r in (16,32,64):
            for interleave in (False,True):
                slots=set()
                for row in range(r):
                    for h in range(4):
                        pos=(h//2*(r*2)+row//16*32+h%2*16+row%16 if interleave
                             else h*(r+4)+row)
                        self.assertLess(pos,r*4+(4 if interleave else 16))
                        self.assertNotIn(pos,slots)
                        slots.add(pos)
                self.assertEqual(len(slots),r*4)

    def test_split_weight_reads(self):
        rng=np.random.default_rng(525)
        pairs=rng.integers(0,256,(100,68),dtype=np.uint8)
        words=pairs.view("<u4")
        for split in (True,False):
            for g in (0,1):
                result=[]
                for part in range(2 if split else 1):
                    start=g*9+part*4
                    count=4 if split else 8
                    src=words[:,start:start+count]
                    extra=words[:,8 if g else start+count]
                    data=np.column_stack((src,extra))
                    codes=src if g else (data[:,:-1]>>16)|(data[:,1:]<<16)
                    result.append(np.ascontiguousarray(codes).view("u1"))
                    if not part:
                        scale=extra>>16 if g else src[:,0]&65535
                        np.testing.assert_array_equal(scale,pairs[:,34*g:34*g+2].view("<u2").ravel())
                np.testing.assert_array_equal(np.column_stack(result),pairs[:,34*g+2:34*(g+1)])

    def test_p3_launch(self):
        self.assertEqual(geometry(DOWN,8192,260,768),((9,6),(256,1),0))
        self.assertEqual(geometry(UP,256,8192,768),((128,6),(256,1),0))
        self.assertEqual(geometry(NORM,8192,260,768),((3072,1),(256,1),0))
        self.assertEqual(geometry(CODE,256,8192,512),((512,1),(256,1),0))
        self.assertEqual(geometry(ROWS,3072,768,16),((24,16),(128,1),0))
        self.assertEqual(geometry(REF,2048,64,473),((473,1),(256,1),0))
        self.assertEqual(geometry(MMQ,3072,768,16),((12,1),(32,4),32768))
        self.assertEqual(geometry(TILE,2048,256,32),((4,1),(32,4),0))
        self.assertEqual(geometry(LARGE,768,3072,128),((24,1),(32,8),61440))
        for name,k,r,t in ((DOWN,2048,260,128),(UP,256,260,512),
                           (LARGE,3072,768,127),(TILE,2048,64,128),(MMQ,127,128,256)):
            with self.assertRaises(ValueError):
                geometry(name,k,r,t)

    def test_tails(self):
        for name,config in (DENSE|PAIR|MIX).items():
            k,r=(256,8192) if name in MIX else (2048,260)
            for n in (8,9,16,32,127,128,473,512,768,895,8192):
                (gx,gy),block,lds=geometry(name,k,r,n)
                logical=r//4 if name in MIX else r
                self.assertTrue((gx-1)*config.rows < logical <= gx*config.rows)
                self.assertTrue((gy-1)*config.tokens < n <= gy*config.tokens)
                self.assertEqual(block,(config.tokens*2,1))
                self.assertLessEqual(block[0],1024)
                self.assertEqual(lds,0)
                # Every token has a low and a high half-wave lane.
                owner=[i//32*16+i%16 for i in range(config.threads_x)]
                self.assertEqual(sorted(owner),sorted(list(range(config.tokens))*2))

    def test_paths(self):
        self.assertEqual(shape("nano_up").layer,3)
        self.assertEqual(shape("nano_down").reference(127)[0],MMQ)
        self.assertEqual(shape("nano_up").reference(128,True)[0],LARGE)
        self.assertEqual(shape("up").reference(895)[0],UP)
        self.assertEqual(shape("beta").reference(2060)[0],MMQ)
        self.assertEqual(shape("draft_kv").reference(9)[0],TILE)
        self.assertEqual(shape("draft_ffn").reference(2060)[0],TILE)
        for key,n in (("nano_down",7),("nano_up",128),("down",896),("up",127),
                      ("draft_kv",8),("shared_pair",128)):
            with self.assertRaises(ValueError):
                shape(key).reference(n)

    def test_signature(self):
        for name in BASE|DENSE|PAIR|MIX:
            expected="ppppp4444" if name in PAIR else "pppppp4" if name in MIX or name==UP else "ppp4444p"
            self.assertEqual(abi(name),expected)

    def test_oracle(self):
        for k,r in ((768,64),(2048,260),(8192,260)):
            n=3
            w=np.full((r,k//32,34),255,"u1")
            w[:,:,:2].view("<f2")[:]=-.5
            q=np.full((k//128,n+64,144),165,"u1")
            q[:,:n,:16].view("<f4")[:]=[1.,.5,.25,.25]
            q[:,:n,16:]=255
            q[:,1,:16]=0
            q[:,2,16:]=1
            _,got=bench.sampled_reference(w,q,n)
            self.assertTrue((got.view("f4")==np.array([[-k/4],[0.],[k/4]])).all())

    def test_order(self):
        for group in (DENSE,PAIR,MIX):
            seqs=list(bench.orders(("ref",*group),6))
            for name in group:
                self.assertEqual(sum(s.index("ref")<s.index(name) for s in seqs),3)

    def test_producer_rounding_is_not_interchangeable(self):
        self.assertEqual(shape("draft_kv").pack,ROWS)
        self.assertEqual(shape("shared_pair").pack,REF)
        # Peak 127 gives inv=1 exactly. Midpoint policies disagree at +/-0.5.
        tie=np.array([.5,-.5],dtype="f4")
        self.assertFalse(np.array_equal(np.rint(tie),np.sign(tie)*np.floor(np.abs(tie)+.5)))
        value=np.float32(1)/np.float32(127)
        self.assertNotEqual(np.float32(np.float16(value)),value)


if __name__=="__main__":
    unittest.main()

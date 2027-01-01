"""No GPU needed. Check scheduling invariants and signed byte selection."""
import unittest
import numpy as np

from routed import descriptors
from schedule import account, panel_layout, jobs, summarize


class ScheduleCases(unittest.TestCase):
    def test_sign_selector(self):
        for s in range(16):
            selector = (s*0x00810204 & 0x04040404) | 0x03020100
            for x in (0, 1, 15, 43, 62, 127):
                lo = 0x01010101*x
                hi = (0x80808080-lo)^0x80808080
                a = (lo | (hi << 32)).to_bytes(8, "little")
                self.assertEqual([a[i] for i in selector.to_bytes(4, "little")],
                                 [(-x if s&(1<<i) else x)&255 for i in range(4)])

    def test_stripes(self):
        rng = np.random.default_rng(982)
        for tokens in (1, 16, 17, 64, 65, 510):
            ids = np.stack([rng.choice(32,8,replace=False) for _ in range(tokens)]).astype("u1")
            desc, pairs, _ = descriptors(ids)
            slots = panel_layout(desc, pairs)
            self.assertEqual(len(slots), len(pairs)//16+len(desc))
            used = (slots[:,0]>=0).sum()
            self.assertEqual(used, sum((int(d[2])+15)//16 for d in desc))
            self.assertEqual(account(desc,pairs,2048,512,100)["packed_rows"], used*16)
            observed = [[] for _ in range(32)]
            for i, (slot,start,n) in enumerate(desc.astype(int)):
                base = start//16+i
                q = slots[base:base+(n+15)//16].flatten()
                observed[slot].extend(q[:n].tolist())
                self.assertTrue((q[n:]==q[n-1]).all())
            for slot, actual in enumerate(observed):
                self.assertEqual(actual, np.flatnonzero((ids==slot).any(axis=1)).tolist())

    def test_limits_partition_rows_without_readback(self):
        class Fake:
            @staticmethod
            def kernel(name,grid,block,*args):
                return name,args[-1]
        plans = list(jobs(Fake(),4,*([None]*8),510,2048,512,4080,208))
        for mode, pack, prod in plans:
            if mode in ("fp","lds"):
                continue
            self.assertEqual(len(pack),2)
            for n in range(1,65):
                jobs_for_n = [name for name,lower in prod
                              if lower<n<=16*(int(name.split("_")[-1]) or 4)]
                self.assertEqual(len(jobs_for_n),1)
        with self.assertRaises(ValueError):
            panel_layout(np.array([[0,0,65]]),np.arange(65,dtype="u4"))
        with self.assertRaises(ValueError):
            list(summarize([]))


if __name__=="__main__":
    unittest.main()

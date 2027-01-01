import unittest

import numpy as np

from fair import HALF,INT,blocks,check_order,check_rows,compare
from schedule import panel_layout


def example(t=23):
    rng=np.random.default_rng(11)
    q=rng.integers(0,256,(t,64,2,16),dtype="u1")
    step=rng.uniform(size=(t,64)).astype("<f2")
    row=np.concatenate((q.reshape(t,2048),step.view("u1")),axis=1)
    base=np.zeros((64,(t+15)//16,640),dtype="u1")
    for i in range(t):
        for slot in range(2):
            a=16*(slot*16+i%16)
            base[:,i//16,a:a+16]=q[i,:,slot]
        a=512+4*(i%16)
        base[:,i//16,a:a+4]=step[i].astype("<f4").view("u1").reshape(64,4)
    desc=np.asarray([[0,0,16],[1,16,t-16]],dtype="<u4")
    ids=rng.permutation(t).astype("<u4")
    slots=panel_layout(desc,ids<<8)
    dst=np.full((len(slots),64,640),165,dtype="u1")
    for stripe,indices in enumerate(slots):
        for i,j in enumerate(indices):
            if j<0:
                continue
            for slot in range(2):
                a=16*(slot*16+i)
                dst[stripe,:,a:a+16]=q[j,:,slot]
            a=512+i*4
            dst[stripe,:,a:a+4]=step[j].astype("<f4").view("u1").reshape(64,4)
    return row,base,dst,slots


class Fair(unittest.TestCase):
    def test_order(self):
        series=list(blocks())
        for group in series:
            self.assertCountEqual(group,HALF+INT)
        for a in HALF+INT:
            for b in HALF+INT:
                if a!=b:
                    self.assertEqual(sum(s.index(a)<s.index(b) for s in series),3)
        self.assertEqual(compare([1,2,3,4],[1,8,9,8])[:3],(2.5,1.,4.))

    def test_compact(self):
        row,base,_,_=example()
        check_rows(row,base,len(row))
        for pos in (359,2049):
            b=row.copy()
            b[9,pos]^=1
            with self.assertRaises(ValueError):
                check_rows(b,base,len(row))

    def test_gather(self):
        _,base,dst,slots=example()
        check_order(dst,base,slots)
        for index in ((0,12,0),(2,10,570),(1,0,0),(2,63,582)):
            b=dst.copy()
            b[index]^=1
            with self.assertRaises(ValueError):
                check_order(b,base,slots)


if __name__=="__main__":
    unittest.main()

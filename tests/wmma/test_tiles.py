"""CPU invariants for mixed runtime and panel layout."""
import unittest
from unittest.mock import patch
import numpy as np
from device import Device, P
from routed import RoutedDevice, descriptors, signatures, summarize
from tile_dispatch import Projection, buffer_bytes, select, launch_plan
from tiles import verify_pack
from reuse import half_route


class Cases(unittest.TestCase):
    def setUp(self):
        self.a=Projection(4,2048,512,512)
        self.b=Projection(7,2048,512,512)
        self.p=dict(module="A",device="B",wave=32,arch="gfx1201",precision="native-q8-codes",
                    points={self.a.key:dict(mode="full",q8=15.,half=17.,q8_pack=3.,half_pack=2.)})
        self.opts=dict(enabled=True,device="B",module="A",capacity=2**24)

    def test_mix_cost(self):
        self.assertEqual(select([self.a],self.p,**self.opts),("full",))
        self.assertEqual(select([self.a,self.a],self.p,**self.opts),("full","full"))
        self.assertEqual(select([self.a,self.b],self.p,**self.opts),("half","half"))
        self.p["points"][self.a.key]["q8"]=10.
        self.assertEqual(select([self.a,self.b],self.p,**self.opts),("full","half"))

    def test_fallback(self):
        for arg in [dict(module="bad"),dict(device="other"),dict(enabled=False)]:
            self.assertEqual(select([self.a],self.p,**dict(self.opts,**arg)),("half",))
        self.assertIsNone(select([self.a],self.p,**dict(self.opts,capacity=0)))
        self.assertEqual(buffer_bytes(self.a,"q8"),1310720)
        for shape in (Projection(4,2048,512,1),Projection(5,2047,512,512),
                      Projection(99,2048,512,512),Projection(4,2048,513,512)):
            self.assertIsNone(select([shape],self.p,**self.opts))
        self.p["points"][self.a.key]["mode"]="stored"
        self.assertEqual(select([self.a],self.p,**self.opts),("half",))

    def test_pack_order(self):
        class Fake:
            def kernel(self,name,*args):
                return name
        def scheduled(modes):
            return launch_plan(Fake(),[self.a,self.b],modes,None,None,2**24,[1,2],[3,4],half_route)
        self.assertEqual(scheduled(["full","narrow"]),["tile_pack_vec","tile_full_4","tile_narrow_7"])
        self.assertEqual(scheduled(["full","half"]),["p16_pack","p16_iq4_full","tile_pack_vec","tile_full_4"])
        self.assertEqual(scheduled(["full","compact"]),["tile_pack_vec","tile_full_4","tile_compact_7"])
        with self.assertRaises(ValueError):
            scheduled(["stored","half"])

    def test_sum_and_padding(self):
        panels=np.zeros((1,1,640),dtype="u1")
        source=np.zeros((1,1,36),dtype="u1")
        source[0,0,:4].view("<f2")[:]=[.5,1.75]
        source[0,0,4:]=np.array([1,0,0,0,0,0,0,0]*4,dtype="i1")
        panels[0,0,[0,8,256,264]]=1
        panels[0,0,512:].view("<f4")[[0,16]]=[.5,2]
        self.assertEqual(verify_pack(panels,source,False)["sum_changes"],1)
        with self.assertRaises(ValueError):
            verify_pack(panels,source,True)
        panels[0,0,576:].view("<f4")[0]=1.75
        verify_pack(panels,source,True)
        panels[0,0,16]=1
        with self.assertRaises(ValueError):
            verify_pack(panels,source,True)


class RoutedCases(unittest.TestCase):
    def test_pitch_and_buffer_checked_before_launch(self):
        notes = """
  - .args:
      - .size: 8
        .value_kind: global_buffer
      - .size: 8
        .value_kind: global_buffer
      - .size: 4
        .value_kind: by_value
      - .size: 4
        .value_kind: by_value
      - .size: 4
        .value_kind: by_value
      - .size: 8
        .value_kind: hidden_global_offset_x
    .name: p16_pack_pairs
"""
        gpu = RoutedDevice.__new__(RoutedDevice)
        gpu.abi = signatures(notes)
        job = ("p16_pack_pairs", (510, 1), 256)
        with patch.object(Device, "kernel") as launch:
            for args in [(P(1), P(2), 2048, 510), (P(1), 2, 2048, 2048, 510)]:
                with self.assertRaisesRegex(ValueError, "argument mismatch"):
                    gpu.kernel(*job, *args)
            launch.assert_not_called()
            gpu.kernel(*job, P(1), P(2), 2048, 2048, 510)
            launch.assert_called_once()

    def test_replay_rows_and_expert_boundaries(self):
        route = np.tile(np.array([255, 7, 3, 4, 0, 6, 5, 251], dtype="u1"), (65, 1))
        route[-1, 0] = 12
        desc, pairs, counts = descriptors(route)
        self.assertEqual(len(counts), 256)
        self.assertEqual(list(counts[[0, 255, 12]]), [65, 64, 1])
        self.assertEqual(desc[:2].tolist(), [[0, 0, 64], [0, 64, 1]])
        self.assertEqual(desc[-1].tolist(), [255, 456, 64])
        seen = []
        for expert, start, count in desc:
            block = pairs[start:start+count]
            row, rank = block >> 8, block & 255
            self.assertTrue((route[row, rank] == expert).all())
            self.assertTrue((row[1:] > row[:-1]).all())
            seen.extend((row*8 + rank).tolist())
        self.assertEqual(sorted(seen), list(range(route.size)))

    def test_bad_routes(self):
        for invalid in [np.empty((0, 8), dtype="u1"), np.zeros((1, 7), dtype="u1"),
                        np.zeros((1, 8), dtype="u1")]:
            with self.assertRaises(ValueError):
                descriptors(invalid)

    def test_missing_timing_pair(self):
        incomplete = [dict(mode=m, pair=i) for i in range(1, 5)
                      for m in ("fp", "i8") if (i, m) != (3, "i8")]
        with self.assertRaisesRegex(ValueError, "incomplete pairs"):
            summarize(incomplete)


if __name__=="__main__":
    unittest.main()

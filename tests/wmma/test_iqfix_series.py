import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from iqfix_series import ORDERS,PAIRS,TASKS,arguments,choose,plan


def save_csv(p,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Fixed(unittest.TestCase):
    def test_all_pairs(self):
        self.assertEqual(len(set(ORDERS)),6)
        for a,b in PAIRS:
            self.assertEqual(sum(s.index(a)<s.index(b) for s in ORDERS),3)
        test={"xxs":"lean","s":"lut","layout":2}
        launches=list(plan(Path("root"),test,"speed"))
        self.assertEqual(len(launches),18)
        self.assertEqual(len(set(r["label"] for r in launches)),18)
        self.assertTrue(all(TASKS in r["flags"] for r in launches))
        self.assertFalse(arguments(test,"A"))
        self.assertNotIn("--mode",arguments(test,"B"))
        self.assertNotIn("--half-s",arguments(test,"C"))

    def test_choose_development_only(self):
        with TemporaryDirectory() as temp:
            d=Path(temp)
            p=d/"fair-linked"
            p.mkdir()
            (d/"spud-prefill.exe").write_bytes(b"unit-test")
            data=[]
            regs=[]
            for name,q in (("IQ3_XXS",10),("IQ3_S",12)):
                for mode,gain in {"fp":1,"fp_lean":1.1,"fp_fast":1.2,"fp_lut":1.0,"fp_skip":1.15,
                                  "iq_both":1.08,"iq_lut":1.12,"iq_sparse":1.13,"iq_rows":1.14}.items():
                    regs.append(dict(name=f"{mode}_{q}",private=0,scratch=0,spill=int(q==12 and mode=="fp_fast")))
                    for split in ("repeat","fresh"):
                        for t in [473,1435,2060,3022,5129,8192]:
                            data.append(dict(fmt=name,mode=mode,split=split,t=t,rounds=6,stage="complete",
                                             vs_fp=gain if split=="repeat" else 10-gain))
            save_csv(p/"fair.csv",data)
            save_csv(p/"isa.csv",regs)
            selected=choose(d)
            self.assertEqual((selected["xxs"],selected["s"],selected["layout"]),("fast","skip",2))
            (d/"spud-prefill.exe").write_bytes(b"update")
            with self.assertRaises(ValueError):
                choose(d)

    def test_saved_gs_profile(self):
        options={"xxs":"fast","s":"fast","layout":2}
        jobs=list(plan(Path("lab"),options,"speed","gs"))
        self.assertEqual(len(jobs),12)
        self.assertEqual(len({r["label"] for r in jobs}),12)
        for j in jobs:
            self.assertTrue(j["label"].startswith("gs-speed-"))
            self.assertEqual(j["flags"][j["flags"].index("--model")+1],"gs")
            self.assertNotIn("--pinned",j["flags"])
            self.assertIn(TASKS,j["flags"])
        for a,b in PAIRS:
            self.assertEqual(sum(s.index(a)<s.index(b) for s in ORDERS[:4]),2)


if __name__=="__main__":
    unittest.main()

"""Small CPU tests with synthetic deltas. No files from live GPU runs are needed."""
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import paired_order as q


def row(i, variant, task, start, tps, token):
    return dict(run=f"sample-{i}-{variant}", pair=str(i), variant=variant, task=task,
                side="A" if variant == "fp" else "B", order="AB" if i%2 else "BA",
                ready_s="5", session_s="30", show_s="0.3", load_s="N/A", start_unix=str(start),
                delivered="128", status="recorded", prompt="91000", exact="True", finish="stop",
                cached="0", greedy="False" if task=="rust" else "True", input_sha256="input",
                request_sha256="request", tokens_sha256=token, output_limit="128", profile="fixed",
                round_id="15", model="weights", exe_sha256="exe", cli_sha256="cli",
                recorder_sha256="rec", token_events="True", prefill_tps=str(tps), decode_tps="100",
                ttft_s="1", wall_s="2")


def matrix(pcts=(25,50,50,75,75,100)):
    runs, pairs = [], []
    for i, pct in enumerate(pcts, 1):
        for j, task in enumerate(q.TASKS):
            base=i*1000 + j*3
            a=row(i,"fp",task,base if i%2 else base+200,100,"fp")
            runs.append(a)
            for v, variant in enumerate(q.VARIANTS, 1):
                b=row(i,variant,task,base+v*30,100+pct,"fp" if i%2 else "other")
                runs.append(b)
                pair=dict(variant=variant, task=task, pair=str(i), order=a["order"], status="recorded",
                          same_ids=str(a["tokens_sha256"]==b["tokens_sha256"]), same_length="True")
                for key in (*q.PRIMARY,"ready_s"):
                    x,y=float(a[key]),float(b[key])
                    pair.update({key+"_a":str(x),key+"_b":str(y),key+"_diff":str(y-x),
                                 key+"_pct":str(100*(y/x-1))})
                pairs.append(pair)
    return runs, pairs


def invoke(runs, pairs, preview=False):
    files={}
    def read(path):
        data=runs if path.name=="layers-runs.csv" else pairs
        return list(data[0]),data
    with patch.object(q,"read",read),patch.object(q,"write",lambda path,data:files.update({path.name:data})):
        q.audit(Path("."),Path(__file__).parent,preview)
    return files["order.csv"],files["launches.csv"]


class Audit(TestCase):
    def test_complete_and_deduplicated(self):
        orders,launches=invoke(*matrix())
        self.assertEqual((len(orders),len(launches)), (112,30))
        self.assertTrue(all(v["tasks"]==7 and v["load_s"] is None for v in launches))
        r=next(x for x in orders if x["task"]=="rust" and x["metric"]=="prefill_tps")
        self.assertEqual((r["valid"],r["AB_n"],r["BA_n"],r["order_ok"],r["same_ids"]), (6,3,3,6,3))
        self.assertEqual((r["greedy"],r["grading"]),("False","ungraded"))
        self.assertEqual((r["AB_pct"],r["BA_pct"],r["pct_median"],r["abs_gap_pp"]), (50,75,62.5,25))
        self.assertTrue(r["range_overlap"] and r["same_direction"])
        self.assertAlmostEqual(r["gap_over_abs_median"],0.4)

    def test_opposite_signs(self):
        r=invoke(*matrix((-25,25,-25,25,-25,25)))[0][0]
        self.assertFalse(r["same_direction"])
        self.assertFalse(r["range_overlap"])
        self.assertIsNone(r["gap_over_abs_median"])
        self.assertIn("crosses",r["status"])

    def test_missing(self):
        runs,pairs=matrix((25,50))
        with self.assertRaises(ValueError):invoke(runs,pairs)
        r=invoke(runs,pairs,True)[0][0]
        self.assertEqual(r["valid"],2)
        self.assertIn("insufficient",r["status"])

    def test_reversed(self):
        runs,pairs=matrix()
        runs[1]["start_unix"]="900"
        with self.assertRaises(ValueError):invoke(runs,pairs)
        r=invoke(runs,pairs,True)[0][0]
        self.assertEqual((r["order_ok"],r["valid"]), (5,5))
        self.assertIn('"1":"BA"',r["order_by_pair"])

    def test_duplicates(self):
        runs,pairs=matrix()
        with self.assertRaises(ValueError):invoke(runs+[runs[0]],pairs,True)
        with self.assertRaises(ValueError):invoke(runs,pairs+[pairs[0]],True)

    def test_mismatches(self):
        for key,value in (("same_ids","False"),("prefill_tps_pct","26"),("status","failed")):
            runs,pairs=matrix()
            pairs[0][key]=value
            self.assertEqual(invoke(runs,pairs,True)[0][0]["valid"],5)
            with self.assertRaises(ValueError):invoke(runs,pairs)

    def test_inconsistent_launch(self):
        runs,pairs=matrix()
        runs[0]["ready_s"]="9"
        with self.assertRaises(ValueError):invoke(runs,pairs)
        s=invoke(runs,pairs,True)[1][0]
        self.assertIn("inconsistent ready_s",s["status"])
        self.assertIsNone(s["ready_s"])


if __name__ == "__main__":
    main()

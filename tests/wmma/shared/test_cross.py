"""No-GPU tests for matching incomplete pairs, delivery and interpretation."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import cross_report as cr


def sample(side, pair, tps, task="8k", ok=True):
    return dict(model_key="muse", stage="short" if task=="8k" else "long",
                task=task, pair=pair, side=side, run=side+str(pair),
                order="AB" if pair%2 else "BA", prompt=8199, input_sha256="ids",
                request_sha256="request", temperature=0, seed=42, output_limit=128,
                tokens_sha256="generated",delivered=128, status="recorded" if ok else "cached",
                **{k:tps for k in cr.METRICS})


class TestPairing(unittest.TestCase):
    def results(self, gains, failed=0):
        values=[]
        for index, gain in enumerate(gains,1):
            values.extend([sample("auto",index,100),sample("spud",index,100+gain,ok=index!=failed)])
        return {r["metric"]: r for r in cr.summarize(cr.pairwise(values))}

    def test_threshold_order_and_direction(self):
        rows=self.results([5,5,5,5])
        self.assertEqual(rows["prefill_tps"]["verdict"],"spud")
        self.assertEqual(rows["ttft_s"]["verdict"],"strata")
        self.assertAlmostEqual(rows["wall_s"]["pct_median"],5)
        self.assertEqual(self.results([5,5,5,-2])["decode_tps"]["verdict"],"mixed")
        self.assertEqual(self.results([1,1,1,1])["decode_tps"]["verdict"],"noise")
        self.assertEqual(self.results([10,10,10,95])["decode_tps"]["verdict"],"noise")

    def test_one_reference_per_comparison(self):
        trials=[sample(key,1,100) for key in ("auto","off","dflash","spud")]
        pairs=list(cr.pairwise(trials))
        self.assertEqual(len(pairs),3)
        self.assertEqual({r["spud_run"] for r in pairs},{"spud1"})
        with self.assertRaises(ValueError):
            list(cr.pairwise(trials+trials[:1]))

    def test_only_once_and_only_with_valid_partner(self):
        trials=[sample(key,1,100) for key in ("auto","off","dflash","spud")]
        cr.annotate_usage(trials,list(cr.pairwise(trials)))
        self.assertEqual(sum(r["used_in_valid_pair"] for r in trials),4)
        trials[-1]["status"]="placement"
        cr.annotate_usage(trials,list(cr.pairwise(trials)))
        self.assertFalse(any(r["used_in_valid_pair"] for r in trials))

    def test_different_request(self):
        a,b=sample("auto",1,100),sample("spud",1,120)
        for key in ("input_sha256","seed","request_sha256","prompt","output_limit"):
            with self.assertRaises(ValueError):
                list(cr.pairwise([a,dict(b,**{key:"changed"})]))

    def test_failed_and_singleton(self):
        r=self.results([7,7,7,7],2)["decode_tps"]
        self.assertEqual((r["attempted"],r["n"],r["verdict"]),(4,3,"insufficient"))
        trials=[sample(k,1,100,"holdout") for k in ("auto","spud")]
        self.assertEqual(next(cr.summarize(cr.pairwise(trials)))["verdict"],"insufficient")

    def test_post_run_probe_cannot_be_a_sample(self):
        trials=[sample(k,1,100,"holdout") for k in ("auto","spud")]
        probes=[dict(v,task="story",probe=True) for v in trials]
        pairs=list(cr.pairwise(trials+probes))
        self.assertEqual([v["task"] for v in pairs],["holdout"])
        self.assertEqual(list(cr.pairwise(probes)),[])
        # Even a duplicate task carrying the probe flag must never overwrite a sample.
        self.assertEqual(list(cr.pairwise(trials+[dict(v,probe=True) for v in trials])),pairs)

    def test_actual_order(self):
        sessions=[dict(run=tag,unix=i*10,session_s=8,tasks=1)
                  for i,tag in enumerate(["first","second"])]
        rows=[dict(run=s["run"],start_unix=s["unix"]+3,wall_s=4) for s in sessions]
        cr.check_serial(sessions,rows)
        with self.assertRaisesRegex(ValueError,"run order"):
            cr.check_serial(sessions[::-1],rows)
        with self.assertRaisesRegex(ValueError,"outside"):
            cr.check_serial(sessions,[rows[0],dict(rows[1],wall_s=6)])

    def test_terminal(self):
        raw=dict(ids=[4,5,2],reported=3,arrivals={"1":1.5,"2":2.0,"3":2.3})
        row=dict.fromkeys(cr.METRICS,1.)
        row.update(finish="stop",engine="strata",tokens_sha256=cr.replay.digest(raw["ids"]),
                   delivered=2,wall_s=2.35,decode_tps=2,ttft_s=1.5)
        self.assertIsNone(cr.check_events(raw,row))
        row["decode_tps"]=2.5
        self.assertEqual(cr.check_events(raw,row),"client timing")
        raw["arrivals"].pop("1")
        self.assertEqual(cr.check_events(raw,row),"arrival sequence")

    def test_repeat_only_failed_placement_block(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            jobs=[]
            for pair in (1,2):
                for side in ("spud","dflash","auto"):
                    j=dict(label=str(pair)+side,side=side,stage="short",pair=pair,model="q4",
                           tasks=["warm","8k"])
                    jobs.append(j)
                    path=root/j["label"]
                    path.mkdir()
                    cr.replay.save(path/"complete.json",{})
                    reason=cr.cross_repeat.REASON if pair==2 and side=="spud" else None
                    cr.replay.save(path/"8k.json",dict(mode_error=reason))
            plan=dict(jobs=jobs)
            eligible=cr.cross_repeat.candidates(root,plan)
            self.assertEqual([j["label"] for j in eligible],["2spud","2dflash","2auto"])
            record=dict(plan="fixed",limit=1,jobs=eligible,
                        rule_sha256=cr.sha(cr.cross_repeat.__file__))
            cr.replay.save(root/"replacement.json",record)
            self.assertEqual(cr.replacement_jobs(root,plan,"fixed"),{"2spud","2dflash","2auto"})
            record["jobs"]=eligible[:1]
            cr.replay.save(root/"replacement.json",record)
            with self.assertRaisesRegex(ValueError,"unplanned replacement"):
                cr.replacement_jobs(root,plan,"fixed")

    def test_directory_inputs_are_not_startup_hashes(self):
        with TemporaryDirectory() as td:
            d=Path(td)
            pack=d/"mtp"
            pack.mkdir()
            (pack/"experts.bin").write_bytes(b"abc")
            spec=d/"spec.json"
            cr.replay.save(spec,dict(cmd=["worker","--mtp",str(pack)]))
            audit=list(cr.directory_assets(dict(specs={"a":spec,"b":spec},created=0)))
            self.assertEqual(len(audit),1)
            row=audit[0]
            self.assertEqual(row["configurations"],"a b")
            self.assertEqual(row["file"],"experts.bin")
            self.assertFalse(row["predates_schedule"])
            self.assertEqual(row["post_run_sha256"],cr.sha(pack/"experts.bin"))

    def test_nano_counters(self):
        log="[ncx] MTP_STATS used=4 accepted=20 drafted=35 cycles=107 emitted=127"
        for size in (127,128):
            row=dict(done6=20,done7=35,delivered=size,generated=128)
            cr.nano_counters(row,log)
            self.assertEqual((row["rounds"], row["emitted"], row["delivered"]),(107,127,size))
        ambiguous=dict(done6=20,done7=35,generated=128)
        cr.nano_counters(ambiguous,log+"\n"+log)
        self.assertNotIn("rounds",ambiguous)
        disabled=dict(done7=0,mode="dmtp5")
        cr.nano_counters(disabled,log)
        self.assertIn("no verification",disabled["verified"])


if __name__=="__main__":
    unittest.main()

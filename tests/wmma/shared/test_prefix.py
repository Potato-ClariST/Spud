"""Exercise a partial and resumed series with fake workers and no model or GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate
from kv_runtime import trace_calls
from verify_kv import batches
import prefix_series as flow


class TestPrefix(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.folder=self.root/"shared/demo"
        self.folder.mkdir(parents=True)
        self.dest=self.folder/"nano-speed"
        placeholder=self.root/"v35.json"
        flow.save(placeholder,{})
        self.profile=placeholder
        for name in ("demo-plan.md","plan.md"):
            (self.folder.parent/name).write_text("preset")
        flow.save(self.folder/"recipe.json",dict(rules=[dict(group="split")]))
        flow.save(self.folder/"binary.csv",{})
        def inputs(root,model,cfg,case,tasks,idx):
            return {k:dict(ids=[i],body={}) for i,k in enumerate(tasks)}
        case=dict(model=str(placeholder))
        env=({},case,{},placeholder,placeholder,str(self.root))
        with (patch.object(evaluate,"inputs",inputs),patch.object(evaluate,"environment",return_value=env),
              patch.object(evaluate,"verify",return_value=placeholder)):
            flow.prepare(self.root,self.folder,self.dest,"nano",99,["split"],1)
        self.started=[]
        self.placement="constant"
        self.fail_grade=False

    def invoke(self,path,config,case,settings,local,exe,data,*args,**extras):
        self.started.append(path.name)
        path.mkdir()
        flow.save(path/"inputs.json",data)

    def observations(self,path,plan,job):
        for task in job["tasks"]:
            yield dict(task=task,pair=job["pair"],side=job["side"],order=job["order"],stage="speed",
                       status="unverified holdout" if self.fail_grade and task=="holdout" else "recorded",
                       input_sha256=task,request_sha256=task,exe_sha256="fixed",profile="fixed",
                       prompt=10,round_id=99,output_limit=10,greedy=True,recorder_sha256="fixed",
                       tokens_sha256=task,delivered=10,prefill_tps=100.0)

    def execute(self,n):
        def startup(path):
            return "constant" if path.parent.name=="gate-1-B" else self.placement
        with (patch.object(flow,"invoke",self.invoke),patch.object(flow,"observations",self.observations),
              patch.object(flow,"verify",return_value=self.profile),patch.object(flow,"startup",startup),
              patch.object(flow,"digest",return_value=dict(groups=[]))):
            flow.run(self.root,self.folder,self.dest,n)

    def test_resume_preserves_order_and_denominators(self):
        self.execute(1)
        self.assertFalse((self.dest/"done.json").exists())
        self.execute(4)
        self.assertEqual([r[-1] for r in self.started],list("ABBAABBA"))
        with (self.dest/"pairs.csv").open() as fp:
            rows=list(csv.DictReader(fp))
        self.assertEqual(len(rows),23)
        self.assertEqual(sum(r["task"]=="holdout" for r in rows),1)
        self.assertTrue(all(r["status"]=="recorded" for r in rows))

    def test_changed_profile(self):
        self.profile.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError,"changed component"):
            self.execute(1)
        self.assertEqual(self.started,[])

    def fixed_plan(self, budget, speculation="ngram"):
        gate=self.root/"saved-gate.json"
        flow.save(gate,dict(profile_key="test"))
        name=Path("Spud/profiles/v2/test.json")
        profile=self.root/name
        profile.parent.mkdir(parents=True,exist_ok=True)
        source=dict(schema=2,kind="test",profile_key="test",environment={},speculation=speculation,
                    runtime={},workload={},ple_digest=None,dflash_digest=None,
                    settings=dict(gpu_mib=12700,tile=8192),measurements=[123])
        flow.save(profile,source)
        before=profile.read_bytes()
        data=flow.load(self.dest/"requests.json")
        self.dest=self.folder/("fixed-"+str(budget)+"-"+speculation)
        env=({},dict(model=str(self.profile)),{},gate,profile,str(self.root))
        with (patch.object(evaluate,"inputs",return_value=data),
              patch.object(evaluate,"environment",return_value=env),
              patch.object(evaluate,"verify",return_value=self.profile)):
            flow.prepare(self.root,self.folder,self.dest,"nano",99,["split"],1,budget)
        self.assertEqual(profile.read_bytes(),before)
        plan=flow.load(self.dest/"plan.json")
        copy=Path(plan["local"])/name
        self.assertEqual(copy,self.dest/"private-fixed"/name)
        self.assertEqual(plan["placement_control"],"speed-1-A")
        self.assertEqual((plan["original_mib"],plan["fixed_mib"]),(12700,budget))
        self.assertEqual(plan["fingerprints"][str(copy)],flow.sha(copy))
        self.assertEqual(plan["fingerprints"][str(profile.resolve())],flow.sha(profile))
        source.pop("measurements")
        source["settings"]["gpu_mib"]=budget
        self.assertEqual(flow.load(copy),source)
        return copy

    def test_fixed_budget_preserves_source_and_rejects_drift(self):
        copy=self.fixed_plan(11600)
        self.execute(1)
        self.assertEqual(self.started,["speed-1-A","speed-1-B"])
        flow.save(copy,{})
        with self.assertRaisesRegex(ValueError,"changed component"):
            self.execute(4)
        self.assertEqual(len(self.started),2)

    def test_bad_budget_or_mode(self):
        for budget,mode in ((0,"ngram"),(12700,"ngram"),(12701,"ngram"),(11600,"off")):
            with self.subTest(budget=budget,mode=mode):
                with self.assertRaisesRegex(ValueError,"lower fixed N-gram budget"):
                    self.fixed_plan(budget,mode)
                self.assertFalse((self.dest/"private-fixed").exists())

    def test_placement(self):
        self.placement="changed"
        with self.assertRaisesRegex(ValueError,"placement changed"):
            self.execute(1)
        self.assertFalse((self.dest/"speed-1-A/complete.json").exists())

    def test_wrong_answer_stays_visible(self):
        self.fail_grade=True
        self.execute(4)
        with (self.dest/"pairs.csv").open() as fp:
            rows=list(csv.DictReader(fp))
        self.assertEqual([r["task"] for r in rows if r["status"]!="recorded"],["holdout"])

    def test_kv_pairs_check_each_five_layers(self):
        self.assertEqual(batches(dict(batches=[]),False),[])
        self.assertEqual(batches(dict(batches=[9]*5+[128]*5),True),[9,128])
        for calls in ([],[8]*5,[129]*5,[16]*4,[32]*4+[64]):
            with self.subTest(calls=calls):
                with self.assertRaises(ValueError):
                    batches(dict(batches=calls),True)
        with self.assertRaises(ValueError):
            batches(dict(batches=[32]*5),False)

    def test_kv_counts_with_no_second_hit(self):
        lines=['Prompt 28, cached 0, limit 256','shared launched "si8p_short" t=27 grid=16x1',
               'Metrics {}','Prompt 2061, cached 0, limit 128','Metrics {}']
        self.assertEqual([r["batches"] for r in trace_calls(lines)],[[27],[]])
        with self.assertRaisesRegex(ValueError,"missing metrics"):
            trace_calls(lines[:-1])


if __name__=="__main__":
    unittest.main()

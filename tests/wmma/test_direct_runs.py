"""Check the preregistered selector and detection of absent or partial dispatch."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from direct_runs import SHORT, choose, observed
from direct_trace import inspect
from prefill_view import dispatch_labels
from test_iqfix_series import save_csv


class Direct(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.d=Path(root.name)/"direct"
        self.d.mkdir()
        self.csv=self.d.parent/"iqfix/down-ops/down.csv"
        self.csv.parent.mkdir(parents=True)
        (self.d/"spud-prefill.exe").write_bytes(b"test")
        (self.d.parent/"direct-plan.md").write_text("test")
        self.rows=[]
        for q in (4,7,12):
            for t in (473,1435,2060,3022,5129,8192):
                for m in ("fast","skip"):
                    row=dict(code=q,t=t,mode=m,output_sha256="ok",fp_sha256="ok",
                             spill=0,private=0,scratch=0,vs_fp=1.2 if m=="fast" else 1.1)
                    if q==4 and m=="fast" and t==1435:
                        row["spill"]=1
                    if q==7 and t==3022:
                        row["output_sha256"]="wrong"
                    if q==12 and t in (2060,8192):
                        row["vs_fp"]=0.3
                    self.rows.append(row)
        save_csv(self.csv,self.rows)
        with redirect_stdout(io.StringIO()):
            self.arms=choose(self.d)

    def test_selection(self):
        self.assertEqual(self.arms["B"]["SPUD_FP16_DOWN_4"],"skip")
        self.assertNotIn("SPUD_FP16_DOWN_7",self.arms["B"])
        self.assertEqual(self.arms["B"]["SPUD_FP16_DOWN_12"],"fast")
        self.assertEqual(self.arms["B"]["SPUD_I8_PREFILL"],"off")
        self.assertEqual(self.arms["C"]["SPUD_I8_PREFILL"],"iq3")
        save_csv(self.csv,self.rows[:-2])
        with self.assertRaises(ValueError):
            choose(self.d)

    def test_trace(self):
        job=dict(arm="C",label="C-1")
        root=self.d/job["label"]
        (root/"live").mkdir(parents=True)
        (root/"run.json").write_text(json.dumps(dict(env=dict(self.arms["C"],SPUD_I8_TRACE="1"))))
        text=[]
        for n in (512,513,1536,1537):
            for code,limit,layers in ((10,1536,8),(12,512,16)):
                family,mode=("i8","input_fast") if n<=limit else ("fp16","fp_fast")
                if family=="i8":
                    text.append(f'i8-prefill hit "{mode}_{code}" tokens={n}')
                text.append(f'{family}-prefill launched "{mode}_{code}" tokens={n} pairs={n*8*layers}')
            for more in ("extra_skip_7","extra_down_fast_12","extra_down_skip_4"):
                text.append(f'fp16-prefill launched "{more}" tokens={n} pairs={n*8}')
        log=root/"live/worker.log"
        log.write_text("\n".join(text))
        result=list(observed(self.d,job,"trace"))
        save_csv(self.d/"trace-runs.csv",result)
        save_csv(self.d/"speed-runs.csv",[dict(variant="C",task=str(n),prompt=n+1)
                                           for n in (512,513,1536,1537,65536)])
        self.assertEqual(dispatch_labels(self.d),{
            "512":"INT8 XXS + S","513":"INT8 XXS","1536":"INT8 XXS","1537":"FP16"})
        log.write_text("\n".join(text).replace("pairs=32768","pairs=32767",1))
        with self.assertRaises(ValueError):
            list(observed(self.d,job,"trace"))

    def test_segmented_trace(self):
        def tile(t,short):
            record=[]
            for key,layers in (("extra_skip_7",16),("extra_down_skip_4",16),
                               ("extra_down_fast_12",8),("extra_down_fast_7",16),
                               ("fast_10",8),("fast_12",16)):
                direct=short and key.startswith("fast_")
                kernel=("input_" if direct else "fp_")+key if key.startswith("fast_") else key
                prefix="i8" if direct else "fp16"
                for _ in range(layers):
                    if direct:
                        record.append(f"i8-prefill pack tokens={t} bytes={t*2176}")
                    record.append(f'{prefix}-prefill launched "{kernel}" tokens={t} pairs={8*t}')
            return "\n".join(record)
        raw="\n".join((tile(8192,False),tile(8192,False),tile(473,True)))
        prompt=8192*2+473+1
        actual=inspect(raw,prompt,SHORT)
        self.assertEqual(actual["pack"],24)
        self.assertEqual(actual["direct_pairs"],473*8*24)
        self.assertEqual(actual["tiles"],"1x473 XXS+S / 2x8192 FP16")
        with self.assertRaises(ValueError):
            inspect(raw,prompt+1,SHORT)
        with self.assertRaises(ValueError):
            inspect(raw.replace("i8-prefill pack","i8-prefill reuse",1),prompt,SHORT)


if __name__=="__main__":
    unittest.main()

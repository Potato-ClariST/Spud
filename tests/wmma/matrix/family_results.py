"""One entry per variant and shape, retaining every raw pair and parity check."""
import csv
import json
from pathlib import Path
import shutil
import sys

from stats import save, summarize


def export(src, dst):
    plan = json.loads((src/"plan.json").read_text(encoding="utf8"))
    if not plan["completed"]:
        raise ValueError(src)
    dst.mkdir(exist_ok=True)
    for f in src.glob("*.csv"):
        shutil.copyfile(f, dst/f.name)
    if not (src/"times.csv").exists():
        return
    checks = {}
    keys = ["encoding","k","n","t","role"]
    def group(row):
        return tuple(row[k] for k in keys)
    for r in csv.DictReader((src/"checks.csv").open()):
        checks[group(r),r["variant"]] = (not any(json.loads(r["changed_bytes"])) and
                                         r["finite"]=="True" and r["guards"]=="True")
    data = {}
    for r in csv.DictReader((src/"times.csv").open()):
        key=(group(r),r["variant"])
        if not checks[key] or r["pair"] in data.get(key,{}):
            raise ValueError(r)
        data.setdefault(key,{})[r["pair"]]=r
    records = []
    for (shape,variant),pairs in data.items():
        if variant=="base":
            continue
        ref=data[shape,"base"]
        if ref.keys()!=pairs.keys():
            raise ValueError("incomplete pair")
        row=dict(zip(keys,shape))
        row.update(variant=variant,pairs=len(pairs))
        for metric in ["host_us","event_us"]:
            old=[float(ref[i][metric]) for i in pairs]
            new=[float(pairs[i][metric]) for i in pairs]
            gains=[100*(a/b-1) for a,b in zip(old,new)]
            for name,values in [("base",old),("test",new),("gain_pct",gains)]:
                summarize(row,metric+"_"+name,values)
            prefix=metric+"_gain_pct_"
            row[metric+"_stable"]= (len(pairs)>=3 and min(gains)>0 and
                                    row[prefix+"median"]>max(1,2*row[prefix+"mad"]))
        records.append(row)
    save(dst/"summary.csv",records)


if __name__=="__main__":
    source,destination=map(Path,sys.argv[1:3])
    for run in sys.argv[3:]:
        export(source/run,destination/run)

"""Fixed-runtime IQ3 comparisons. One load per arm, each pair in both directions."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time

from replay import load, save, sha
from shared_results import matched, record, summarize, write


ORDERS=["ABC","CBA","BCA","ACB","CAB","BAC"]
TASKS="story,math,code,2k,8k,rust,holdout"
PAIRS=["AB","AC","BC"]


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def choose(d):
    lab=d/"fair-linked"
    path=lab/"fair.csv"
    all_rows=[r for r in read(path) if r["stage"]=="complete"]
    isa={r["name"]:r for r in read(lab/"isa.csv")}
    if len(all_rows)!=24*9 or any(int(r["rounds"])!=6 for r in all_rows):
        raise ValueError("incomplete L0")
    choices={}
    def score(fmt,mode):
        use=[r for r in all_rows if r["fmt"]==fmt and r["mode"]==mode and r["split"]=="repeat"]
        if sorted(int(r["t"]) for r in use)!=[473,1435,2060,3022,5129,8192]:
            raise ValueError("missing development rows")
        return [float(r["vs_fp"]) for r in use]
    eligible=[]
    for code,fmt in ((10,"IQ3_XXS"),(12,"IQ3_S")):
        def clean(mode):
            r=isa["fp_"+mode+"_"+str(code)]
            return not any(int(r[k]) for k in ("private","spill","scratch"))
        options={m:median(score(fmt,"fp_"+m)) for m in ("lean","lut","fast","skip") if clean(m)}
        if not options:
            raise ValueError("all FP16 candidates spill")
        winner=max(options,key=options.get)
        choices[fmt]=dict(selected=winner,scores=options)
        eligible.append(winner)
    options={m:median(score("IQ3_XXS",m)+score("IQ3_S",m)) for m in ("iq_lut","iq_sparse","iq_rows")}
    winner=max(options,key=options.get)
    layout=["iq_lut","iq_sparse","iq_rows"].index(winner)
    choices.update(int8=dict(selected=winner,scores=options),layout=layout,exe_sha256=sha(d/"spud-prefill.exe"),
                   input_sha256=sha(path),isa_sha256=sha(lab/"isa.csv"),xxs=eligible[0],s=eligible[1])
    if (d/"choice.json").exists():
        if load(d/"choice.json")!=choices:
            raise ValueError("selection changed")
    else:
        save(d/"choice.json",choices)
    print(choices,flush=True)
    return choices


def arguments(choice,arm):
    return {
        "A":[],
        "B":["--half-xxs",choice["xxs"],"--half-s",choice["s"]],
        "C":["--mode","iq3","--header","--reuse","--min-pairs","1","--schedule","2",
             "--early","--defer","--layout",str(choice["layout"])]
    }[arm]


def plan(root,choice,stage,group="fixed"):
    orders=ORDERS[:4] if group=="gs" else ORDERS
    for i,order in enumerate(orders if stage=="speed" else ["ABC"],1):
        for arm in order:
            tasks=TASKS if stage=="speed" else "story,2k,8k"
            label=f"{group}-{stage}-{i}-{arm}"
            model=["--model","gs"] if group=="gs" else ["--pinned"]
            flags=[str(root),label,"--lab","iqfix",*model,"--tasks",tasks,"--round","16",*arguments(choice,arm)]
            if stage!="speed":
                flags.append("--"+stage)
            yield dict(pair=i,order=order,arm=arm,label=label,flags=flags)


def check(root,d,choice,group):
    profile=root/"intpref"/"pin-profile.csv" if group=="fixed" else d/"gs-profile.csv"
    for p in (d/"binary.csv",profile):
        for r in read(p):
            if sha(r["Path"])!=r["Hash"].lower():
                raise ValueError("changed binary, lab or profile")
    if sha(d/"spud-prefill.exe")!=choice["exe_sha256"]:
        raise ValueError("changed binary")


def launch(root,d,stage,group):
    choice=choose(d)
    jobs=list(plan(root,choice,stage,group))
    meta=d/(group+"-"+stage+".json")
    if meta.exists() or any((d/j["label"]).exists() for j in jobs):
        raise FileExistsError(meta)
    files=[Path(__file__),Path("tests/wmma/prefill_runs.py"),Path("tests/wmma/shared_results.py"),
           Path("tests/wmma/replay.py"),Path("tests/bench_spud_long.py"),d/"choice.json",root/"fair-plan.md"]
    if group=="gs":
        files.extend([root/"gs-plan.md",d/"gs-profile.csv"])
    save(meta,dict(jobs=jobs,sources={p.name:sha(p) for p in files},start=time.time()))
    for j in jobs:
        check(root,d,choice,group)
        label=j["label"]
        start=time.time()
        with (d/(label+".log")).open("xb") as log:
            p=subprocess.run([sys.executable,"-u","tests/wmma/prefill_runs.py",*j["flags"]],stdout=log,stderr=log)
        save(d/(label+"-done.json"),dict(start=start,end=time.time(),rc=p.returncode))
        print(label,p.returncode,time.time()-start,flush=True)


def results(d,stage,group):
    choice=load(d/"choice.json")
    jobs=load(d/(group+"-"+stage+".json"))["jobs"]
    data=[]
    for j in jobs:
        path=d/j["label"]
        end=d/(j["label"]+"-done.json")
        if not end.exists():
            continue
        if not (path/"live"/"worker.log").exists():
            print("Startup failed",path.name)
            continue
        env=load(path/"run.json")["env"]
        log=(path/"live"/"worker.log").read_text(encoding="utf8",errors="replace")
        kernels=sorted(set(re.findall(r'fp16-prefill launched "([^"]+)"',log)))
        expected=sorted(["fp_"+choice["xxs"]+"_10","fp_"+choice["s"]+"_12"]) if j["arm"]=="B" else []
        ok=(kernels==expected and not load(end)["rc"] and
            int(env.get("SPUD_I8_LAYOUT",0))==(choice["layout"] if j["arm"]=="C" else 0))
        # Shared recorder uses B for INT8 controls only. Preserve this run's real
        # three-way order independently and form each pair below.
        spec=dict(j,arm="B" if j["arm"]=="C" else "A")
        for r in record(path,spec,stage,placement=4959 if group=="gs" else 3200):
            if not ok:
                r["status"]="unexpected FP16 dispatch or process failure"
            r.update(variant=j["arm"],side=j["arm"],series_order=j["order"],fp16_kernels=" ".join(kernels),
                     layout=int(env.get("SPUD_I8_LAYOUT",0)))
            data.append(r)
    out=d/"reports"
    out.mkdir(exist_ok=True)
    write(out/(group+"-"+stage+"-runs.csv"),data)
    if stage!="speed":
        return
    pairs=[]
    stats=[]
    for a,b in PAIRS:
        subset=[]
        for row in data:
            if row["variant"] in (a,b):
                order=row["series_order"]
                subset.append(dict(row,side="A" if row["variant"]==a else "B",
                                  order="AB" if order.index(a)<order.index(b) else "BA"))
        by_key={(r["pair"],r["task"],r["side"]):r for r in subset}
        contrast=[]
        for p in matched(subset):
            p["contrast"]=a+b
            if p["status"]=="recorded":
                l,r=(by_key[p["pair"],p["task"],side] for side in "AB")
                if (l["start_unix"]<r["start_unix"])!=(p["order"]=="AB"):
                    p["status"]="order mismatch"
                if p["task"]=="holdout" and not (l.get("exact") and r.get("exact") and l["prompt"]>65536):
                    p["status"]="holdout invalid"
                if a+b=="AB" and not p["same_ids"]:
                    print("FP16 changed outputs",p["task"],p["pair"])
            contrast.append(p)
        pairs.extend(contrast)
        for row in summarize(contrast):
            stats.append(dict(row,contrast=a+b))
            if row["metric"]=="prefill_tps":
                print(a+b,row["task"],row["valid"],row["same_ids"],row["sign"],round(row.get("pct_median",0),3))
    write(out/(group+"-pairs.csv"),pairs)
    write(out/(group+"-summary.csv"),stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("operation",choices=["select","run","report"])
    ap.add_argument("--stage",choices=["speed","trace","costs"],default="speed")
    ap.add_argument("--group",choices=["fixed","gs"],default="fixed")
    a=ap.parse_args()
    d=a.root/"iqfix"
    if a.operation=="select":
        choose(d)
    if a.operation=="run":
        launch(a.root,d,a.stage,a.group)
    if a.operation=="report":
        results(d,a.stage,a.group)

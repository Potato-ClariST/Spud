"""Serial inference, private speed-gate copies, and immutable paired schedules."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from statistics import median

import measure
from replay import load, monitor, save, sha
from report import write
from shared_results import matched, summarize
from direct_runs import SHORT as DIRECT_IQ3

KEYS = dict(q5=["q5_in","q5_in_full","q5_out","q5_out_full"],gqa=["mixed","sparse"],
            scan=["scan"],conv=["conv"],hc=["hc"],norm=["norm"],down=["hcdown"],base=[],iq3=["xxs","iq3s"])
SHORT = ("warm","dev22","dev68","story","math","code","2k","8k")
TASKS = dict(speed=measure.FORMAL, trace=(*SHORT,"sparse"), costs=(*SHORT,"sparse"),
             smoke=SHORT, develop=("warm","dev22","dev68","2k","8k","sparse"),
             long=("warm","holdout"), bridge=("warm","story","math","code","2k","8k"))
MARKS = {1:"q5_in",2:"q5_in_full",4:"q5_out",8:"q5_out_full",16:"sparse",32:"mixed",
         64:"scan",128:"conv",256:"norm",512:"hc",1024:"xxs",2048:"iq3s",4096:"hcdown"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def verify(folder):
    for path in (folder/"binary.csv",folder/"modules.csv"):
        for r in read(path):
            if r["Hash"].lower() != sha(r["Path"]):
                raise ValueError("changed linked file "+r["Path"])
    return load(folder/"selection.json")


def required(mode, selection, stage, tasks):
    needed = {key for op in mode.split(",") for key in KEYS[op] if key in selection}
    if stage == "gate":
        needed -= {"sparse","q5_in_full","q5_out_full","conv"}
    if "sparse" not in tasks and "rust" not in tasks and "holdout" not in tasks:
        needed.discard("sparse")
    if tasks == ("warm","holdout"):
        needed -= {"q5_in","q5_out"}
    return sorted(needed)


def make_plan(root, folder, specification, stage, dest):
    if dest.exists():
        raise FileExistsError(dest)
    selection = verify(folder)
    base = measure.check(root)
    spec = load(specification)
    sequence = spec["sequence"]
    arms = spec["arms"]
    if any(Counter(s)!=Counter(arms.keys()) for s in sequence):
        raise ValueError("each block must contain exactly one of each arm")
    if stage=="speed":
        n = len(sequence)
        if n<4 or n%2 or "A" not in arms or arms["A"]!="base":
            raise ValueError("unbalanced formal series")
        for i in range(0,n,2):
            if sequence[i+1]!=sequence[i][::-1]:
                raise ValueError("orders must reverse within pairs of blocks")
    tasks = TASKS.get(stage,())
    jobs = []
    for i, order in enumerate(sequence,1):
        for label in order:
            mode = arms[label]
            keys = required(mode, selection, stage, tasks)
            settings = dict(base,SPUD_PIPELINE=mode)
            if label in spec.get("int8",{}):
                xxs,iq3s=spec["int8"][label]
                settings.update(DIRECT_IQ3)
                settings.update(SPUD_I8_DIRECT_MAX=str(xxs), SPUD_I8_DIRECT_S_MAX=str(iq3s))
                if stage=="trace":
                    settings["SPUD_I8_TRACE"]="1"
            elif "iq3" in mode.split(","):
                raise ValueError("explicit IQ3 limits are required")
            if stage=="trace":
                settings["SPUD_PIPELINE_TRACE"]="1"
            jobs.append(dict(variant=label, pair=i, series_order=order, label=f"{stage}-{i}-{label}",
                             settings=settings, need_slots=keys, require=sorted({selection[k] for k in keys})))
    paths = [Path(__file__),Path(measure.__file__),Path("tests/bench_spud_long.py"),folder/"binary.csv",
             root/"pipeline/plan.md",folder/"selection.json",root/measure.BASE/"inputs.json",
             *[Path("tests/wmma")/x for x in ("replay.py","report.py","shared_results.py")]]
    dest.mkdir(parents=True)
    save(dest/"plan.json",dict(stage=stage,jobs=jobs,source=spec,source_sha256=sha(specification),
          start=time.time(),tasks=tasks,round_id=spec.get("round_id",18),
          fingerprints={str(f.resolve()):sha(f) for f in paths}, executable=str(folder/"spud-pipeline.exe"),
          model_hash=read(root/"pipeline/model-hash.csv")[0]["Hash"]))


def gate(root, out, exe, job, config, case):
    state = out.with_suffix(".reference.json")
    before = root/"direct/gate-B-before.json"
    with state.open("xb") as f:
        f.write(before.read_bytes())
    measure.configure(root, job["settings"])
    cmd = [sys.executable,"-B","-u","tests/bench_long_tasks.py","--engine","spud","--family","Qwen4",
           "--cli",str(exe),"--model",case["model"],"--gate",str(state),"--out",str(out),
           "--","--environment",case["cmd"][7],"--trust-verified"]
    save(out.with_suffix(".cmd.json"),dict(cmd=cmd,env=job["settings"],initial=sha(before),start=time.time()))
    diag=out.with_suffix(".diag")
    diag.mkdir()
    stop=threading.Event()
    mon=threading.Thread(target=monitor,args=(stop,Path(config["telemetry"]),diag),daemon=True)
    mon.start()
    try:
        with out.with_suffix(".log").open("xb") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=log).returncode
    finally:
        stop.set()
        mon.join(5)
    decision=load(out/"gate.json") if (out/"gate.json").exists() else {}
    print(out.name,"gate",rc,decision.get("decision"),decision.get("gains"),decision.get("regressions"),flush=True)
    if rc or decision.get("decision") not in ("skip","advanced"):
        raise RuntimeError("gate stopped "+out.name)
    check_launches(out,job)


def check_launches(out,job):
    text=(out/"live/worker.log" if (out/"live/worker.log").is_file() else out/"worker.log").read_text(
        encoding="utf8",errors="replace")
    events = [dict(symbol=k,slot=MARKS[int(s)],grid_x=int(x),grid_y=int(y),u3=int(a),u4=int(b),
                   u5=int(c),u6=int(d),u8=int(e),u7=int(f)) for k,s,x,y,a,b,c,d,e,f in re.findall(
              r'pipeline launched "([^"]+)" slot=(\d+) grid=(\d+)x(\d+) u3=(\d+) u4=(\d+) u5=(\d+) u6=(\d+) u8=(\d+) u7=(\d+)',text)]
    if events:
        write(out/"dispatch.csv",events)
    found={v["slot"] for v in events}
    required=set(job["need_slots"])
    permitted={k for mode in job["settings"]["SPUD_PIPELINE"].split(",") for k in KEYS[mode]}
    if not required.issubset(found) or found-permitted:
        raise ValueError(f"{out.name} actual {found}, expected {required}, allowed {permitted}")
    return events


def launch(root,folder,dest,allow_continue=False):
    info=load(dest/"plan.json")
    verify(folder)
    stage=info["stage"]
    case, requests, config=measure.prepare(root,[k for k in info["tasks"] if k!="sparse"],info["round_id"])
    if "sparse" in info["tasks"]:
        raw=load(root/"pipeline/capture-input.json")
        requests.append(("sparse",raw["body"],raw["ids"]))
    exe=Path(info["executable"])
    for job in info["jobs"]:
        out=dest/job["label"]
        if allow_continue and (out/"complete.json").is_file():
            continue
        for k,digest in info["fingerprints"].items():
            if sha(k)!=digest:
                raise ValueError("changed component "+k)
        measure.check(root)
        if stage=="gate":
            gate(root,out,exe,job,config,case)
        else:
            detail={k:v for k,v in job.items() if k not in ("settings","label")}
            rows=measure.run(root,out,case,requests,config,info["round_id"],job["settings"],exe,stage,detail)
            errors = [r["task"]+" "+r["status"] for r in rows if r["status"]!="recorded"]
            if errors or tuple(r["task"] for r in rows)!=tuple(info["tasks"]):
                raise ValueError(f"review results {out.name}: {errors}")
            check_launches(out,job)
        save(out/"complete.json",dict(done=time.time(),plan_sha256=sha(dest/"plan.json")))


def results(dest):
    info=load(dest/"plan.json")
    stage=info["stage"]
    rows=[]
    for job in info["jobs"]:
        folder=dest/job["label"]
        status=load(folder/"complete.json")
        if status["plan_sha256"]!=sha(dest/"plan.json"):
            raise ValueError("schedule changed")
        case=load(folder/"run.json")
        if case["env"]!=job["settings"] or case["variant"]!=job["variant"]:
            raise ValueError("incorrect policy")
        checks=check_launches(folder,job)
        rows.extend(measure.collect(folder))
    write(dest/"runs.csv",rows)
    if stage!="speed":
        return
    arms=info["source"]["arms"]
    index={(r["pair"],r["variant"],r["task"]):r for r in rows}
    if len(index)!=len(rows) or len(rows)!=len(info["jobs"])*len(info["tasks"]):
        raise ValueError("incomplete sample matrix")
    pairs, aggregate=[],[]
    for label in arms:
        if label=="A":
            continue
        both=[]
        for row in rows:
            if row["variant"] not in ("A",label):
                continue
            order=row["series_order"]
            both.append(dict(row,side="A" if row["variant"]=="A" else "B",
                             order="AB" if order.index("A")<order.index(label) else "BA"))
        items=[]
        for p in matched(both):
            a,b=(index[p["pair"],v,p["task"]] for v in ("A",label))
            if (a["start_unix"] < b["start_unix"])!=(p["order"]=="AB"):
                p["status"]="chronology"
            if a["profile_id"]!=b["profile_id"]:
                p["status"]="profile changed"
            p.update(variant=label,same_mtp=all(a.get(k)==b.get(k) for k in
                     ("proposed","accepted","verified_rows","rounds")),same_answer=a.get("answer_sha256")==b.get("answer_sha256"))
            items.append(p)
        pairs.extend(items)
        for row in summarize(items):
            key=row["metric"]+"_pct"
            sample=[p for p in items if p["task"]==row["task"] and p["status"]=="recorded" and key in p]
            by=[[p[key] for p in sample if p["order"]==order] for order in ("AB","BA")]
            equal=(len(by[0])==len(by[1]) and len(by[0])>=2)
            overlap=equal and max(min(a) for a in by) <= min(max(a) for a in by)
            direction=row["sign"] if overlap and row["same_ids"]==len(sample) else "insufficient"
            aggregate.append(dict(row,variant=label,order_overlap=overlap,direction=direction))
            if row["metric"]=="prefill_tps":
                print(label,row["task"],row["valid"],row["same_ids"],round(row.get("pct_median",0),3),direction)
    write(dest/"pairs.csv",pairs)
    write(dest/"summary.csv",aggregate)
    if any(p["status"]!="recorded" for p in pairs):
        raise ValueError("invalid measurements")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    p.add_argument("stage",choices=["gate","report",*TASKS])
    p.add_argument("name")
    p.add_argument("--spec",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    root=args.root.resolve()
    base=root/"pipeline"/args.tag
    dest=base/args.name
    if args.stage!="report":
        if not args.resume:
            make_plan(root,base,args.spec,args.stage,dest)
        elif load(dest/"plan.json")["stage"]!=args.stage:
            raise ValueError("stage mismatch")
        launch(root,base,dest,args.resume)
    if args.stage!="gate":
        results(dest)

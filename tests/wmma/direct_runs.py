"""Isolated short-tile dispatch. Control A = corrected IQ3, B adds FP16, C adds short INT8."""
import argparse
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import threading
import time

import report
from iqfix_series import ORDERS, PAIRS, read
from replay import encode, load, monitor, prompts, save, sha, spud
from shared_results import matched, summarize, write

TASKS=("warm","dev22","dev68","story","math","code","2k","8k","rust","holdout")
ROUND=17
SHORT={"SPUD_I8_PREFILL":"iq3","SPUD_I8_HEADER":"1","SPUD_I8_REUSE":"1",
       "SPUD_I8_MIN_PAIRS":"1","SPUD_I8_SCHEDULE":"2","SPUD_I8_EARLY":"1",
       "SPUD_I8_DEFER":"1","SPUD_I8_LAYOUT":"2","SPUD_I8_DIRECT_MAX":"1536",
       "SPUD_I8_DIRECT_S_MAX":"512"}


def choose(d):
    # Only the four preregistered T on the first layers influence selection.
    down=read(d.parent/"iqfix/down-ops/down.csv")
    sel={}
    for q in (4,7,12):
        modes={}
        for m in ("fast","skip"):
            xs=[x for x in down if x["mode"]==m and int(x["code"])==q and int(x["t"]) in (473,1435,3022,5129)]
            if sorted(int(x["t"]) for x in xs)!=[473,1435,3022,5129]:
                raise ValueError("down inputs missing")
            if not all(x["output_sha256"]==x["fp_sha256"] and
                       all(int(x[k])==0 for k in ("spill","private","scratch")) and float(x["vs_fp"])>1 for x in xs):
                continue
            modes[m]=median(float(x["vs_fp"]) for x in xs)
        if modes:
            sel[f"SPUD_FP16_DOWN_{q}"]=max(modes,key=modes.get)
    ctrl=dict(SPUD_FP16_IQ3_XXS="fast",SPUD_FP16_IQ3_S="fast",SPUD_I8_PREFILL="off")
    base=dict(ctrl,SPUD_FP16_GATE_7="skip",**sel)
    arms=dict(A=ctrl,B=base,C={**base,**SHORT})
    cfg=dict(arms=arms,exe_sha256=sha(d/"spud-prefill.exe"),protocol_sha256=sha(d.parent/"direct-plan.md"),
             down_sha256=sha(d.parent/"iqfix/down-ops/down.csv"))
    file=d/"dispatch.json"
    if file.exists():
        if cfg!=load(file):
            raise ValueError("selection changed")
    else:
        save(file,cfg)
    print(cfg,flush=True)
    return arms


def guard(d):
    for path in (d/"binary.csv", d.parent/"intpref/pin-profile.csv"):
        for r in read(path):
            if r["Hash"].lower()!=sha(r["Path"]):
                raise ValueError("binary, stage or profile drift")
    config=load(d/"dispatch.json")
    if sha(d/"spud-prefill.exe")!=config["exe_sha256"] or config["protocol_sha256"]!=sha(d.parent/"direct-plan.md"):
        raise ValueError("changed direct trial")
    return config["arms"]


def inputs(root,trace=False):
    original=load(root/"v35.json")
    case=original["cases"]["v35-iq3s-spud-auto"]
    cli=Path(original["cli"])
    model=Path(case["model"])
    if case["cmd"][6:8]!=["--environment","v35-iq3s-auto"] or case.get("tune"):
        raise ValueError("saved configuration missing")
    case["cmd"][0]=str(root/"direct/spud-prefill.exe")
    case["cmd"][7]="v35-iq3s-intpref-pin"
    seed=load(root/"intpref/capture-iq3s/inputs.json")
    request=[]
    for name in TASKS:
        if trace and name in ("rust","holdout"):
            continue
        if name not in ("dev22","dev68"):
            request.extend(prompts(str(cli),str(model),[name],ROUND))
            continue
        b=dict(seed[name]["body"],max_tokens=128)
        ids=encode(str(cli),str(model),json.dumps(b),model.stat().st_mtime_ns,cli.stat().st_mtime_ns)
        if list(ids)!=seed[name]["ids"] or len(ids)!={"dev22":474,"dev68":1436}[name]:
            raise ValueError("changed development tokens")
        request.append((name,b,ids))
    return case,request,original


def configure(d,arm,trace=False):
    arm_config=guard(d)[arm]
    for k in list(os.environ):
        if k.startswith("SPUD_"):
            del os.environ[k]
    os.environ.update(arm_config,LOCALAPPDATA=str(d.parent/"private"))
    if trace:
        os.environ["SPUD_I8_TRACE"]="1"
    return {k:v for k,v in os.environ.items() if k.startswith("SPUD_")}


def gate(d):
    case,_,_=inputs(d.parent,True)
    for arm in "ABC":
        env=configure(d,arm)
        out=d/("gate-"+arm)
        if out.exists() or out.with_suffix(".log").exists():
            raise FileExistsError(out)
        before=d.parent/"overlap/gate-pin-base-reference.json"
        state=d/("gate-"+arm+"-reference.json")
        for dest in (d/("gate-"+arm+"-before.json"),state):
            with dest.open("xb") as stream:
                stream.write(before.read_bytes())
        cmd=[sys.executable,"-u","tests/bench_long_tasks.py","--engine","spud","--family","Qwen4",
             "--cli",case["cmd"][0],"--model",case["model"],"--gate",str(state),"--out",str(out),
             "--","--environment",case["cmd"][7],"--trust-verified"]
        save(d/("gate-"+arm+"-cmd.json"),dict(cmd=cmd,env=env,initial=sha(before),start=time.time()))
        with out.with_suffix(".log").open("xb") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=log).returncode
        meta=load(out/"gate.json") if (out/"gate.json").exists() else {}
        print("gate",arm,rc,meta.get("decision"),meta.get("regressions"),flush=True)
        if rc or not meta:
            raise RuntimeError("inspect gate "+arm)


def run(d,trace=False):
    case,request,original=inputs(d.parent,trace)
    stage="trace" if trace else "speed"
    schedule=["ABC"] if trace else ORDERS[:4]
    jobs=[dict(label=f"direct-{stage}-{i}-{v}",arm=v,pair=i,order=o)
          for i,o in enumerate(schedule,1) for v in o]
    files=[Path(__file__),Path("tests/bench_spud_long.py"),d/"dispatch.json",d/"binary.csv",
           *[Path("tests/wmma")/name for name in ("report.py","replay.py","shared_results.py")]]
    manifest=d/(stage+".json")
    if manifest.exists() or any((d/j["label"]).exists() for j in jobs):
        raise FileExistsError(manifest)
    save(manifest,dict(jobs=jobs,start=time.time(),sources={p.name:sha(p) for p in files}))
    for j in jobs:
        env=configure(d,j["arm"],trace)
        out=d/j["label"]
        out.mkdir()
        save(out/"inputs.json",{name:dict(body=b,ids=ids) for name,b,ids in request})
        start=time.time()
        save(out/"run.json",dict(case,env=env,recorder_sha256=sha(__file__),start_unix=start,
                                 tasks=[r[0] for r in request],cli_sha256=sha(original["cli"]),
                                 exe_sha256=sha(case["cmd"][0]),round=ROUND))
        event=threading.Event()
        mon=threading.Thread(target=monitor,args=(event,Path(original["telemetry"]),out),daemon=True)
        mon.start()
        try:
            spud(case["cmd"],out,request,case,ROUND)
        finally:
            event.set()
            mon.join(5)
            save(out/"elapsed.json",dict(seconds=time.time()-start))
        print("finished",out.name,time.time()-start,flush=True)


def launches(text):
    return [(k,int(n),int(p)) for k,n,p in re.findall(
        r'(?:fp16|i8)-prefill launched "([^"]+)" tokens=(\d+) pairs=(\d+)',text)]


def observed(d,j,stage):
    p=d/j["label"]
    log=(p/"live/worker.log").read_text(encoding="utf8",errors="replace")
    info=load(p/"run.json")
    arm=j["arm"]
    opt=load(d/"dispatch.json")["arms"][arm]
    kernels={k for k,_,_ in launches(log)}
    hits=set(re.findall(r'i8-prefill hit "([^"]+)"',log))
    need={"fp_fast_10","fp_fast_12"}
    for key,kind in opt.items():
        if key.startswith("SPUD_FP16_GATE_"):
            need.add("extra_"+kind+"_"+key.split("_")[-1])
        if key.startswith("SPUD_FP16_DOWN_"):
            need.add("extra_down_"+kind+"_"+key.split("_")[-1])
    want={"input_fast_10","input_fast_12"} if arm=="C" else set()
    expect=dict(opt,SPUD_I8_TRACE="1") if stage=="trace" else opt
    if info["env"]!=expect or hits!=want or kernels!=(need|want if stage=="trace" else need):
        raise ValueError((p.name,"dispatch mismatch",info["env"],kernels,hits,need,want))
    if stage=="trace":
        ctr=Counter()
        for key,n,num in launches(log):
            ctr[n,key,"calls"]+=1
            ctr[n,key,"pairs"]+=num
        for n in sorted({k[0] for k in ctr}):
            if n<128:
                raise ValueError("unexpected short dispatch")
            for suffix,limit,layers in [("10",1536,8),("12",512,16)]:
                kernel=("input_fast_" if arm=="C" and n<=limit else "fp_fast_")+suffix
                if ctr[n,kernel,"pairs"]!=n*8*layers:
                    raise ValueError((arm,n,kernel,ctr[n,kernel,"pairs"]))
            for kernel in sorted(kernels):
                yield dict(arm=arm,t=n,kernel=kernel,launches=ctr[n,kernel,"calls"],
                           pairs=ctr[n,kernel,"pairs"],log_sha256=sha(p/"live/worker.log"))
        return
    for r in report.collect(p,None):
        if r["task"]=="session":
            raise ValueError("session error")
        path=p/(r["task"]+".json")
        raw=load(path)
        w=raw["worker"]
        pre=w.get("prefill_stream",{})
        r.update(variant=arm,pair=j["pair"],series_order=j["order"],round_id=ROUND,stage=stage,
                 greedy=w.get("greedy"),threads=w.get("threads"),profile_id=sha(p/"show.json"),
                 result_sha256=sha(path),answer_sha256=raw.get("answer_sha256"),
                 fp16_session=" ".join(sorted(need)),int8_session=" ".join(sorted(hits)),
                 min_dxgi_margin=w.get("min_dxgi_margin"),transfers=pre.get("transfers"),
                 stream_pairs=pre.get("pairs"),pcie_hardware_bytes=None)
        if pre.get("pairs") is not None and w["prompt"]>1 and not w["cached"]:
            r["resident_pair_fraction_est"]=1-pre["pairs"]/(320*(w["prompt"]-1))
        if (r["mode"],r["gpu_experts"],r["ctx"],r["kv_k"],r["kv_v"],r["tile"],r["threads"],r["cached"])!=(
                "mtp-2",3200,262144,"q8","q8",4096,8,0):
            r["status"]="check placement, cache or mode"
        if r["task"]!="warm" and (r["verified"]!="nonzero counters" or not r.get("decode_tps")):
            r["status"]="missing delivery or draft verification"
        yield r


def results(d,trace=False):
    stage="trace" if trace else "speed"
    report.TASKS=TASKS
    rows=[r for job in load(d/(stage+".json"))["jobs"] for r in observed(d,job,stage)]
    write(d/(stage+"-runs.csv"),rows)
    if trace:
        print("checked trace",len(rows))
        return
    ids={(int(r["pair"]),r["variant"],r["task"]) for r in rows}
    if ids!=set(itertools.product(range(1,5),"ABC",TASKS)) or len(ids)!=len(rows):
        raise ValueError("incomplete matrix")
    pairs=[]
    summary=[]
    for a,b in PAIRS:
        chosen=[]
        for r in rows:
            arm=r["variant"]
            if arm not in (a,b):
                continue
            order=r["series_order"]
            chosen.append(dict(r,side="A" if arm==a else "B",order="AB" if order.index(a)<order.index(b) else "BA"))
        index={(r["pair"],r["side"],r["task"]):r for r in chosen}
        items=[]
        for p in matched(chosen):
            x,y=(index[p["pair"],key,p["task"]] for key in "AB")
            if (x["start_unix"]<y["start_unix"])!=(p["order"]=="AB"):
                p["status"]="process order"
            p.update(contrast=a+b,same_mtp=all(x.get(t)==y.get(t) for t in ("accepted","proposed","rounds","verified_rows")))
            items.append(p)
        pairs.extend(items)
        for r in summarize(items):
            if r["metric"]=="prefill_tps":
                print(a+b,r["task"],r["valid"],r["same_ids"],round(r.get("pct_median",0),3),r["sign"])
            summary.append(dict(r,contrast=a+b))
    write(d/"speed-pairs.csv",pairs)
    write(d/"speed-summary.csv",summary)
    if any(p["status"]!="recorded" for p in pairs):
        raise ValueError("invalid samples")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("operation",choices=["select","gate","run","report"])
    ap.add_argument("--trace",action="store_true")
    args=ap.parse_args()
    lab=args.root.resolve()/"direct"
    if args.operation=="select":
        choose(lab)
    elif args.operation=="gate":
        gate(lab)
    elif args.operation=="run":
        run(lab,args.trace)
    else:
        results(lab,args.trace)

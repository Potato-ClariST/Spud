"""Plan and execute reproducible serial, paired, fixed-profile experiments."""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import session
from session import DENSE, HERE, SHORT, configure, environment, invoke, load, q4, report, requests, save, series, sha, write
from shared_results import matched, summarize

ORDERS=("AB","BA","AB","BA")
PATTERN=r'shared launched "(\w+)" rule=(\d+) group=(\w+) op=(\w+) k=(\d+) r=(\d+) t=(\d+) grid=(\d+)x(\d+) threads=(\d+)'
LABELS="symbol rule group op k rows tokens grid_x grid_y threads".split()


def verify(folder):
    for file in ("binary.csv","modules.csv"):
        for entry in series.read(folder/file):
            if sha(entry["Path"])!=entry["Hash"].lower():
                raise ValueError("changed component "+entry["Path"])
    return folder/"spud-shared.exe"


def digest(out,recipe,job):
    """A record is emitted only after hipModuleLaunchKernel succeeds."""
    path = out/"live/worker.log"
    if not path.exists():
        path=out/"worker.log"
    text=path.read_text(encoding="utf8",errors="replace")
    records=Counter(re.findall(PATTERN,text))
    original=Counter(re.findall(r'shared original "(\w+)" op=(\w+) k=(\d+) r=(\d+) t=(\d+)',text))
    reused=set(re.findall(r'shared reused "([^"]+)"',text))
    if original:
        write(out/"original.csv",[dict(zip(["kernel","op","k","rows","tokens"],k),calls=v) for k,v in original.items()])
    rows=[]
    for values,count in records.items():
        rec=dict(zip(LABELS,values),calls=count)
        rule=recipe["rules"][int(rec["rule"])]
        for k in ("op","group","symbol"):
            if rule[k]!=rec[k]:
                raise ValueError("rule mismatch "+k)
        if [int(rec["k"]),int(rec["rows"])] not in rule["shapes"]:
            raise ValueError("unexpected matrix")
        if not rule["range"][0]<=int(rec["tokens"])<=rule["range"][1]:
            raise ValueError("unexpected batch")
        rows.append(rec)
    if rows:
        write(out/"dispatch.csv",rows)
    groups={r["group"] for r in rows}
    if reused:
        groups.add("reuse")
    plan=set(job["enabled"])
    info=dict(groups=sorted(groups),requested=sorted(plan),missing=sorted(plan-groups),reused=sorted(reused),
              pipeline=sorted(set(re.findall(r'pipeline launched "(\w+)"',text))),
              fp16=sorted(set(re.findall(r'fp16-prefill launched "(\w+)"',text))),
              fallback="shared fallback" in text)
    save(out/"evidence.json",info)
    if groups-plan or info["fallback"] or "i8-prefill hit" in text:
        raise ValueError("unexpected dispatch "+str(info))
    return info


def inputs(root,model,cfg,case,tasks,round_id):
    folder=root/"shared/requests"
    folder.mkdir(exist_ok=True)
    # Tokenizations never cross tokenizer/model identity. Long prompts have
    # their own round. The request itself is copied to every measured worker.
    data={}
    for keys,idx in (([k for k in tasks if k!="holdout"],0),(["holdout"] if "holdout" in tasks else [],round_id)):
        if not keys:
            continue
        cache=folder/(model+"-"+str(idx)+".json")
        if cache.exists():
            f=load(cache)
            if f["model"]!=case["model"] or f["cli"]!=case["cli_sha256"]:
                raise ValueError("cached tokenizer or model changed")
            req=f["data"]
        else:
            batch=keys if idx else list(SHORT)+(["inventory"] if model=="nano" else [])+["rust"]
            req=requests(cfg,case,batch,idx)
            save(cache,dict(model=case["model"],cli=case["cli_sha256"],data=req))
        data.update({k:req[k] for k in keys})
    return {k:data[k] for k in tasks}


def build_plan(root,folder,dest,model,stage,round_id,selection):
    cfg,case,base,gate,profile,local=environment(root,model)
    exe=verify(folder)
    recipe=load(folder/"recipe.json")
    allowed={r["group"] for r in recipe["rules"]}
    if recipe.get("reuse"):
        allowed.add("reuse")
    if not selection or set(selection)-allowed:
        raise ValueError("unexpected groups")
    dest.mkdir()
    full=(*SHORT,*(["inventory"] if model=="nano" else []),"rust","holdout")
    tasks=dict(gate=(),trace=("warm","2k","8k"),bridge=SHORT,costs=("warm","2k","8k"),
               replay=("warm","2k","8k"),long=("warm","holdout"),short=SHORT,speed=full)[stage]
    data=inputs(root,model,cfg,case,tasks,round_id)
    if stage=="costs" and model not in DENSE:
        inp=load(root/"pipeline/capture-input.json")
        data["sparse"]=dict(body=inp["body"],ids=inp["ids"])
    save(dest/"requests.json",data)
    jobs=[]
    sequence=ORDERS if stage in ("speed","short") else (("B",) if stage in ("long","gate","trace") else ("AB",))
    for pair,order in enumerate(sequence,1):
        for side in order:
            enabled=selection if side=="B" else []
            groups=[k for k in enabled if k!="reuse"]
            settings=dict(base,SPUD_SHARED=",".join(groups) or "off",
                          SPUD_SHARED_REUSE="1" if "reuse" in enabled else "0")
            if stage=="trace":
                settings["SPUD_SHARED_TRACE"]="1"
                if model not in DENSE:
                    settings["SPUD_PIPELINE_TRACE"]="1"
            jobs.append(dict(side=side,order=order,pair=pair,variant=side,enabled=enabled,
                             settings=settings,label=f"{stage}-{pair}-{side}"))
    files=[HERE/"evaluate.py", HERE/"session.py",HERE.parent/"replay.py",HERE.parent/"shared_results.py",
           HERE.parent/"report.py",HERE.parent/"pipeline/q4.py",HERE.parent.parent/"bench_spud_long.py",
           HERE.parent.parent/"bench_long_tasks.py",HERE.parent.parent/"speed_gate.py",
           folder/"binary.csv",dest/"requests.json",profile,gate,root/"shared/plan.md"]
    m=Path(case["model"])
    save(dest/"plan.json",dict(start=time.time(),stage=stage,round_id=round_id,model=model,case=case,
         exe=str(exe),jobs=jobs,tasks=list(data),gate=str(gate),local=str(local),weight=[m.stat().st_size,m.stat().st_mtime_ns],
         fingerprints={str(f.resolve()):sha(f) for f in files}))


def gate_run(out,plan,job,cfg):
    ref=out.with_suffix(".reference.json")
    if ref.exists() or out.exists():
        raise FileExistsError(ref)
    shutil.copyfile(plan["gate"],ref)
    case=plan["case"]
    configure(job["settings"],plan["local"])
    cmd=[sys.executable,"-B","-u","tests/bench_long_tasks.py","--engine","spud","--family",case["family"],
         "--cli",plan["exe"],"--model",case["model"],"--gate",str(ref),"--out",str(out),"--",
         "--environment",case["cmd"][7],"--trust-verified"]
    save(out.with_suffix(".cmd.json"),dict(cmd=cmd,env=job["settings"],start=time.time(),reference=sha(ref)))
    diag=out.with_suffix(".diag")
    diag.mkdir()
    with out.with_suffix(".log").open("xb") as log,q4.sensors(cfg,diag):
        status=subprocess.run(cmd,stdout=log,stderr=log).returncode
    gate=load(out/"gate.json") if (out/"gate.json").is_file() else {}
    print("gate",status,gate.get("decision"),gate.get("gains"),gate.get("regressions"),flush=True)
    if status or gate.get("decision") not in ("skip","advanced"):
        raise ValueError("gate requires review")


def observations(out,plan,job):
    report.TASKS=plan["tasks"]
    model=plan["model"]
    case=load(out/"run.json")
    expected=plan["case"]
    if case["env"]!=job["settings"] or case["cmd"][1:]!=expected["cmd"][1:]:
        raise ValueError("configuration mismatch")
    evidence=load(out/"evidence.json")
    data=load(out/"inputs.json")
    profile=load(out/"show.json")
    if profile["profile_key"]!=load(Path(plan["gate"]))["profile_key"]:
        raise ValueError("profile changed")
    for row in report.collect(out,None):
        task=row["task"]
        raw=load(out/(task+".json"))
        w=raw["worker"]
        prompt=data[task]
        body=prompt["body"]
        stream=w.get("prefill_stream") or {}
        # Dense/Nano expose the request sampler, but no worker greedy boolean.
        row.update(stage="speed" if plan["stage"]=="short" else plan["stage"],order=job["order"],
                   round_id=plan["round_id"],profile_id=sha(out/"show.json"),result_sha256=sha(out/(task+".json")),
                   answer_sha256=raw.get("answer_sha256"),seed=body.get("seed"),temperature=body.get("temperature"),
                   greedy=w.get("greedy",body.get("temperature")==0),
                   greedy_source="worker" if "greedy" in w else "request",
                   min_dxgi_margin=w.get("min_dxgi_margin"),peak_commit=w.get("peak_commit"),threads=w.get("threads"),
                   transfers=stream.get("transfers"),stream_pairs=stream.get("pairs"),pcie_hardware_bytes=None,
                   show_s=load(out/"show-time.json")["elapsed_s"],active=" ".join(evidence["groups"]),
                   original=" ".join(evidence["pipeline"]),expected_ids=len(prompt["ids"]))
        if model not in DENSE and stream.get("pairs") is not None and row["prompt"]>1 and not row["cached"]:
            row["resident_pair_fraction_est"]=1-stream["pairs"]/(320*(w["prompt"]-1))
        errors=[]
        if row["status"]!="recorded":
            errors.append(row["status"])
        if row["prompt"]!=len(prompt["ids"]) or row["cached"]!=0:
            errors.append("input count or cache mismatch")
        tile=dict(muse=1024,nano=8192,iq3=4096,q4=4096)[model]
        if (row["mode"],row["ctx"],row["kv_k"],row["kv_v"],row["tile"])!=(expected["expected_mode"],262144,"q8","q8",tile):
            errors.append("runtime settings")
        if model not in DENSE and (w.get("threads"), row["gpu_experts"])!=(8,3200 if model=="iq3" else 2112):
            errors.append("placement")
        if task!="warm":
            if not row.get("decode_tps") or not row.get("ttft_s") or not row.get("tokens_sha256"):
                errors.append("output delivery")
            if expected["expected_mode"]!="off" and row.get("verified")!="nonzero counters":
                errors.append("verification evidence")
        if evidence["missing"] and plan["stage"] in ("speed","short"):
            errors.append("missing kernel")
        row["status"]=", ".join(errors) or "recorded"
        yield row


def execute(root,folder,dest,resume,through=len(ORDERS)):
    cfg=load(root/"v35.json")
    plan=load(dest/"plan.json")
    data=load(dest/"requests.json")
    recipe=load(folder/"recipe.json")
    stage=plan["stage"]
    results=[]
    for job in plan["jobs"]:
        if job["pair"]>through:
            print("paused at pair boundary",through,"of",len(ORDERS),flush=True)
            return
        out=dest/job["label"]
        exe=verify(folder)
        if any(sha(p)!=h for p,h in plan["fingerprints"].items()):
            raise ValueError("component changed")
        w=Path(plan["case"]["model"]).stat()
        if plan["weight"]!=[w.st_size,w.st_mtime_ns]:
            raise ValueError("weights changed")
        if resume and (out/"complete.json").exists():
            if load(out/"complete.json")["plan"]!=sha(dest/"plan.json"):
                raise ValueError("plan changed")
            if stage!="gate":
                results.extend(observations(out,plan,job))
            continue
        if stage=="gate":
            gate_run(out,plan,job,cfg)
        else:
            invoke(out,cfg,plan["case"],job["settings"],plan["local"],exe,data,plan["round_id"],stage,
                   variant=job["variant"],pair=job["pair"],side=job["side"],order=job["order"])
        active=digest(out,recipe,job)
        errors=[]
        if stage!="gate":
            rows=list(observations(out,plan,job))
            write(out/"recorded.csv",rows)
            results.extend(rows)
            if [r["task"] for r in rows]!=list(data):
                raise ValueError("missing measurements")
            errors=[(r["task"],r["status"]) for r in rows if r["status"]!="recorded"]
        print(plan["model"],job["label"],"active",active["groups"],"missing",active["missing"],"errors",errors,flush=True)
        if any(e!="unverified holdout" for _,e in errors):
            raise ValueError("technical failure "+str(errors))
        save(out/"complete.json",dict(plan=sha(dest/"plan.json"),done=time.time(),errors=errors))
        if results:
            write(dest/"runs.csv",results)
    if stage in ("speed","short"):
        pairs=list(matched(results))
        write(dest/"pairs.csv",pairs)
        write(dest/"summary.csv",list(summarize(pairs)))
        if len(pairs)!=len(ORDERS)*(len(data)-1):
            raise ValueError("incomplete pairs")
        print("same_ids",sum(p["same_ids"] for p in pairs),"/",len(pairs),"invalid",sum(p["status"]!="recorded" for p in pairs))
    save(dest/"done.json",dict(done=time.time(),plan=sha(dest/"plan.json")))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    p.add_argument("model",choices=["iq3","q4","muse","nano"])
    p.add_argument("stage",choices=["trace","costs","replay","gate","speed","short","bridge","long"])
    p.add_argument("groups")
    p.add_argument("--round",type=int,default=21)
    p.add_argument("--suffix",default="")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--through",type=int,choices=range(1,len(ORDERS)+1),default=len(ORDERS),
                   help="Pause at this pair boundary. Resume with an unchanged plan.")
    a=p.parse_args()
    root=a.root.resolve()
    folder=root/"shared"/a.tag
    dest=folder/(a.model+"-"+a.stage+a.suffix)
    if not a.resume:
        build_plan(root,folder,dest,a.model,a.stage,a.round,a.groups.split(","))
    plan=load(dest/"plan.json")
    if (a.model,a.stage,a.round,a.groups.split(","))!=(plan["model"],plan["stage"],plan["round_id"],
            next(job["enabled"] for job in plan["jobs"] if job["side"]=="B")):
        raise ValueError("different experiment requested")
    execute(root,folder,dest,a.resume,a.through)


if __name__=="__main__":
    main()

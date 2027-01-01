"""One paired sequence of short trials, with a separately counted long extension.

Each process starts cold, checks the saved optimizer profile, then issues
the identical ordered short prefix. Long probes only follow that prefix.
"""
import argparse
from pathlib import Path
import time

from evaluate import (ORDERS, SHORT, build_plan, digest, invoke, load, matched,
                      observations, save, sha, summarize, verify, write)
from shared.publish import startup


def prepare(root,folder,dest,model,round_id,groups,long_pairs,fixed_mib=None):
    build_plan(root,folder,dest,model,"speed",round_id,groups)
    path=dest/"plan.json"
    plan=load(path)
    if plan["tasks"][:len(SHORT)]!=list(SHORT):
        raise ValueError("long extension changes prefix")
    for job in plan["jobs"]:
        job["tasks"]=plan["tasks"] if job["pair"]<=long_pairs else list(SHORT)
    for component in (Path(__file__),Path(__file__).with_name("publish.py"),
                      folder.parent/(folder.name+"-plan.md"),folder/"recipe.json"):
        plan["fingerprints"][str(component.resolve())]=sha(component)
    plan["long_pairs"]=long_pairs
    if fixed_mib is not None:
        key=load(Path(plan["gate"]))["profile_key"]
        name=Path("Spud/profiles/v2")/(key+".json")
        original=Path(plan["local"])/name
        current=load(original)
        if not 0<fixed_mib<current["settings"]["gpu_mib"] or current["speculation"]!="ngram":
            raise ValueError("expected a lower fixed N-gram budget")
        # A lab-only settings file. Never copy optimizer measurements from
        # a different placement or write to the directory we loaded.
        local=dest/"private-fixed"
        output=local/name
        output.parent.mkdir(parents=True,exist_ok=False)
        fixed={k:current[k] for k in ("schema","kind","profile_key","environment","speculation",
                                      "runtime","workload","ple_digest","dflash_digest")}
        fixed["settings"]=dict(current["settings"],gpu_mib=fixed_mib)
        save(output,fixed)
        plan.update(local=str(local),fixed_mib=fixed_mib,original_mib=current["settings"]["gpu_mib"],
                    placement_control=plan["jobs"][0]["label"],comparison="fixed budget only")
        plan["fingerprints"][str(output)]=sha(output)
    save(path,plan)


def run(root,folder,dest,end):
    config=load(root/"v35.json")
    recipe=load(folder/"recipe.json")
    plan=load(dest/"plan.json")
    stamp=sha(dest/"plan.json")
    data=load(dest/"requests.json")
    baseline=plan.get("placement_control")
    reference_path=(dest/baseline/"live/worker.log" if baseline else
                    folder/(plan["model"]+"-gate")/"gate-1-B/worker.log")
    results=[]
    for job in plan["jobs"]:
        if job["pair"]>end:
            print("paused at pair boundary",end,flush=True)
            return
        exe=verify(folder)
        path=dest/job["label"]
        inputs={k:data[k] for k in job["tasks"]}
        for component,h in plan["fingerprints"].items():
            if sha(component)!=h:
                raise ValueError("changed component "+component)
        stat=Path(plan["case"]["model"]).stat()
        if plan["weight"]!=[stat.st_size,stat.st_mtime_ns]:
            raise ValueError("changed weights")
        if (path/"complete.json").is_file():
            if load(path/"complete.json")["plan"]!=stamp or load(path/"inputs.json")!=inputs:
                raise ValueError("changed plan or requests")
            results.extend(observations(path,plan,job))
            continue
        invoke(path,config,plan["case"],job["settings"],plan["local"],exe,inputs,plan["round_id"],"speed",
               variant=job["variant"],pair=job["pair"],side=job["side"],order=job["order"])
        active=digest(path,recipe,job)
        rows=list(observations(path,plan,job))
        write(path/"recorded.csv",rows)
        if [r["task"] for r in rows]!=job["tasks"]:
            raise ValueError("missing measurements")
        errors=[(r["task"],r["status"]) for r in rows if r["status"]!="recorded"]
        if startup(path/"live/worker.log")!=startup(reference_path):
            errors.append(("session","placement changed"))
        print(plan["model"],job["label"],"active",active["groups"],"errors",errors,flush=True)
        if any(e!="unverified holdout" for _,e in errors):
            raise ValueError("technical failure "+str(errors))
        save(path/"complete.json",dict(plan=stamp,done=time.time(),errors=errors))
        results.extend(rows)
        write(dest/"runs.csv",results)
    pairs=list(matched(results))
    for task in plan["tasks"][1:]:
        expected=len(ORDERS) if task in SHORT else plan["long_pairs"]
        if sum(p["task"]==task for p in pairs)!=expected:
            raise ValueError("incomplete pairs for "+task)
    write(dest/"pairs.csv",pairs)
    write(dest/"summary.csv",list(summarize(pairs)))
    print("same_ids",sum(p["same_ids"] for p in pairs),"/",len(pairs),
          "invalid",sum(p["status"]!="recorded" for p in pairs))
    save(dest/"done.json",dict(done=time.time(),plan=stamp))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    p.add_argument("model",choices=("muse","nano"))
    p.add_argument("groups")
    p.add_argument("--round",type=int,required=True)
    p.add_argument("--long-pairs",type=int,choices=range(1,len(ORDERS)+1),required=True)
    p.add_argument("--through",type=int,choices=range(1,len(ORDERS)+1),default=len(ORDERS))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fixed-mib",type=int)
    a=p.parse_args()
    root=a.root.resolve()
    folder=root/"shared"/a.tag
    dest=folder/(a.model+"-speed")
    if not a.resume:
        prepare(root,folder,dest,a.model,a.round,a.groups.split(","),a.long_pairs,a.fixed_mib)
    plan=load(dest/"plan.json")
    if plan.get("fixed_mib")!=a.fixed_mib:
        raise ValueError("different GPU budget")
    if (a.model,a.round,a.groups.split(","),a.long_pairs)!=(
            plan["model"],plan["round_id"],plan["jobs"][1]["enabled"],plan["long_pairs"]):
        raise ValueError("different experiment requested")
    run(root,folder,dest,a.through)


if __name__=="__main__":
    main()

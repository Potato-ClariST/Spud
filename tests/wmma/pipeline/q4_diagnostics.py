"""Isolated Q4 development diagnostics. Do not add these samples to the formal series."""
import json
import os
from pathlib import Path
import sys
import time

import diagnose
import measure
import q4
import series
from replay import load, save, sha, spud, tokens
from report import write


def run(root):
    base=root/"pipeline/q4"
    cfg,case,selection=q4.checked(base)
    raw=load(base/"speed/requests.json")
    raw["sparse"]=load(root/"pipeline/capture-input.json")
    tasks=["warm","story","math","code","2k","8k","sparse"]
    if tokens(cfg["cli"],case["model"],raw["sparse"]["body"]) != raw["sparse"]["ids"]:
        raise ValueError("mismatched development tokenizer")
    requests=[(t,raw[t]["body"],raw[t]["ids"]) for t in tasks]
    for stage,arms in (("costs","AF"),("trace","FA")):
        dest=base/stage
        dest.mkdir()
        jobs=[]
        for arm in arms:
            settings=q4.configure(base,arm)
            if stage=="trace":
                settings["SPUD_PIPELINE_TRACE"]="1"
            jobs.append(dict(label=stage+"-1-"+arm,settings=settings,variant=arm,
                             need_slots=series.required(q4.ARMS[arm],selection,stage,tasks)))
        save(dest/"plan.json",dict(jobs=jobs,stage=stage,tasks=tasks,start=time.time()))
        all_rows=[]
        for job in jobs:
            arm=job["variant"]
            settings=job["settings"]
            q4.configure(base,arm)
            os.environ.update(settings)
            out=dest/job["label"]
            out.mkdir()
            info=dict(case,env=settings,stage=stage,tasks=tasks,variant=arm,pair=1,
                      recorder_sha256=sha(__file__),start_unix=time.time())
            if stage=="costs":
                info["serve_flags"]=["--prefill-costs"]
            save(out/"inputs.json",{k:dict(body=b,ids=t) for k,b,t in requests})
            save(out/"run.json",info)
            with q4.sensors(cfg,out):
                spud(info["cmd"],out,requests,info,q4.ROUND)
            if sha(out/"show.json")!=sha(base/"pin-show.json"):
                raise ValueError("configuration changed")
            for t in tasks:
                r=load(out/(t+".json"))
                m=r["worker"]
                if r["exclusions"] or m["gpu_experts"]!=2112 or m["cached"] or m["speculation"]!="mtp-2":
                    raise ValueError("invalid diagnostics")
                all_rows.append(dict(task=t,arm=arm,prompt=m["prompt"],speculation=m["speculation"],
                                     slots=m["gpu_experts"],output=r["tokens_sha256"],input=r["input_sha256"]))
            series.check_launches(out,job)
            save(out/"complete.json",dict(plan_sha256=sha(dest/"plan.json"),done=time.time()))
            print(stage,arm,"recorded",flush=True)
        write(dest/"diagnostic-ids.csv",all_rows)
        if stage=="costs":
            diagnose.profile(dest)
        else:
            diagnose.trace(dest)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())

"""Untimed development diagnosis. Vary one IQ3 layer group at a time on fixed greedy inputs."""
import argparse
import os
from pathlib import Path
import re
import threading
import time

from direct_runs import ROUND, configure
from direct_trace import inspect
from replay import load, monitor, save, sha, spud
from report import delivered, write


ARMS={"half":(0,0),"xxs":(1536,0),"s":(1,1536),"both":(1536,1536)}
PROBES=("warm","dev22","dev68")


def sample(d,out,arm):
    src=d/"direct-speed-1-B"
    case=load(src/"run.json")
    env=configure(d,"B" if arm=="half" else "C",True)
    xx,s=ARMS[arm]
    if arm!="half":
        env.update(SPUD_I8_DIRECT_MAX=str(xx),SPUD_I8_DIRECT_S_MAX=str(s))
        os.environ.update(env)
    if sha(case["cmd"][0])!=case["exe_sha256"] or case["round"]!=ROUND:
        raise ValueError("binary or round changed")
    recorded=load(src/"inputs.json")
    data={k:recorded[k] for k in PROBES}
    for name in PROBES[1:]:
        body=data[name]["body"]
        if body["temperature"]!=0 or body["seed"]!=42:
            raise ValueError("not a controlled greedy probe")
        body["max_tokens"]=1024
    out.mkdir()
    save(out/"inputs.json",data)
    save(out/"run.json",dict(case,env=env,start_unix=time.time(),recorder_sha256=sha(__file__),tasks=PROBES,
                              input_file_sha256=sha(src/"inputs.json"),reference=src.name,stage="diagnostic"))
    stop=threading.Event()
    worker=threading.Thread(target=monitor,args=(stop,Path(load(d.parent/"v35.json")["telemetry"]),out),daemon=True)
    start=time.time()
    worker.start()
    try:
        spud(case["cmd"],out,[(k,data[k]["body"],data[k]["ids"]) for k in PROBES],case,ROUND)
    finally:
        stop.set()
        worker.join(5)
        save(out/"elapsed.json",dict(seconds=time.time()-start))


def compare(d,folder):
    rows=[]
    for arm,(xx,s) in ARMS.items():
        out=folder/arm
        info=load(out/"run.json")
        log=out/"live/worker.log"
        blocks=re.split(r"(?m)(?=^Prompt \d+, cached )",log.read_text(encoding="utf8",errors="replace"))[1:]
        if len(blocks)!=len(PROBES):
            raise ValueError("missing evidence")
        for name,block in zip(PROBES,blocks):
            if name=="warm":
                continue
            raw=load(out/(name+".json"))
            baseline=load(folder/"half"/(name+".json"))
            orig=load(d/"direct-speed-1-B"/(name+".json"))
            w=raw["worker"]
            if (not w["greedy"] or w["cached"] or raw["exclusions"] or raw["output_limit"]!=1024
                    or w["speculation"]!="mtp-2" or w["threads"]!=8 or w["ctx"]!=262144
                    or int(block.split(",")[0].split()[1])!=raw["prompt"]):
                raise ValueError("unexpected mode")
            for k in ("prompt","input_sha256","exe_sha256","profile_key"):
                if raw[k]!=orig[k]:
                    raise ValueError(("changed "+k,arm,name))
            if raw["request_sha256"]!=baseline["request_sha256"]:
                raise ValueError("greedy conditions changed")
            observed=inspect(block,raw["prompt"],dict(SPUD_I8_DIRECT_MAX=xx,SPUD_I8_DIRECT_S_MAX=s))
            mtp=w["mtp"]
            if not mtp["verified_rows"] or not mtp["proposed"] or not isinstance(mtp["accepted"],list):
                raise ValueError("unconfirmed MTP")
            bins=mtp["accepted"]
            accepted=sum(i*n for i,n in enumerate(bins))+mtp.get("extra_accepted",0)
            size=delivered(raw,"spud","Qwen4",True)["delivered"]
            row=dict(arm=arm,task=name,prompt=raw["prompt"],limit=1024,finish=raw["finish"],
                     delivered=size,rounds=sum(bins),delivered_per_round=size/sum(bins),
                     same_ids=raw["tokens_sha256"]==baseline["tokens_sha256"],
                     same_answer=raw["answer_sha256"]==baseline["answer_sha256"],
                     accepted=accepted,accepted_histogram=bins,proposed=mtp["proposed"],verified_rows=mtp["verified_rows"],
                     tokens_sha256=raw["tokens_sha256"],answer_sha256=raw["answer_sha256"],
                     input_sha256=raw["input_sha256"],request_sha256=raw["request_sha256"],
                     exe_sha256=info["exe_sha256"],log_sha256=sha(log),**observed)
            print(arm,name,row["tiles"],row["finish"],row["delivered"],row["same_ids"],row["tokens_sha256"][:10])
            rows.append(row)
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--report",action="store_true")
    args=ap.parse_args()
    d=args.root.resolve()/"direct"
    folder=d/"probe-format"
    if not args.report:
        if not (d/"speed-done.txt").exists():
            raise ValueError("finish paired runs first")
        folder.mkdir()
        for arm in ARMS:
            sample(d,folder/arm,arm)
    write(d/"probe-format.csv",compare(d,folder))

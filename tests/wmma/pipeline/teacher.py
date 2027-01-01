"""Development-only fixed token and routing comparison for the isolated runtime."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import threading
import time

from measure import configure, check
import teacher_prefill
from direct_runs import SHORT
from replay import load, monitor, save, sha
from report import write


def stage(tag):
    src=Path("target")/("lab-pipeline-"+tag)
    overlay=load(src/"pipeline-sha.json")
    manifest=load(src/"experiment-sha.json")
    manifest.update({"crates/spud/"+k:v for k,v in overlay.items()})
    if not all(sha(src/k)==v for k,v in manifest.items()):
        raise ValueError("staged source changed")
    tmp=src.with_name(src.name+"-check")
    dst=src.with_name(src.name+"-teacher")
    shutil.copytree(src,tmp)
    save(tmp/"experiment-sha.json",manifest)
    teacher_prefill.stage(tmp,dst)
    print("Verified",len(manifest),"source fingerprints in teacher copy",dst)


def run(root,tag,policy):
    base=root/"pipeline"/tag
    exe=base/"spud-teacher.exe"
    original=load(root/"v35.json")
    src=root/"overlap/teacher-grouped"
    case=load(root/"direct/direct-speed-1-B/run.json")
    model=Path(case["model"]).resolve()
    directory=base/"teacher"
    directory.mkdir()
    for name in ("sample.tokens","definition.json"):
        shutil.copyfile(src/name,directory/name)
    if Path(load(directory/"definition.json")["model"]).resolve()!=model:
        raise ValueError("development tokenizer changed")
    cfg=check(root)
    selections=load(base/"selection.json")
    if "iq3" in policy:
        raise ValueError("provide FP16 control flags only")
    arms={"A":("base",None),"F":(policy,None),"D":(policy,(8192,8192)),"I":(policy+",iq3",(8192,8192)),
          "X":(policy+",iq3",(8192,0)),"S":(policy+",iq3",(1,8192)),"R":("base",None)}
    report=[]
    for name,(mode,caps) in arms.items():
        data=directory/(name+".bin")
        env=dict(cfg,SPUD_PIPELINE=mode,SPUD_PIPELINE_TRACE="1",SPUD_TEST_MODEL=str(model),
                 SPUD_PPL_DIR=str(directory),SPUD_PPL_LOGITS=str(data),SPUD_TRIAL_SERIAL="0",SPUD_I8_TRACE="1")
        if caps:
            env.update(SHORT)
            env.update(SPUD_I8_DIRECT_MAX=str(caps[0]),SPUD_I8_DIRECT_S_MAX=str(caps[1]))
        configure(root,env)
        cmd=[str(exe),"trial_teacher_forced_windows","--ignored","--test-threads=1","--nocapture"]
        log=directory/(name+".log")
        save(directory/(name+"-cmd.json"),dict(cmd=cmd,env=env,start=time.time(),exe_sha256=sha(exe)))
        telemetry=directory/("sensors-"+name)
        telemetry.mkdir()
        end=threading.Event()
        reader=threading.Thread(target=monitor,args=(end,Path(original["telemetry"]),telemetry),daemon=True)
        reader.start()
        try:
            with log.open("xb") as stream:
                result=subprocess.run(cmd,stdout=stream,stderr=stream)
        finally:
            end.set()
            reader.join(5)
        trace=log.read_text(encoding="utf8",errors="replace")
        if result.returncode or "1 passed" not in trace or data.stat().st_size!=510*248320*4:
            raise RuntimeError("invalid teacher run "+name)
        if mode!="base":
            for symbol in ("q5_in","q5_out","scan","mixed","hc"):
                if symbol in selections and f'pipeline launched "{selections[symbol]}"' not in trace:
                    raise ValueError(name+" missing "+symbol)
        for key,fmt in (("xxs",10),("iq3s",12)):
            actual=f'pipeline launched "{selections[key]}"' in trace
            if actual != (name in (("I","X") if fmt==10 else ("I","S"))):
                raise ValueError(name+" wrong launch "+key)
        entry=dict(arm=name,policy=mode,log_sha256=sha(log),token_sha256=sha(directory/"sample.tokens"),
                   logits_sha256=sha(data),route_sha256=sha(data.with_suffix(".routes")),exe_sha256=sha(exe),
                   same_scores=sha(data)==sha(directory/"A.bin"),same_routes=sha(data.with_suffix(".routes"))==sha(directory/"A.routes"))
        report.append(entry)
        write(directory/"evidence.csv",report)
        print(name,"same scores, routes",entry["same_scores"],entry["same_routes"],flush=True)


def score(root,tag):
    directory=root/"pipeline"/tag/"teacher"
    for ref,target in ("AF","AD","AI","AX","AS","AR","DI"):
        out=f"score-{ref}{target}"
        cmd=[sys.executable,"-B","tests/wmma/quality.py",str(directory),"--vocab","248320",
             "--reference",ref+".bin","--trial",target+".bin","--routing","--out",out+".json"]
        with (directory/(out+".log")).open("xb") as stream:
            subprocess.run(cmd,stdout=stream,stderr=stream,check=True)
        print("scored",ref,target,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    p.add_argument("operation",choices=["stage","run","score"])
    p.add_argument("--policy",default="q5,gqa,scan,hc")
    args=p.parse_args()
    if args.operation=="stage":
        stage(args.tag)
    elif args.operation=="run":
        run(args.root.resolve(),args.tag,args.policy)
    else:
        score(args.root.resolve(),args.tag)

"""Opt-in experiments on a private Spud prefill copy. No optimizer changes."""
import argparse
import csv
import os
from pathlib import Path
import threading
import time
import traceback

from replay import encode, holdout, json, load, monitor, prompts, save, sha, spud


def development(cli, model):
    # Keep all lines. Indexing in the capture is by the actual token count.
    for n in (22, 68, 140, 232):
        tests = "".join(f'fn value_{j}() -> i32 {{ {j%983} + {(j*33+n)%997} }}\n' for j in range(n))
        b=holdout.request(f"Check module {n}. List any duplicate Rust identifiers.\n"+tests,4)
        ids=encode(cli,model,json.dumps(b),Path(model).stat().st_mtime_ns,Path(cli).stat().st_mtime_ns)
        yield "dev"+str(n),b,ids


def run(args):
    root = args.root.resolve()
    folder = root/args.lab
    cli = folder/"spud-prefill.exe"
    with (folder/"binary.csv").open(encoding="utf-8-sig") as src:
        data=list(csv.DictReader(src))
        if Path(data[0]["Path"])!=cli or any(sha(v["Path"])!=v["Hash"].lower() for v in data):
            raise ValueError("trial build mismatch")
    legacy=args.model=="gs"
    plan=load(root/("original.json" if legacy else "v35.json"))
    key="original-gs" if legacy else args.model+"-spud-auto"
    case=plan["cases"][key]
    if legacy:
        if args.pinned or args.lab!="iqfix" or case["cmd"][6:8]!=["--environment","bench-gfx12-live-gs"]:
            raise ValueError("check GSQ profile")
        case.update(token_events=True,tune=False)
    case["cmd"][0]=str(cli)
    if args.pinned:
        if args.model!="v35-iq3s" or case["cmd"][6:8]!=["--environment","v35-iq3s-auto"]:
            raise ValueError("review placement profile")
        case["cmd"][7]="v35-iq3s-intpref-pin"
    if args.costs:
        if args.capture or args.trace:
            raise ValueError("diagnostics require a separate launch")
        case["serve_flags"]=[*case.get("serve_flags",[]),"--prefill-costs"]
    if case.get("tune") or case["expected_mode"]!="mtp-2":
        raise ValueError("use existing native profiles")
    for env in list(os.environ):
        if env.startswith("SPUD_"):
            del os.environ[env]
    os.environ["LOCALAPPDATA"]=str(root/"private")
    if not (root/"private"/"Spud"/"profiles"/"v2").is_dir():
        raise ValueError("missing private profile copy")
    if args.capture:
        if args.mode!="off" and not (args.drift and args.pinned and args.probes_only):
            raise ValueError("candidate captures only for an isolated paired routing check")
        entries=[] if args.probes_only else list(development(plan["cli"],case["model"]))
        if args.include_probes or args.probes_only:
            entries+=list(prompts(plan["cli"],case["model"],["2k","8k"],args.round))
    else:
        tasks=["warm",*args.tasks.split(",")]
        entries=list(prompts(plan["cli"],case["model"],tasks,args.round))
    out=folder/args.label
    out.mkdir()
    if args.capture:
        (out/"capture").mkdir()
        os.environ["SPUD_I8_CAPTURE"]=str(out/"capture")
    if args.trace or args.capture:
        os.environ["SPUD_I8_TRACE"]="1"
    if args.reuse or args.header:
        if args.lab=="intpref" or args.mode=="off":
            raise ValueError("select a shared build and active mode")
        if args.reuse:
            os.environ["SPUD_I8_REUSE"]="1"
        if args.header:
            os.environ["SPUD_I8_HEADER"]="1"
    if args.early or args.defer or args.from_layer or args.schedule:
        if args.lab not in ("overlap","iqfix") or args.mode!="iq3" or not args.reuse:
            raise ValueError("select the overlap lab and shared IQ3")
        os.environ.update(SPUD_I8_EARLY=str(int(args.early)), SPUD_I8_DEFER=str(int(args.defer)),
                          SPUD_I8_FROM_LAYER=str(args.from_layer), SPUD_I8_SCHEDULE=str(args.schedule))
    os.environ.update(SPUD_I8_PREFILL=args.mode,SPUD_I8_MIN_PAIRS=str(args.min_pairs),
                      SPUD_I8_MIN_TOKENS=str(args.min_tokens),SPUD_I8_MAX_TOKENS=str(args.max_tokens),
                      SPUD_I8_MAX_ROWS=str(args.max_rows))
    if args.layout or args.half_xxs!="off" or args.half_s!="off":
        if args.lab!="iqfix" or (args.layout and not (args.mode=="iq3" and args.schedule==2 and args.reuse)):
            raise ValueError("use the opt-in iqfix executable, with shared IQ3 for compact inputs")
        os.environ.update(SPUD_FP16_IQ3_XXS=args.half_xxs,SPUD_FP16_IQ3_S=args.half_s,SPUD_I8_LAYOUT=str(args.layout))
    save(out/"inputs.json",{n:dict(body=b,ids=i) for n,b,i in entries})
    start=time.time()
    save(out/"run.json",dict(case, tasks=[v[0] for v in entries], recorder_sha256=sha(__file__),
                              cli_sha256=sha(plan["cli"]), exe_sha256=sha(cli), start_unix=start,
                              round=args.round, env={k:v for k,v in os.environ.items() if k.startswith(("SPUD_I8_","SPUD_FP16_IQ3"))}))
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(plan["telemetry"]),out),daemon=True)
    mon.start()
    try:
        spud(case["cmd"],out,entries,case,args.round)
        log=(out/"live"/"worker.log").read_text(encoding="utf8",errors="replace")
        hits=[row for row in log.splitlines() if "i8-prefill hit" in row]
        print("kernel evidence",hits,flush=True)
        if bool(hits)!=(args.mode!="off"):
            raise ValueError("unexpected dispatch")
        if args.lab=="iqfix":
            import re
            expected={f"fp_{mode}_{i}" for mode,i in [(args.half_xxs,10),(args.half_s,12)] if mode!="off"}
            actual=set(re.findall(r'fp16-prefill launched "([^"]+)"',log))
            print("fp16 kernels",sorted(actual),flush=True)
            if actual!=expected:
                raise ValueError("FP16 dispatch differs")
    except Exception:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        event.set()
        mon.join(5)
        save(out/"elapsed.json",dict(seconds=time.time()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("label")
    p.add_argument("--lab",default="intpref")
    p.add_argument("--capture",action="store_true")
    p.add_argument("--include-probes",action="store_true")
    p.add_argument("--probes-only",action="store_true")
    p.add_argument("--drift",action="store_true")
    p.add_argument("--reuse",action="store_true")
    p.add_argument("--header",action="store_true")
    p.add_argument("--pinned",action="store_true")
    p.add_argument("--early",action="store_true")
    p.add_argument("--defer",action="store_true")
    p.add_argument("--from-layer",type=int,default=0)
    p.add_argument("--schedule",type=int,choices=[0,1,2],default=0)
    p.add_argument("--layout",type=int,choices=[0,1,2],default=0)
    for kind in ("xxs","s"):
        p.add_argument("--half-"+kind,choices=["off","skip","lean","lut","fast"],default="off")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--costs",action="store_true")
    p.add_argument("--mode",choices=["off","iq3","iq4","iq4ahead","mixed"],default="off")
    p.add_argument("--model",choices=["v35-iq3s","v35-q4","gs"],default="v35-iq3s")
    p.add_argument("--tasks",default="story,math,code,2k,8k")
    p.add_argument("--round",type=int,default=12)
    p.add_argument("--min-pairs",type=int,default=2048)
    p.add_argument("--min-tokens",type=int,default=128)
    p.add_argument("--max-tokens",type=int,default=8192)
    p.add_argument("--max-rows",type=int,default=64)
    run(p.parse_args())

"""Fixed plain or MTP-2 decode. Fresh worker per arm, identical ordered requests per worker."""
import argparse
import csv
from pathlib import Path
import sys
import math
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gate import configure, environment, load, q4, save, sha
from bench_long_tasks import TASKS, body_for, digest, tokens
from bench_spud_long import measure
from muse.serve import open_worker, require


def setup(args, case):
    if args.family=="placement":
        from optimize import selection,follow
        base=args.placement
        v=load(base/"manifest.json")
        saved=load(base/"candidate.json")
        rows=load(base/"observations.json")
        require(v["decision"]==sha(base/"candidate.json") and v["rc"]==0 and
                saved["mode"]=="mtp-2" and saved["ctx"]==v["identity"]["ctx"],"placement record")
        counts=[r["health"]["gpu_experts"] for r in rows]
        follow(rows,[min(counts),max(counts)],False)
        selection(rows,saved,saved["ctx"],counts,"mtp-2")
        chosen=next(r for r in rows if r["health"]["gpu_experts"]==saved["experts"])
        cmd=chosen["command"].copy()
        model=Path(cmd[5]).stat()
        require(model.st_size==v["identity"]["size"] and model.st_mtime_ns==v["identity"]["mtime_ns"]
                and "--no-profile" in cmd and "--mtp-2" in cmd and "--window-cache=true" in cmd
                and int(cmd[cmd.index("--gpu-experts")+1])==saved["experts"],"placement drift")
        bodies={key:body_for(key,True,None) for key in ("warm",*TASKS)}
        return cmd,bodies,{},saved["ctx"],"q8"
    if args.family == "nano":
        cmd = case["cmd"].copy()
        if args.plain:
            cmd = cmd[:6] + ["--no-profile","--trust-verified","--ctx","262144","--no-mtp",
                             "--gpu-mib","12700","--prefill-chunk","8192","--host-headroom-mib","2048"]
        bodies = {key:body_for(key,True,None) for key in ("warm",*TASKS)}
        return cmd, bodies, {}, 262144, "q8"
    if args.family in ("iq3","flash"):
        cmd = case["cmd"].copy()
        cmd[5] = str((args.root.resolve().parents[1]/cmd[5]).resolve(strict=True))
        bodies = {key:body_for(key,True,None) for key in ("warm",*TASKS)}
        return cmd, bodies, {}, 262144, "q8"
    if args.family == "muse":
        cmd = case["cmd"].copy()
        ctx = args.ctx or 262144
        if args.ctx:
            cmd = cmd[:6] + ["--no-profile","--trust-verified","--ctx",str(ctx),"--no-mtp",
                             "--gpu-mib","12700","--prefill-chunk","1024"]
        bodies = {key:body_for(key,True,None) for key in ("warm",*TASKS)}
        return cmd, bodies, {}, ctx, "q8"
    base = load(args.source/"plan.json")
    inputs = load(args.source/"inputs.json")
    cmd = base["command"]
    if args.weights:
        cmd[cmd.index("--model")+1] = str(args.weights.resolve(strict=True))
        if args.ple:
            cmd[6:6] = ["--ple",str(args.ple.resolve(strict=True))]
    ctx = args.ctx or 37888
    cmd[cmd.index("--ctx")+1] = str(ctx)
    require(cmd[-3:]==["--elastic-experts","--rolling-experts","--decode-promote=true"]
            and cmd.count("nvfp4")==2, "configuration")
    return cmd, inputs["requests"], inputs["ids"], ctx, "nvfp4"


def main(a):
    cfg, case, saved_env, _, profile, local = environment(a.root.resolve(),a.family if a.family in ("muse","nano") else "iq3")
    if a.family=="flash":
        if not a.flash_plan:
            raise ValueError("need the original DFlash worker plan")
        case = load(a.flash_plan/"run.json")
        prior = load(a.flash_plan/"story.json")["worker"]
        require(prior["speculation"]=="dflash2" and "--dflash2" in case["cmd"]
                and case["cmd"][6]=="--environment" and prior["rolling_experts"], "draft settings")
        local = a.root.resolve()/"private"
        profiles = [p for p in (local/"Spud/profiles/v2").glob("*.json")
                    if load(p)["environment"]==case["cmd"][7]]
        require(len(profiles)==1,"ambiguous draft profile")
        profile=profiles[0]
    if a.family=="placement":
        require(a.placement is not None,"supply an isolated MTP placement")
        profile=a.placement/"candidate.json"
    cmd, bodies, known, ctx, kv = setup(a, case)
    family = {"muse":"Dense","nano":"NemoChonk"}.get(a.family,"Qwen4")
    out = a.out
    out.mkdir(parents=True)
    arms = {}
    for spec in a.arm:
        tag, exe, flags = spec.split(":", 2)
        env = dict(SPUD_BENCH_TOKEN_EVENTS="1")
        if a.family=="placement":
            env["SPUD_I8_PREFILL"]="off"
        if a.family in ("iq3","nano"):
            env.update(saved_env)
        if flags in ("previous","previous-row"):
            env.update(SPUD_BENCH_PROJECTIONS="1", SPUD_BENCH_DECODE=
                       "iq3,iqs,norm,merge,sample,position,greedy,commit,narrow,spread,stream,split_kv",
                       SPUD_BENCH_LATE_KV="1")
            if flags=="previous-row":
                env["SPUD_BENCH_ROW"]="residual,merge"
        elif flags:
            env.update(SPUD_BENCH_MATRIX=flags)
        if a.family=="muse":
            env["SPUD_I8_PREFILL"]="off"
        path = a.source.parent/"cli17.exe" if exe=="17" else out.parent/("cli"+exe+".exe")
        arm = [str(path.resolve()),*cmd[1:]]
        if tag in a.window:
            arm.append("--window-cache=true")
        if tag in a.packed:
            arm.append("--packed-kv")
        if tag in a.extra:
            require(a.family=="iq4", "extra experts require a routed model")
            arm[arm.index("--gpu-experts")+1] = str(a.experts)
        arms[tag] = dict(cmd=arm,env=env,sha=sha(path))
    order = list(arms)
    require(len(order)==len(a.arm),"duplicate arm")
    require(set(a.allow_fallback)<=set(order[:1]),"fallback is restricted to historical control")
    seq = [order if i%2==0 else order[::-1] for i in range(a.pairs)]
    mode = "ngram" if a.family=="nano" and not a.plain else "off"
    if a.family=="flash":
        mode="dflash2"
    plan = dict(mode="mtp-2" if a.family in ("iq3","placement") else mode, argv=sys.argv, profile=sha(profile), start=time.time(), script=sha(Path(__file__)),
                arms=arms, order=seq, tasks=["warm",*a.tasks], inputs={},
                primary="first to last delivered token, client. Separate prefill and client TTFT",
                exclude="configuration/input/cache drift, missing endpoints, failed or short request",
                parity="compare all output ID digests. Any drift blocks promotion.",
                rule=f"{a.pairs} complete blocks, alternate arm order, same order of tasks in every worker. "
                     "Fewer than three pairs are exploratory only. "
                     "Show all pairs. No winner on mixed signs or median <= max(1%, 2 MAD). "
                     "Only rerun invalid or incomplete blocks, never discard numerical drift.")
    save(out/"plan.json",plan)
    ids = {}
    for task in plan["tasks"]:
        body = bodies[task]
        if a.family=="flash":
            # The saved draft plan has device sampling disabled. Plain greedy
            # enables target verification on both arms without editing the plan.
            body.update(temperature=0.,top_k=1,top_p=1.)
        if task!="warm":
            body["max_tokens"] = a.limit
        for exe in dict.fromkeys(x["cmd"][0] for x in arms.values()):
            v = tokens(exe,cmd[5],body)
            require(ids.setdefault(task,v)==v==known.get(task,v),"tokenizer drift")
        plan["inputs"][task] = dict(n=len(v),sha=digest(v))
    save(out/"inputs.json",dict(ids=ids,bodies={k:bodies[k] for k in ids}))
    save(out/"plan.json",plan)
    rows = []
    try:
        for i,order in enumerate(seq,1):
            for side in order:
                arm = arms[side]
                configure(arm["env"],local)
                d = out/(str(i)+side)
                d.mkdir()
                start = time.time()
                print(i,side,"loading",flush=True)
                with q4.sensors(cfg,d), open_worker(arm["cmd"],d/"worker",keep_profiles=True) as worker:
                    save(d/"startup.json",dict(seconds=time.time()-start,start=start))
                    log = (d/"worker/worker.log").read_text(encoding="utf8",errors="replace")
                    require("gfx1201 wave32" in log, "device drift")
                    if "SPUD_BENCH_MATRIX" in arm["env"]:
                        require("Matrix experiment MatrixTrial" in log, "inactive trial")
                        if "economy" in arm["env"]["SPUD_BENCH_MATRIX"]:
                            require("plain expert placement reuse" in log, "inactive placement")
                    if a.family == "iq4":
                        require('"packed_kv":' + ("true" if side in a.packed else "false") in log,
                                "packed KV drift")
                    for task,v in ids.items():
                        events = {}
                        data,_ = measure(worker,family,bodies[task],token_arrivals=events,
                                         expected_ctx=ctx,expected_kv=(kv,kv))
                        w = data["worker"]
                        save(d/(task+".json"),dict(data,arrivals=events,input_sha256=digest(v)))
                        require(w["prompt"]==len(v),"prompt length")
                        require(w["speculation"]==plan["mode"],"mode")
                        if a.family=="flash":
                            require(w["gpu_experts"]==prior["gpu_experts"]
                                    and w["configured_depth"]=="dflash2"
                                    and w["dflash2"]["weight_bytes"]==prior["dflash2"]["weight_bytes"],
                                    "draft or placement drift")
                            if task!="warm":
                                require(w["dflash2"]["proposed"]>0 and w["dflash2"]["verified_rows"]>0,
                                        "missing DFlash verification")
                        if task!="warm" and side in a.window:
                            require(w.get("window_cache",{}).get("hits",0)>0 and
                                    w["window_cache"]["fills"]>0, "window cache inactive")
                        if a.family=="placement":
                            require(w["gpu_experts"]==int(cmd[cmd.index("--gpu-experts")+1]) and
                                    w["prefill_tile"]==int(cmd[cmd.index("--prefill-chunk")+1]) and
                                    w["configured_depth"]=="mtp-2","fixed settings")
                            if task!="warm":
                                require(w["mtp"]["proposed"]>0 and w["mtp"]["verified_rows"]>0 and
                                        w.get("window_cache",{}).get("hits",0)>0,"inactive MTP cache")
                        if a.family=="iq3":
                            require(w["gpu_experts"]==3200 and "Using mtp-2 profile" in log, "profile")
                            if task!="warm":
                                require(w["mtp"]["proposed"]>0 and w["mtp"]["verified_rows"]>0, "no verification")
                        if a.family=="iq4":
                            expected = int(arm["cmd"][arm["cmd"].index("--gpu-experts")+1])
                            require(w["gpu_experts"]==expected and w["rolling_experts"]
                                    and w["configured_depth"]=="off" and w["prefill_tile"]==4096,"placement")
                        if task!="warm" and side not in a.allow_fallback and any(k.startswith("read") for k in
                                arm["env"].get("SPUD_BENCH_MATRIX","").split(",")):
                            require(w.get("window_cache",{}).get("hits",0)>0 and
                                    w["window_cache"]["fills"]>0 and
                                    (w["borrowed_slots"]>0 if a.family=="nano" else w["copies"]["cache_slots"]>0),
                                    "inactive read-through cache")
                        if task=="warm":
                            continue
                        require(w["generated"]==a.limit and len(events)==a.limit and w["tokens_sha256"],"length")
                        gaps=sorted(1000*(events[j]-events[j-1]) for j in range(2,a.limit+1))
                        row=dict(pair=i,side=side,task=task,prompt=len(v),generated=a.limit,ctx=ctx,
                                 kv=kv,mode=w["speculation"],cached=w["cached"],input_sha256=digest(v),
                                 request_sha256=data["request_sha256"],tokens_sha256=w["tokens_sha256"],
                                 prefill=data["timings"]["prefill_tps"],decode=data["client_decode_tps"],
                                 ttft=data["client_ttft_s"],wall=data["client_s"],placement=w.get("placement_s","N/A"),
                                 **{f"p{p}_ms":gaps[math.ceil(len(gaps)*p/100)-1] for p in (50,95,99)})
                        rows.append(row)
                        with (out/"rows.csv").open("w",newline="") as f:
                            writer=csv.DictWriter(f,fieldnames=row)
                            writer.writeheader()
                            writer.writerows(rows)
                        print(i,side,task,len(v),*[round(row[k],3) for k in ("prefill","decode","ttft","wall")],
                              row["placement"],w["tokens_sha256"][:9],flush=True)
                save(d/"end.json",dict(end=time.time()))
        plan["completed"]=True
    finally:
        plan["end"]=time.time()
        plan["unchanged"]=(sha(profile)==plan["profile"] and
                           all(sha(Path(v["cmd"][0]))==v["sha"] for v in arms.values()))
        save(out/"plan.json",plan)
        require(plan["unchanged"],"profile or binary changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","out"):
        p.add_argument(key,type=Path)
    p.add_argument("family",choices=["muse","iq4","iq3","nano","flash","placement"])
    p.add_argument("--plain",action="store_true",help="Nano only, disable lookup and use fixed placement")
    p.add_argument("arm",nargs="+",help="label:build:flags")
    p.add_argument("--tasks",nargs="+",default=list(TASKS))
    p.add_argument("--ctx",type=int)
    p.add_argument("--weights",type=Path,help="substitute a compatible pack for the fixed plain plan")
    p.add_argument("--ple",type=Path,help="Q8_0 companion when using a direct GGUF")
    p.add_argument("--limit",type=int,default=48)
    p.add_argument("--pairs",type=int,default=1)
    p.add_argument("--allow-fallback",nargs="+",default=[],help="retain unsupported baseline arms, never a candidate")
    p.add_argument("--placement",type=Path)
    p.add_argument("--flash-plan",type=Path)
    p.add_argument("--window",nargs="+",default=[],help="opt in to the target window cache for these arms")
    p.add_argument("--packed",nargs="+",default=[])
    p.add_argument("--extra",nargs="+",default=[],help="separate capacity experiment only")
    p.add_argument("--experts",type=int,default=5760)
    args=p.parse_args()
    if (args.weights and args.family!="iq4") or (args.ple and not args.weights):
        p.error("weight overrides require the fixed Qwen4 plain plan")
    main(args)

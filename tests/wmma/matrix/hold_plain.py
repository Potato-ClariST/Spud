"""Independent memory check of an opt-in fixed worker outside Auto. Never updates gate state."""
from pathlib import Path
import argparse
import shutil
import sys
import time
from models import body_for, configure, digest, environment, load, measure, open_worker, q4, require, save, sha, tokens
from bench_long_holdout import MINIMUM, archive, grade, request


def run(a):
    source = load(a.source/"plan.json")
    inputs = load(a.source/"inputs.json")
    cfg, _, _, _, profile, local = environment(a.root.resolve(),"nano" if a.nano else "iq3")
    env = dict(SPUD_BENCH_TOKEN_EVENTS="1",SPUD_BENCH_MATRIX=a.matrix)
    mode="dflash2" if a.flash else "mtp-2" if a.placement else "off"
    if a.expert_prior:
        require(a.nano and source["complete"] and source["unchanged"] and
                source["mode"]=="off" and not a.packed and source["exe"]==sha(a.exe),
                "need completed Nano restart comparison")
        record = load(a.source/("1"+a.nano)/"command.json")
        cmd = record["cmd"]
        require(sha(cmd[0])==source["exe"] and record["env"]["SPUD_BENCH_MATRIX"]==a.matrix
                and "--preload-experts" in cmd, "restart binary or arm drift")
        env.update(record["env"])
        cmd[0]=str(a.exe.resolve())
        a.ctx=int(cmd[cmd.index("--ctx")+1])
        kv="q8"
        inputs={"requests":dict(warm=body_for("warm",True,None),story=inputs["story"][0])}
    elif a.routed or a.flash or a.placement:
        arm=source["arms"][a.routed or a.flash or a.placement]
        cmd=[str(a.exe.resolve()),*arm["cmd"][1:]]
        require(sha(a.exe)==arm["sha"] and arm["env"]["SPUD_BENCH_MATRIX"]==a.matrix and
                source["unchanged"] and source["completed"] and
                source["mode"]==mode,"worker plan")
        env.update(arm["env"])
        inputs["requests"]=inputs["bodies"]
        if a.placement:
            require("--no-profile" in cmd and "--mtp-2" in cmd and "--window-cache=true" in cmd
                    and cmd.count("q8")==2 and "--packed-kv" in cmd,"MTP placement")
            profile=Path(source["argv"][source["argv"].index("--placement")+1])/"candidate.json"
            require(sha(profile)==source["profile"],"placement changed")
            a.ctx,kv=int(cmd[cmd.index("--ctx")+1]),"q8"
        elif a.flash:
            require("--dflash2" in cmd and "--window-cache=true" in cmd and not a.packed,"draft plan")
            local=a.root.resolve()/"private"
            profiles=[p for p in (local/"Spud/profiles/v2").glob("*.json")
                      if sha(p)==source["profile"] and load(p)["environment"]==cmd[7]]
            require(len(profiles)==1,"missing draft profile")
            profile=profiles[0]
            reference=load(a.source/("1"+a.flash)/"story.json")["worker"]
            a.ctx,kv=262144,"q8"
        else:
            require(("--packed-kv" in cmd)==a.packed and cmd.count("nvfp4")==2,"KV settings")
            cmd[cmd.index("--ctx")+1]=str(a.ctx)
            cmd[cmd.index("--gpu-experts")+1]=str(a.experts)
            kv="nvfp4"
    elif a.nano:
        arm = source["arms"][a.nano]
        cmd = [str(a.exe.resolve()),*arm["cmd"][1:]]
        require(sha(a.exe)==arm["sha"] and arm["env"]["SPUD_BENCH_MATRIX"]==a.matrix and
                not a.packed and source["mode"]=="off" and source["unchanged"],"plain plan")
        env.update(arm["env"])
        inputs["requests"]=inputs["bodies"]
        a.ctx=int(cmd[cmd.index("--ctx")+1])
        kv="q8"
    else:
        cmd = [str(a.exe.resolve()),*source["command"][1:]]
        cmd[cmd.index("--ctx")+1]=str(a.ctx)
        cmd[cmd.index("--gpu-experts")+1]=str(a.experts)
        if a.packed:
            cmd.append("--packed-kv")
        require(cmd.count("nvfp4")==2,"KV settings")
        kv="nvfp4"
    if mode=="off":
        require("--no-profile" in cmd and "--no-mtp" in cmd,"settings")
    out=a.out
    out.mkdir(parents=True)
    if a.expert_prior:
        local=(out/"private").resolve()
        for kind, expected_hash in source["prior"].items():
            require(kind in ("v1","decode-v1"),"unsupported history type")
            counts=a.expert_prior.parent.parent/kind/a.expert_prior.name
            dest=local/"Spud/expert-history"/kind/counts.name
            dest.parent.mkdir(parents=True)
            shutil.copyfile(counts,dest)
            require(sha(dest)==expected_hash,"prior drift")
    configure(env,local)
    plan=dict(start=time.time(),argv=sys.argv,exe=sha(a.exe),profile=sha(profile),env=env,cmd=cmd)
    save(out/"plan.json",plan)
    prompt,expected=archive(a.round)
    body=request(prompt,4096)
    if a.flash:
        body.update(temperature=0.,top_k=1,top_p=1.)
    ids=tokens(cmd[0],cmd[5],body)
    require(MINIMUM<len(ids)<=a.ctx-body["max_tokens"],"invalid holdout length")
    print(out,len(ids),"tokens",flush=True)
    with q4.sensors(cfg,out),open_worker(cmd,out/"worker",keep_profiles=True) as worker:
        plan["loaded"]=time.time()
        log=worker.log.read_text(encoding="utf8",errors="replace")
        if a.nano or mode!="off":
            require("gfx1201 wave32" in log and "Matrix experiment MatrixTrial" in log,"inactive trial")
        else:
            require('"packed_kv":'+("true" if a.packed else "false") in log and
                    "plain expert placement reuse" in log, "inactive placement or KV mode")
        if a.expert_prior:
            require("Nano preload {" in log and '"changed":0,' not in log,"missing hot set")
        def ask(name,data):
            events={}
            result,answer=measure(worker,"NemoChonk" if a.nano else "Qwen4",data,token_arrivals=events,
                                  expected_ctx=a.ctx,expected_kv=(kv,kv))
            w=result["worker"]
            result.update(arrivals=events,answer=answer)
            save(out/(name+".json"),result)
            require(w["speculation"]==mode,"mode")
            if a.placement:
                require(w["configured_depth"]==mode and w["gpu_experts"]==int(cmd[cmd.index("--gpu-experts")+1])
                        and w["prefill_tile"]==int(cmd[cmd.index("--prefill-chunk")+1]),"MTP drift")
                if name!="warm":
                    require(w["mtp"]["proposed"]>0 and w["mtp"]["verified_rows"]>0,"MTP verification")
                return result
            if a.flash:
                require(w["gpu_experts"]==reference["gpu_experts"] and w["configured_depth"]=="dflash2" and
                        w["dflash2"]["weight_bytes"]==reference["dflash2"]["weight_bytes"],"draft drift")
                if name!="warm":
                    require(w["dflash2"]["proposed"]>0 and w["dflash2"]["verified_rows"]>0,"verification")
                return result
            if a.nano:
                require(w["tile"]==int(cmd[cmd.index("--prefill-chunk")+1]) and w["borrowed_slots"]>0,
                        "inactive loan or tile mismatch")
            else:
                require(w["gpu_experts"]==a.experts and w["rolling_experts"]
                        and w["configured_depth"]=="off" and w["prefill_tile"]==4096,"settings drift")
            return result
        ask("warm",inputs["requests"]["warm"])
        # Prime a different long-enough placement to exercise cross-request swaps.
        ask("prime",dict(inputs["requests"]["story"],max_tokens=48))
        data=ask("holdout",body)
        score=grade(data["answer"],expected)
        w=data["worker"]
        data.update(score=score,expected=expected,round=a.round,input_sha256=digest(ids))
        save(out/"holdout.json",data)
        plan["end"]=time.time()
        plan["unchanged"]=sha(profile)==plan["profile"] and sha(a.exe)==plan["exe"]
        save(out/"plan.json",plan)
        print(w["prompt"],w["generated"],data["finish"],score,w["cached"],w.get("retained_pairs"),
              data["timings"],flush=True)
        if mode!="off" or any(v.startswith("read") for v in a.matrix.split(",")):
            cache=w.get("window_cache",{})
            require(cache.get("hits",0)>0 and cache.get("fills",0)>0,"inactive read-through")
        require(plan["unchanged"] and w["prompt"]==len(ids) and w["cached"]==0
                and (a.nano or mode!="off" or "retained_pairs" in w) and data["finish"]=="stop" and score["exact"],
                "memory or quality check failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","exe","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--matrix",required=True)
    p.add_argument("--expert-prior",type=Path,help="independent Nano restart histogram")
    p.add_argument("--ctx",type=int,default=98304)
    p.add_argument("--experts",type=int,default=5200)
    p.add_argument("--packed",action="store_true")
    source=p.add_mutually_exclusive_group()
    source.add_argument("--flash",help="DFlash arm of a completed models.py run")
    source.add_argument("--placement",help="isolated fixed MTP arm from models.py")
    source.add_argument("--routed",help="fixed plain routed arm, overriding context and GPU cap")
    source.add_argument("--nano",help="fixed plain arm in a completed models.py run")
    p.add_argument("--round",type=int,required=True)
    run(p.parse_args())

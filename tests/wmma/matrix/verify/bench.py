"""Fresh-worker MTP-2 comparison with an existing, guarded optimizer profile."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"shared"))
from session import environment,configure,sha,q4,load,save,spud
from replay import tokens,request,FIXTURE
from report import delivered
from bench_long_tasks import body_for
from muse.serve import require


def requests(suite):
    body=request(FIXTURE)
    warm=dict(body,max_tokens=4096,messages=[dict(role="user",content=(
        "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
        "Output only the numbers and separators."))])
    if suite=="rust":
        return {"warm":warm,"rust":body}
    if suite=="short":
        return {k:body_for(k,True,128) for k in ("warm","story","math","code")}
    if suite=="brief":
        return {"warm":warm,**{
            name:dict(body,max_tokens=112,messages=[dict(role="user",content=question)])
            for name,question in [
                ("sort","Implement a stable in-place Rust sorting routine with tests. Explain invariants in detail.\n"+
                 "".join(f"Input {i}: {(i*i+13)%213}\n" for i in range(135))),
                ("packing","Explain and solve a two-truck scheduling problem step by step. Give complete pseudocode.\n"+
                 "".join(f"Parcel {i}: weight {i*11%99+1} deadline {i*13%31}\n" for i in range(110))),
            ]}}
    # Separate generated development data. No benchmark or holdout text.
    log="".join(f"job {i}: queued={i*17%509} sent={i*23%313} site={i%41} stage={(i*13)%11}\n" for i in range(2000))
    task=("Write a standalone Rust 2021 library to parse this queue trace, validate transitions, "
          "compute per-site totals, and provide an iterator over rejected lines. Include unit tests. "
          "Show the complete code and explain concurrency and numeric overflow.\n"+log)
    if suite=="extended":
        task+="\nProvide all modules, examples, Cargo files, CLI and at least 50 distinct tests in full. No placeholders."
    return {"warm":warm,"dev":dict(body,max_tokens={"dev":768,"extended":3072}.get(suite,4),
                                    messages=[dict(role="user",content=task)])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("suite",choices=["dev","extended","cost","short","brief","rust"])
    p.add_argument("arm",nargs="+",help="label=exe:matrix,flags (use '-' for disabled)")
    p.add_argument("--pairs",type=int,default=1)
    p.add_argument("--model",choices=["q4","iq3"],default="q4")
    p.add_argument("--verify",type=int)
    p.add_argument("--dynamic",nargs="+",default=[])
    p.add_argument("--placement",type=Path)
    p.add_argument("--fixed",nargs="+",default=[])
    a=p.parse_args()
    root=a.root.resolve()
    cfg,case,env,saved,profile,local=environment(root,a.model)
    model=(root.parents[1]/case["model"]).resolve(strict=True)
    case.update(model=str(model))
    env=dict(env,SPUD_BENCH_TOKEN_EVENTS="1")
    if a.suite=="cost":
        case["serve_flags"]=["--prefill-costs"]
    if a.verify:
        case["serve_flags"]=["--verify-costs",str(a.verify)]
    if a.placement:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from optimize import selection
        cfgdir=a.placement
        records=load(cfgdir/"observations.json")
        fixed=load(cfgdir/"candidate.json")
        require(sha(cfgdir/"candidate.json")==load(cfgdir/"manifest.json")["decision"],"isolated decision")
        selection(records,fixed,262144,[m["health"]["gpu_experts"] for m in records],"mtp-2")
        fixed_cmd=next(m["command"] for m in records if m["health"]["gpu_experts"]==fixed["experts"])
        require(Path(fixed_cmd[5])==model and "--no-profile" in fixed_cmd and "--mtp-2" in fixed_cmd
                and "--prefill-loan=true" in fixed_cmd,"placement plan")
    out=a.out.resolve()
    out.mkdir()
    arms={}
    for arg in a.arm:
        label,_,spec=arg.partition("=")
        name,_,flags=spec.rpartition(":")
        exe=Path(name).resolve(strict=True)
        cmd=[str(exe),*case["cmd"][1:]]
        cmd[5]=str(model)
        settings=dict(env)
        if flags!="-":
            settings["SPUD_BENCH_MATRIX"]=flags
        fixed_mode=label in a.fixed
        if fixed_mode:
            require(a.placement is not None,"missing placement")
            cmd=[str(exe),*fixed_cmd[1:]]
        extra=list(case.get("serve_flags",[]))
        if label in a.dynamic:
            extra+=["--dynamic-experts"]
        arms[label]=dict(env=settings,exe_sha256=sha(exe),cmd=cmd,serve_flags=extra,profile=not fixed_mode)
    require(set(a.dynamic+a.fixed)<=arms.keys(),"invalid arm")
    require(len(a.arm)==len(arms) and a.pairs>0,"bad plan")
    order=[list(arms)[::1 if i%2==0 else -1] for i in range(a.pairs)]
    plan=dict(argv=sys.argv,script=sha(__file__),start=time.time(),order=order,arms=arms,
              profile=sha(profile),saved=sha(saved),model_size=model.stat().st_size,
              model_modified=model.stat().st_mtime_ns,suite=a.suite,
              rule="Prefill, first-to-last delivered decode and TTFT per task. Exclude drift in profile, "
                   "mode, requests, cache or incomplete generation. Retain ID differences as failures. "
                   "Exploratory below 3 pairs. All deltas same direction, median above max(1%,2 MAD).")
    save(out/"plan.json",plan)
    inputs=[]
    for task,body in requests(a.suite).items():
        ids=[tokens(exe,model,body) for exe in dict.fromkeys(v["cmd"][0] for v in arms.values())]
        require(all(v==ids[0] for v in ids),"tokenizer drift")
        if task=="rust":
            require(len(ids[0])==69999,"fixture")
        inputs.append((task,body,ids[0]))
    save(out/"inputs.json",inputs)
    seen={}
    try:
        for pair,seq in enumerate(order,1):
            for label in seq:
                arm=arms[label]
                configure(arm["env"],local)
                d=out/(str(pair)+label)
                d.mkdir()
                info={**case,**arm,"start":time.time()}
                save(d/"run.json",info)
                with q4.sensors(cfg,d):
                    spud(arm["cmd"],d,inputs,info,0)
                info["end"]=time.time()
                save(d/"run.json",info)
                for task,_,ids in inputs[1:]:
                    r=load(d/(task+".json"))
                    w=r["worker"]
                    mt=w["mtp"]
                    require(mt.get("vocab_policy")=="adaptive" and mt["shortlist_steps"]>0 and
                            '"paired_mmq":true' in (d/"live/worker.log").read_text(encoding="utf8"),
                            "draft or MMQ fallback")
                    if "verify-adapt" in arm["env"].get("SPUD_BENCH_MATRIX",""):
                        lines=(d/"live/worker.log").read_text(encoding="utf8").splitlines()
                        chosen=[line for line in lines if line.startswith("Verification policy ")]
                        require(len(chosen)>=list(requests(a.suite)).index(task)+1,"no adaptive dispatch")
                    if task=="dev" or task=="rust":
                        log=(d/"live/worker.log").read_text(encoding="utf8")
                        require('"prefill_loan":true' in log and 'Prompt workspace {"tile":8192' in log,
                                "missing prompt enlargement")
                    if label in a.fixed:
                        require(w["gpu_experts"]==fixed["experts"] and w["prefill_tile"]==int(
                            fixed_cmd[fixed_cmd.index("--prefill-chunk")+1]),"placement drift")
                    require(not r["exclusions"] and w["configured_depth"]=="mtp-2"
                            and mt["verified_rows"] and mt["proposed"] and w["tokens_sha256"]
                            and w["prompt"]==len(ids) and w["cached"]==0,"MTP replay")
                    if a.suite=="rust":
                        require(r["answer"].strip() and r["finish"]=="stop","incomplete")
                    else:
                        require(w["generated"]==r["output_limit"],"incomplete")
                    delivery=delivered(r,"spud","Qwen4",True)
                    require(delivery["decode_tps"] and delivery["p99_ms"] is not None,"delivery events")
                    print(d.name,task,round(r["prefill_tps"],1),round(delivery["decode_tps"],2),
                          round(w["mapped_bytes"]/1e9,2),w["copies"]["cache_slots"],
                          round(mt["verify_s"],3),round(w["prefill_ple_wait_s"],3),
                          "match" if seen.setdefault(task,w["tokens_sha256"])==w["tokens_sha256"] else "DIFF",flush=True)
        plan["complete"]=True
    finally:
        plan.update(end=time.time(),unchanged=sha(profile)==plan["profile"] and sha(saved)==plan["saved"])
        save(out/"plan.json",plan)
        require(plan["unchanged"],"profile changed")


if __name__=="__main__":
    main()

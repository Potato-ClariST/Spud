"""Restart with and without a frozen, independent aggregate expert history."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"verify"))
from bench import configure, environment, load, q4, requests, require, save, sha, spud, tokens
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verify'))
from summarize import compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("exe",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("export",type=Path)
    p.add_argument("--matrix",required=True)
    p.add_argument("--pairs",type=int,default=4)
    p.add_argument("--model",choices=["q4","iq3","gs","iq4"],default="q4")
    p.add_argument("--prior",type=Path)
    p.add_argument("--arms",default="OH")
    p.add_argument("--outputs",type=int,default=112)
    p.add_argument("--compact",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--seed-only",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    if a.model in ("gs","iq4"):
        cfg=load(root/"v35.json")
        case=load(root/"formal.json")["cases"][f"r1-b-{a.model}-auto"]
        env={"SPUD_I8_PREFILL":"off"}
        saved=root/"short-gate"/(a.model+".json")
        original=root/"private"
        profile=original/"Spud/profiles/v2"/(load(saved)["profile_key"]+".json")
        require(load(profile)["environment"]==case["cmd"][7],"profile mismatch")
    else:
        cfg,case,env,saved,profile,original=environment(root,a.model)
    model=(root.parents[1]/case["model"]).resolve(strict=True)
    exe=a.exe.resolve(strict=True)
    cmd=[str(exe),*case["cmd"][1:]]
    cmd[5]=str(model)
    env=dict(env,SPUD_BENCH_TOKEN_EVENTS="1",SPUD_BENCH_MATRIX=a.matrix)
    if a.trace:
        env["SPUD_BENCH_ROUTE_COUNTS"]="1"
    out=a.out.resolve()
    out.mkdir()
    flags={"O":[],"C":["--expert-history"],"S":["--expert-history","--skew-experts"],
           "H":["--expert-history","--preload-experts"]}
    flags["D"]=flags["H"]+["--preload-decode-rows","384"]
    flags["P"]=flags["D"]+["--preload-parallel"]
    flags["L"]=flags["H"]+["--preload-parallel"]
    flags["R"]=flags["P"]+["--preload-resume"]
    # Each digit denotes an opt-in read-through budget in 64ths.
    budgets={"3":32,"4":40,"5":48,"6":64}
    for arm in budgets:
        flags[arm]=flags["P"]
    matrices={arm:a.matrix+(f",window{budgets[arm]}" if arm in budgets else "") for arm in a.arms}
    decode=any("--preload-decode-rows" in flags[k] for k in a.arms)
    arms={key:flags[key] for key in a.arms}
    order=[list(arms)[::1 if i%2==0 else -1] for i in range(a.pairs)]
    plan=dict(argv=sys.argv,script=sha(__file__),start=time.time(),order=order,arms=arms,matrices=matrices,
              profile=sha(profile),saved=sha(saved),exe=sha(exe),suite="restart",
              rule="No warmup. First and second unrelated prompts after fresh worker start. "
                   "Exclude mismatching histories, modes, profiles, prefix hits, IDs, incomplete turns. "
                   "Directional if at least three pairs, unanimous and above max(1%,2 MAD).")
    save(out/"plan.json",plan)
    prompts=requests("brief")
    def pack(k,v):
        return (k,v,tokens(exe,model,v))
    tests=[pack(k,dict(v,max_tokens=a.outputs)) for k,v in prompts.items() if k!="warm"]
    if a.compact:
        task=dict(prompts["sort"],max_tokens=a.outputs,messages=[dict(role="user",content=
            "Write a Rust module with property tests and a detailed explanation. Implement a parser for "
            "inventory movements, checking for duplicate event IDs and reporting totals by warehouse. "
            "Use only std and ensure every failure is reported. Provide the full source first. Examples:\\n"+
            "".join(f"move {i} station={i%9} units={17*i%41}\\n" for i in range(15)))])
        tests=[pack("ledger",task)]
    save(out/"inputs.json",tests)
    seed=dict(prompts["sort"],max_tokens=384 if decode else 64,messages=[dict(role="user",content=
        "Produce a documented Rust function for sorting key-value pairs and unit tests.\n"+
        "".join(f"key {i} -> {(i*31)%512}\n" for i in range(340)))])
    train=[pack("seed",seed)]
    save(out/"training.json",train)
    trace={}
    def run(name,flags,entries,counts=None):
        d=out/name
        local=d/"private"
        copied=local/profile.relative_to(original)
        copied.parent.mkdir(parents=True)
        shutil.copyfile(profile,copied)
        history=local/"Spud/expert-history/v1"
        if counts:
            history.mkdir(parents=True)
            dst=history/counts.name
            shutil.copyfile(counts,dst)
            require(sha(dst)==plan["prior"],"history clone")
            if "--preload-decode-rows" in flags:
                src=counts.parent.parent/"decode-v1"/counts.name
                target=history.parent/"decode-v1"/counts.name
                target.parent.mkdir()
                shutil.copyfile(src,target)
                require(sha(target)==plan["decode_prior"],"decode clone")
            if "--preload-resume" in flags:
                hint=counts.parent.parent/"tile-v1"/(counts.stem+".stamp")
                to=history.parent/"tile-v1"/hint.name
                to.parent.mkdir()
                shutil.copyfile(hint,to)
                require(sha(to)==plan["tile"],"tile clone")
        env["SPUD_BENCH_MATRIX"]=matrices.get(name[-1],a.matrix)
        configure(env,local)
        info=dict(case,cmd=cmd,env=env,serve_flags=flags,model=str(model),cli_sha256=plan["exe"],start=time.time())
        save(d/"run.json",info)
        with q4.sensors(cfg,d):
            spud(cmd,d,entries,info,0)
        info["end"]=time.time()
        save(d/"run.json",info)
        require(sha(copied)==plan["profile"],"private profile drift")
        for i,(key,body,ids) in enumerate(entries):
            r=load(d/(key+".json"))
            m=r["worker"]
            require(not r["exclusions"] and m["cached"]==0 and m["prompt"]==len(ids)
                    and m["generated"]==body["max_tokens"] and m["tokens_sha256"]
                    and m["configured_depth"]=="mtp-2" and m["mtp"]["verified_rows"]
                    and m["expert_history_seeded"]==bool(counts),"restart runtime")
        lines=(d/"live/worker.log").read_text(encoding="utf8").splitlines()
        hot=next((s for s in lines if s.startswith("Expert preload {")),None)
        require(bool(hot)==bool(counts and "--preload-experts" in flags),"runtime preload missing")
        weights=next(v for v in lines if v.startswith("Startup weights "))
        if "--preload-parallel" in flags:
            require('"parallel":true' in weights,"overlap unavailable")
        if counts and "--preload-resume" in flags:
            require(any(l.startswith("Expert resume:") for l in lines),"no matching resume hint")
        if a.trace:
            observed=[json.loads(v.removeprefix("Prompt slots ")) for v in lines if v.startswith("Prompt slots ")]
            decoded=[v.split()[-1] for v in lines if v.startswith("Decode counts ")]
            require(len(observed)==len(decoded)==len(entries),"incomplete logical routes")
            for (key,_,_),counts_row,dec in zip(entries,observed,decoded):
                require((counts_row["counts_sha256"],dec)==trace.setdefault(key,(counts_row["counts_sha256"],dec)),"route aggregate drift")
        print(name,weights,flush=True)
        return history
    try:
        counts=a.prior
        if counts is None:
            history=run("train",flags["R" if "R" in arms else "D" if decode else "H"],train)
            counts,=history.glob("*.counts")
        plan.update(prior=sha(counts),size=counts.stat().st_size)
        if decode:
            plan["decode_prior"]=sha(counts.parent.parent/"decode-v1"/counts.name)
        if "R" in arms:
            plan["tile"]=sha(counts.parent.parent/"tile-v1"/(counts.stem+".stamp"))
        save(out/"plan.json",plan)
        if a.seed_only:
            return
        for i,sequence in enumerate(order,1):
            for arm in sequence:
                run(str(i)+arm,arms[arm],tests,counts if arms[arm] else None)
        plan.update(complete=True,trace=trace)
    finally:
        plan.update(end=time.time(),unchanged=sha(profile)==plan["profile"] and sha(saved)==plan["saved"])
        save(out/"plan.json",plan)
    compare(out,a.export)


if __name__=="__main__":
    main()

"""Restart with and without a frozen, independent aggregate expert history."""
import argparse
from pathlib import Path
import shutil
import sys
import time

from bench import configure, environment, load, q4, requests, require, save, sha, spud, tokens
sys.path.insert(0,str(Path(__file__).resolve().parent))
from summarize import compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("exe",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("export",type=Path)
    p.add_argument("--matrix",required=True)
    p.add_argument("--pairs",type=int,default=4)
    p.add_argument("--skew",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    cfg,case,env,saved,profile,original=environment(root,"q4")
    model=(root.parents[1]/case["model"]).resolve(strict=True)
    exe=a.exe.resolve(strict=True)
    cmd=[str(exe),*case["cmd"][1:]]
    cmd[5]=str(model)
    env=dict(env,SPUD_BENCH_TOKEN_EVENTS="1",SPUD_BENCH_MATRIX=a.matrix)
    out=a.out.resolve()
    out.mkdir()
    arms={"O":[],"C":["--expert-history"]}
    if a.skew:
        arms["S"]=["--expert-history","--skew-experts"]
    order=[list(arms)[::1 if i%2==0 else -1] for i in range(a.pairs)]
    plan=dict(argv=sys.argv,script=sha(__file__),start=time.time(),order=order,arms=arms,
              profile=sha(profile),saved=sha(saved),exe=sha(exe),suite="restart",
              rule="No warmup. First and second unrelated prompts after fresh worker start. "
                   "Exclude mismatching histories, modes, profiles, prefix hits, IDs, incomplete turns. "
                   "Directional if at least three pairs, unanimous and above max(1%,2 MAD).")
    save(out/"plan.json",plan)
    prompts=requests("brief")
    def pack(k,v):
        return (k,v,tokens(exe,model,v))
    tests=[pack(k,v) for k,v in prompts.items() if k!="warm"]
    save(out/"inputs.json",tests)
    seed=dict(prompts["sort"],max_tokens=64,messages=[dict(role="user",content=
        "Produce a documented Rust function for sorting key-value pairs and unit tests.\n"+
        "".join(f"key {i} -> {(i*31)%512}\n" for i in range(340)))])
    train=[pack("seed",seed)]
    save(out/"training.json",train)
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
        configure(env,local)
        info=dict(case,cmd=cmd,env=env,serve_flags=flags,model=str(model),start=time.time())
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
        return history
    try:
        history=run("train",arms["C"],train)
        counts,=history.glob("*.counts")
        plan.update(prior=sha(counts),size=counts.stat().st_size)
        save(out/"plan.json",plan)
        for i,sequence in enumerate(order,1):
            for arm in sequence:
                run(str(i)+arm,arms[arm],tests,counts if arms[arm] else None)
        plan["complete"]=True
    finally:
        plan.update(end=time.time(),unchanged=sha(profile)==plan["profile"] and sha(saved)==plan["saved"])
        save(out/"plan.json",plan)
    compare(out,a.export)


if __name__=="__main__":
    main()

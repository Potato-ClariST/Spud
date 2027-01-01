"""Cold process comparisons. Isolated copies only, no warmup or prefix."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import (body_for, configure, digest, environment, measure, open_worker,
                    q4, require, save, setup, sha, tokens)


def read_counts(path):
    buf = path.read_bytes()
    require(buf[:8] == b"SPUDHST1" and buf[8:40].hex() == path.stem, "wrong profile")
    return [v for v, in struct.iter_unpack("<I", buf[40:])]


def marker(log, key):
    return [json.loads(line[len(key):]) for line in log.splitlines() if line.startswith(key)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "exe", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--prior", type=Path)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--arms", default="OH")
    p.add_argument("--tasks", nargs="+", default=["story","math","code"])
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--matrix", default="dot,compact,pair,two,reuse,read32,recent")
    a = p.parse_args()
    a.family = "nano"
    cfg, case, base, gate, profile, local = environment(a.root.resolve(), a.family)
    cmd, bodies, _, ctx, kv = setup(a, case)
    cmd[0] = str(a.exe.resolve(strict=True))
    mode = "off" if a.plain else "ngram"
    env = dict(base, SPUD_BENCH_TOKEN_EVENTS="1", SPUD_BENCH_MATRIX=a.matrix)
    out = a.out.resolve()
    out.mkdir()
    stages = ["v1","decode-v1"]
    priors = {s:a.prior.parent.parent/s/a.prior.name for s in stages} if a.prior else {}
    order = [a.arms[::1 if i%2==0 else -1] for i in range(a.pairs)] if priors else ["E"]
    flags = ["--expert-history","--preload-experts","--preload-decode-rows","384"]
    arms = {"O":[], "E":flags, "P":flags[:2], "H":flags, "B":flags+["--preload-parallel"], "Z":flags+["--preload-parallel"]}
    arms.update(W=arms["B"],U=arms["O"],S=arms["B"]+["--preload-stream"])
    wide = "WUS"
    plan = dict(start=time.time(), argv=sys.argv, exe=sha(a.exe), script=sha(__file__),
                profile=sha(profile), gate=sha(gate), env=env, cmd=cmd, mode=mode, arms=arms,
                order=order, pair_wide=wide, prior={k:sha(v) for k,v in priors.items()},
                primary="First turn delivered decode (N-1)/(last-first), first client TTFT and launch to ready.",
                rule="Fresh process, all scheduled pairs. No warmup. Exclude incomplete, cached, mode, placement or ID drift. "
                     "At least 3 valid pairs, unanimous, abs median delta > max(1%,2 MAD).")
    save(out/"plan.json",plan)
    if not priors:
        # No evaluation prompt or expected output enters the frozen prior.
        bodies["seed"] = dict(body_for("code",True,None), messages=[dict(role="user",content=
            "Implement and explain a Python parser for a timetable log. Include example test cases and "
            "validation of station names, times and delays. Give full source first. Data:\n"+
            "".join(f"line {i} station {i%37} delay {(i*19)%43}\n" for i in range(187)))])
    tests = {}
    for task in a.tasks if priors else ["seed"]:
        body = dict(bodies[task], max_tokens=a.limit if priors else 256)
        tests[task] = (body, tokens(cmd[0],cmd[5],body))
    save(out/"inputs.json",tests)
    rows, outputs = [], {}
    placement = None
    try:
        for pair, seq in enumerate(order,1):
            for arm in seq:
                d = out/f"{pair}{arm}"
                private = d/"private"
                clone = private/profile.relative_to(local)
                clone.parent.mkdir(parents=True)
                shutil.copyfile(profile, clone)
                history = private/"Spud/expert-history"
                if arm in "HPBWS":
                    for kind, src in priors.items():
                        dst = history/kind/src.name
                        dst.parent.mkdir(parents=True)
                        shutil.copyfile(src,dst)
                        require(sha(dst)==plan["prior"][kind],"prior drift")
                current = env.copy()
                if arm in wide:
                    current["SPUD_BENCH_MATRIX"] += ",pair-wide"
                configure(current,private)
                save(d/"command.json",dict(cmd=cmd+arms[arm],env=current))
                print(pair,arm,"loading",flush=True)
                with q4.sensors(cfg,d):
                    start = time.time()
                    with open_worker(cmd+arms[arm],d/"worker",keep_profiles=True) as worker:
                        ready = time.time()-start
                        log = (d/"worker/worker.log").read_text(encoding="utf8",errors="replace")
                        startup, = marker(log,"NemoChonk startup ")
                        preload = marker(log,"Nano preload ")
                        save(d/"startup.json",dict(start=start,seconds=ready,worker=startup,preload=preload))
                        if not a.plain:
                            require("key "+profile.stem in log, "wrong applied profile")
                        require("gfx1201 wave32" in log and "Matrix experiment MatrixTrial" in log,"device drift")
                        require(bool(preload)==(arm not in "OU") and startup["audit"],"inactive trial")
                        if arm in "BZWS":
                            require(preload[0]["batched"]>0,"inactive page batch")
                        if arm=="S":
                            stage,=marker(log,"GGUF stage ")
                            require(preload[0]["staged_bytes"]==stage["bytes"]>0,"incomplete stream")
                        if preload:
                            require(preload[0]["layers"] and (preload[0]["changed"]>0)==(arm not in "EZ"),"history mismatch")
                        fixed = [startup[k] for k in ("gpu_allocated","weights","overhead","cache_slots","shadow_bytes")]
                        placement = placement or fixed
                        require(placement==fixed,"placement drift")
                        for task, (body,ids) in tests.items():
                            events = {}
                            data,_ = measure(worker,"NemoChonk",body,token_arrivals=events,
                                             expected_ctx=ctx,expected_kv=(kv,kv))
                            w = data["worker"]
                            save(d/(task+".json"),dict(data,arrivals=events,input_sha256=digest(ids)))
                            n = body["max_tokens"]
                            require(w["prompt"]==len(ids) and not w["cached"] and w["speculation"]==mode,"mode drift")
                            require(w["generated"]==n==len(events) and w["tokens_sha256"],"length")
                            require(w["tokens_sha256"]==outputs.setdefault(task,w["tokens_sha256"]),"output drift")
                            gaps = sorted(1000*(events[j]-events[j-1]) for j in range(2,n+1))
                            hit = w["decode_hits"]
                            cache = w["window_cache"]
                            lookup = w["lookup"]
                            if arm in wide:
                                require("pair_wide: true" in log and cache["ways"]>32*28,"inactive second bank")
                            require(cache["hits"]>0 and cache["fills"]>0,"inactive demand")
                            require(abs(data["client_decode_tps"]-(n-1)/(events[n]-events[1]))<0.001,"decode timing")
                            row = dict(pair=pair,arm=arm,mode=mode,task=task,prompt=len(ids),generated=n,
                                ways=cache.get("ways","N/A"),borrowed=w["borrowed_slots"],
                                input_sha256=digest(ids),tokens_sha256=w["tokens_sha256"],
                                ready=ready,load=startup["load_s"],ttft=data["client_ttft_s"],
                                prefill=data["timings"]["prefill_tps"],decode=(n-1)/(events[n]-events[1]),
                                wall=data["client_s"],hit_pct=100*hit["vram"]/sum(hit.values()),
                                mapped_mb=w["decode_mapped_gb_per_tok"]*1000,
                                promotions=w["promotions"],fills=cache["fills"],hits=cache["hits"],
                                proposed=lookup["proposed"],accepted=lookup["accepted"],
                                **{f"p{p}_ms":gaps[math.ceil(len(gaps)*p/100)-1] for p in (50,95,99)})
                            rows.append(row)
                            with (out/"rows.csv").open("w",newline="") as f:
                                writer = csv.DictWriter(f,fieldnames=row)
                                writer.writeheader()
                                writer.writerows(rows)
                            print(pair,arm,task,*(round(row[k],3) for k in
                                  ("ready","load","prefill","ttft","decode","hit_pct","mapped_mb")),flush=True)
                require(sha(clone)==plan["profile"],"profile drift")
                if arm not in "OU":
                    for kind in stages[:1 if arm=="P" else 2]:
                        file, = (history/kind).glob("*.counts")
                        prior = read_counts(priors[kind]) if arm not in "EZ" else []
                        counts = read_counts(file)
                        require(sum(counts)>sum(prior),"missing new counts")
                save(d/"end.json",dict(end=time.time()))
        plan["complete"] = True
    finally:
        plan.update(end=time.time(),unchanged=sha(profile)==plan["profile"] and
                    sha(gate)==plan["gate"] and sha(a.exe)==plan["exe"])
        save(out/"plan.json",plan)
        require(plan["unchanged"],"source drift")


if __name__=="__main__":
    main()

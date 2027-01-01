"""Serial, paired reruns of pinned local workers. Reuse only recorded requests."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback

import evaluate
import replay
import report
from session import configure, q4
from shared.publish import check, startup, verification
from replay import load, save, sha

HERE = Path(__file__).resolve().parent
DECODER = Path("target/debug/examples/long_answers.exe").resolve()
REFS = dict(muse="shared/s3/muse-speed/speed-1-B", nano="shared/s4/nano-speed/speed-1-B",
            iq3s="pipeline/p3/recheck/speed-1-F", q4="pipeline/q4/speed/speed-1-F")
STRATA = {"muse": dict(auto="p1-a-muse", dflash="p1-c-muse", off="fixed1-a-muse"),
          "nano": dict(auto="p1-a-nano")}
for model in ("iq3s", "q4"):
    STRATA[model] = {v: f"v35-{model}-strata-{v}" for v in ("auto", "dflash")}
SHORT = ["warm", "story", "math", "code", "2k", "8k"]
LONG = ["warm", "rust", "holdout"]


def metadata(path):
    a = Path(path).stat()
    return [a.st_size, a.st_mtime_ns]


def make_plan(root, lab):
    files = [Path(__file__), Path(replay.__file__), Path(report.__file__), HERE/"session.py",
             HERE/"evaluate.py", HERE/"publish.py", Path(q4.__file__), lab/"plan.md",
             DECODER, root/"v35.json"]
    cfg = load(root/"v35.json")
    files.append(Path(cfg["cli"]))
    specs = {}
    data = {}
    assets = {}
    for key, rel in REFS.items():
        old = root / rel
        ref = load(old/"run.json")
        show = load(old/"show.json")
        profile = Path(show["profile_path"])
        check(profile.is_relative_to(root), "expected isolated profile")
        files.extend([old/"run.json", old/"inputs.json", old/"show.json", profile])
        data[key] = dict(old=str(old), local=str(profile.parents[3]), profile=str(profile),
                         round=ref["round"], spud_mode=ref["expected_mode"])
        check(Path(data[key]["local"])/"Spud/profiles/v2"/profile.name == profile, "profile root")
        for label, prior in dict(STRATA[key], spud=rel).items():
            path = root/prior/"run.json"
            v = load(path)
            exe = Path(v["cmd"][0])
            check(sha(exe) == v["exe_sha256"], str(exe))
            check(v["cli_sha256"] == sha(cfg["cli"]), "tokenizer")
            check(v["model"] == ref["model"] and v["family"] == ref["family"], "target")
            files.extend([path, exe])
            for x in v["cmd"][1:]:
                if Path(x).is_file():
                    assets[str(Path(x).resolve())] = metadata(x)
            specs[key+"-"+label] = str(path)
        if key in ("muse", "nano"):
            parent = old.parents[1]
            check(sha(evaluate.verify(parent)) == ref["exe_sha256"], "shared executable")
            files.extend([parent/"recipe.json", parent/"modules.csv", parent/"binary.csv"])
        ids = load(old/"inputs.json")
        for name,r in ids.items():
            body = r["body"]
            check(body["seed"] == 42, "seed")
            if body["temperature"]:
                check((body["temperature"],body["top_p"],body["top_k"]) == (0.7,0.9,20), "sample")
            check(replay.digest(r["ids"]) == load(old/(name+".json"))["input_sha256"], "token IDs")
        check(len(ids["holdout"]["ids"]) > 65536, "short holdout")
    jobs = []
    for stage, n in (("short",4),("long",1)):
        for pair in range(1,n+1):
            for key in REFS:
                sides = [*STRATA[key], "spud"]
                tasks = LONG if stage=="long" else SHORT+(["inventory"] if key=="nano" else [])
                for side in (sides if pair%2 else sides[::-1]):
                    label = f"{stage}{pair}-{key}-{side}"
                    jobs.append(dict(label=label, stage=stage, pair=pair, model=key, side=side,
                                     order="AB" if pair%2 else "BA", tasks=tasks))
    return dict(created=time.time(), fingerprints={str(p.resolve()):sha(p) for p in files},
                assets=assets, specs=specs, data=data, jobs=jobs)


def validate(plan):
    for name,h in plan["fingerprints"].items():
        check(sha(name)==h, "changed input "+name)
    for name,s in plan["assets"].items():
        check(metadata(name)==s, "changed asset "+name)


def execute(root, lab, plan, job, out):
    key, side = job["model"], job["side"]
    meta = plan["data"][key]
    old = Path(meta["old"])
    v = load(Path(plan["specs"][key+"-"+side]))
    cfg = load(root/"v35.json")
    requests = load(old/"inputs.json")
    inputs = {t: requests[t] for t in job["tasks"]}
    print(time.strftime("%X"), job["label"], flush=True)
    if side=="spud":
        case = {k:v[k] for k in ("model","family","cmd","engine","profile","expected_mode","token_events","tune","cli_sha256")}
        check(not v.get("serve_flags") and not v.get("tune"),"unexpected flags")
        exe = Path(v["cmd"][0])
        evaluate.invoke(out,cfg,case,v["env"],meta["local"],exe,inputs,meta["round"],job["stage"],
                        variant=key,pair=job["pair"],side=side,order=job["order"])
        profile = load(out/"show.json")
        ref = load(old/"show.json")
        check(profile["profile_status"]=="applied" and all(profile[k]==ref[k] for k in
              ("profile_key","settings","speculation")), "profile changed")
        if key in ("muse","nano"):
            enabled = load(old/"evidence.json")["groups"]
            evidence = evaluate.digest(out,load(old.parents[1]/"recipe.json"),dict(enabled=enabled))
            check(not evidence["missing"], "missing group")
            logs = [p/"live/worker.log" for p in (out,old)]
            check(startup(logs[0])==startup(logs[1]), "placement changed")
            check(verification(logs[0])["fingerprint"]==verification(logs[1])["fingerprint"],"GGUF changed")
    else:
        configure({},root/"private")
        out.mkdir()
        save(out/"inputs.json",inputs)
        start = time.time()
        info = dict(v,engine="strata",variant=key,side=side,pair=job["pair"],order=job["order"],
                    tasks=list(inputs),stage=job["stage"],round=meta["round"],start_unix=start,
                    recorder_sha256=sha(replay.__file__))
        save(out/"run.json",info)
        with q4.sensors(cfg,out):
            try:
                replay.strata(info["cmd"],out,[(k,x["body"],x["ids"]) for k,x in inputs.items()])
            finally:
                save(out/"elapsed.json",dict(seconds=time.time()-start))
    report.TASKS=tuple(inputs)
    rows = list(report.collect(out,DECODER))
    report.write(out/"observations.csv",rows)
    check([i["task"] for i in rows]==list(inputs), "missing task")
    print(job["label"], [(i["task"],i["mode"],i["verified"],i["status"]) for i in rows],flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--through",type=int,default=60)
    p.add_argument("--retry",action="append",default=[])
    a = p.parse_args()
    root = a.root.resolve()
    lab = root/"shared"/a.name
    manifest = lab/"schedule.json"
    if a.prepare:
        check(not manifest.exists(),"existing experiment")
        plan=make_plan(root,lab)
        save(manifest,plan)
        print(len(plan["jobs"]), "jobs prepared")
        return
    plan = load(manifest)
    stamp = sha(manifest)
    for job in plan["jobs"][:a.through]:
        key = job["label"]
        out = lab/key
        for n in range(1,5):
            if not out.exists() or (out/"complete.json").is_file():
                break
            if key not in a.retry:
                print("incomplete",out.name,flush=True)
                break
            out=lab/f"{key}-retry{n}"
        if out.exists():
            if (out/"complete.json").is_file():
                check(load(out/"complete.json")["plan"]==stamp, "plan mismatch")
            continue
        validate(plan)
        try:
            execute(root,lab,plan,job,out)
            save(out/"complete.json",dict(plan=stamp,done=time.time(),label=key))
        except Exception:
            out.mkdir(exist_ok=True)
            (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
            traceback.print_exc()
    print(time.strftime("%X"),"finished",a.through,flush=True)


if __name__=="__main__":
    main()

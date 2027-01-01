"""Independent additions for proposal counts. The frozen inputs and original decisions stay intact."""
import argparse
import json
from pathlib import Path
import random
import secrets
import threading
import traceback

from acceptance import check_files, monitor, session
from assessment import acceptance_rate, measure, paired, populations, read_lines, records
from independent import digest, encode, load, long_question, question, save, sha
from report import write


def generate(root,folder,plan):
    check_files(root)
    folder.mkdir()
    seed=secrets.token_hex(32)
    save(folder/"seed.json",dict(seed=seed))
    g=random.Random(seed)
    model=plan["cases"]["base"]["model"]
    known={a["input_sha256"] for name in ("archive","quality","speed","warm")
           for a in read_lines(root/"data"/(name+".jsonl"))}
    # Fix all counts, language balance and alternating order before the first extra request.
    archive=[]
    for i in range(32):
        item=long_question(g,("hk","en")[i%2],i%3)
        item["task"]=f"extra-archive-{i}"
        archive.append(item)
    retrieval=[question(g,("hk","en")[i%2],"retrieval",100+i,False) for i in range(24)]
    sizes=[]
    with (folder/"added.jsonl").open("x",encoding="utf8") as stream:
        for item in retrieval+archive:
            ids=encode(str(root/"spud.exe"),model,item["body"])
            key=digest(ids)
            if key in known or len(ids)+item["body"]["max_tokens"]>262144:
                raise ValueError("duplicate or oversized input")
            known.add(key)
            if item["category"]=="archive":
                if not 65536<len(ids)<=131072:
                    raise ValueError(f"invalid length {len(ids)}")
                sizes.append(len(ids))
            item.update(input_sha256=key,prompt=len(ids),ids=ids)
            print(json.dumps(item,ensure_ascii=False),file=stream)
    save(folder/"extra-sha.json",dict(added=sha(folder/"added.jsonl"),seed=sha(folder/"seed.json")))
    print("locked",len(retrieval),len(archive),min(sizes),max(sizes),flush=True)


def batches(folder):
    hashes=load(folder/"extra-sha.json")
    if hashes!={"added":sha(folder/"added.jsonl"),"seed":sha(folder/"seed.json")}:
        raise ValueError("additional inputs changed")
    items=list(read_lines(folder/"added.jsonl"))
    if len(items)!=56 or len({item["input_sha256"] for item in items})!=56:
        raise ValueError("missing or duplicate items")
    for i,arms in enumerate((("base","verify"),("verify","base"))):
        part=items[i*12:i*12+12]+items[24+16*i:40+16*i]
        for arm in arms:
            yield f"batch{i+1}-{arm}",arm,part


def evaluate(root,folder):
    check_files(root)
    limits=load(root/"freeze.json")["requirements"]
    fresh=[]
    for key,arm,items in batches(folder):
        path=folder/key
        done=load(path/"done.json")
        file=path/"records.jsonl"
        if (done["requests"]!=len(items) or done["records_sha256"]!=sha(file)
            or done["dispatched"]!=(["verify"] if arm=="verify" else [])):
            raise ValueError("unverified session")
        it=read_lines(file)
        if next(it)["task"]!="warm":
            raise ValueError("warmup missing")
        for row,item in zip(it,items,strict=True):
            if (row["task"]!=item["task"] or row["input_sha256"]!=item["input_sha256"] or
                    digest(item["ids"])!=item["input_sha256"]):
                raise ValueError("changed identity")
            w=row["worker"]
            if w["cached"]!=0 or w["prompt"]!=len(item["ids"]):
                raise ValueError("invalid prompt")
            d=w.get("dflash2") or {}
            t=row["timing"]
            fresh.append(dict(group="supplement",run=key,arm=arm,task=row["task"],category=row["category"],
                              input_sha256=row["input_sha256"],tokens_sha256=w.get("tokens_sha256"),
                              lang=row["language"],sample=False,errors=" | ".join(row["errors"]),
                              prompt=w["prompt"],delivered=row["delivered"],cached=w["cached"],
                              correct=row["correct"],finish=row["finish"],proposed=d.get("proposed"),
                              accepted=d.get("accepted"),rounds=d.get("rounds"),draft_s=d.get("draft_s"),
                              verify_s=d.get("verify_s"),prefill_tps=row["reported"].get("prefill_tps"),
                              **{x:t.get(x) for x in ("decode_tps","wall_s","ttft_s","p50_ms","p95_ms","p99_ms")}))
    write(folder/"extra-observations.csv",fresh)
    out=[]
    for name,category,n in (("quality","retrieval",24),("archive","archive",32)):
        original=[r for r in records(root,name,{}) if r["category"]==category and not r["sample"]]
        extra=[r for r in fresh if r["category"]==category]
        if len(paired(populations(extra)))!=n:
            raise ValueError("incomplete additional pairs")
        for tag,subset in (("initial",original),("extra",extra),("combined",original+extra)):
            pairs=paired(populations(subset))
            group=category+"-greedy-"+tag
            acceptance_rate(pairs,group,limits,out)
            a,b=[100*sum(p[j]["correct"] for p in pairs)/len(pairs) for j in (0,1)]
            if name=="archive":
                measure(out,group,"long_exact",a,b,b,"%",limits["long_exact_pct"],len(pairs),True,
                        len(pairs)>=limits["minimum_long"])
            else:
                measure(out,group,"accuracy_drop",a,b,a-b,"pp",limits["task_drop_pp"],len(pairs),
                        enough=len(pairs)>=limits["minimum_each_task_each_mode"])
            exact=sum(bool(a["tokens_sha256"]) and a["tokens_sha256"]==b["tokens_sha256"]
                      and a["finish"]==b["finish"]=="stop" for a,b in pairs)
            match=100*exact/len(pairs)
            measure(out,group,"greedy_exact",100,match,match,"%",limits["greedy_exact_pct"],len(pairs),True,
                    len(pairs)>=limits["minimum_greedy_pairs"],detail=f"{exact} / {len(pairs)}")
    write(folder/"extra-decisions.csv",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=("prepare","run","score"))
    args=p.parse_args()
    root=args.root.resolve()
    folder=root/"supplement"
    plan=check_files(root)
    if args.stage=="prepare":
        return generate(root,folder,plan)
    if args.stage=="score":
        return evaluate(root,folder)
    warm=list(read_lines(root/"data"/"warm.jsonl"))
    for key,arm,items in batches(folder):
        check_files(root)
        out=folder/key
        out.mkdir()
        ev=threading.Event()
        mon=threading.Thread(target=monitor,args=(ev,Path(plan["telemetry"]),out),daemon=True)
        mon.start()
        try:
            session(root,out,plan,arm,warm+items)
        except Exception:
            (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
            raise
        finally:
            ev.set()
            mon.join(5)


if __name__=="__main__":
    main()

"""Compare a shared FP16 control with each fixed scope, preserving the block order."""
import argparse
from pathlib import Path

from shared_results import capture_counts, load, matched, record, summarize, write


def aggregate(folder):
    seen=set()
    for path in sorted(folder.glob("layers-*.json")):
        if not path.stem[7:].isdecimal():
            continue
        for job in load(path):
            if job["label"] in seen:
                raise ValueError("duplicate launch")
            seen.add(job["label"])
            root=folder/job["label"]
            if not (folder/(job["label"]+"-done.txt")).exists():
                continue
            if not (root/"live"/"worker.log").exists():
                yield dict(run=job["label"],variant=job["variant"],task="session",status="failed startup")
                continue
            for row in record(root,job,"speed"):
                yield dict(row,variant=job["variant"])


def contrasts(rows):
    for variant in ("full","iq3s","tail","last"):
        if not any(r["variant"]==variant for r in rows):
            continue
        group=[r for r in rows if r["variant"] in ("fp",variant)]
        for r in matched(group):
            yield dict(r,variant=variant)


def export(folder):
    rows=list(aggregate(folder))
    pairs=list(contrasts(rows))
    out=folder/"results"
    out.mkdir(exist_ok=True)
    stats=[]
    for v in ("full","iq3s","tail","last"):
        g=[r for r in pairs if r["variant"]==v]
        stats.extend(dict(s,variant=v) for s in summarize(g))
        if not g:
            continue
        print(v,[(r["task"],r["valid"],r["same_ids"],round(r.get("pct_median",0),2),r["sign"])
                 for r in stats if r["metric"]=="prefill_tps" and r["variant"]==v])
        for r in g:
            if r["status"]!="recorded":
                print(v,r["task"],r["pair"],r["status"])
    for tag,items in (("runs",rows),("pairs",pairs),("summary",stats)):
        write(out/("layers-"+tag+".csv"),items)
    write(out/"layers-dispatch.csv",[r for f in sorted(folder.glob("drift-*")) if f.is_dir()
                                     for r in capture_counts(f)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    export(p.parse_args().folder)

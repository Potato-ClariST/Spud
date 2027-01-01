"""Account for elapsed harness, build, and nested worker times without adding overlapping totals."""
import re
from pathlib import Path
import sys
from summarize import load, write


def total(root,out):
    costs=[]
    for path in sorted([*root.glob("*/plan.json"),*root.glob("*/manifest.json")]):
        p=load(path)
        if "start" not in p or not p.get("end"):
            continue
        name=path.parent.name
        stage="scan" if path.stem=="manifest" else (
            "gate" if name.startswith("gate-") else
            "holdout" if name.startswith("long-") else
            "rust" if name.startswith("rust-") else
            "restart" if p.get("suite")=="restart" else "development")
        ready=[load(f)["ready_s"] for f in path.parent.glob("*/startup.json")]
        if stage=="scan":
            ready=[obs["health"]["load_s"] for obs in load(path.parent/"observations.json")]
        costs.append(dict(stage=stage,run=name,elapsed_s=p["end"]-p["start"],
                          workers_or_loads=len(ready) or None,within_elapsed_ready_or_load_s=sum(ready) if ready else None))
    for f in sorted(root.glob("*.log")):
        t=f.read_text(encoding="utf8",errors="replace")
        val=re.search(r"Finished .+? profile .*? in (?:(\d+)m )?([0-9.]+)s",t)
        test=re.search(r"test result: .+?finished in ([0-9.]+)s",t)
        if not (test or val) or f.name.startswith("build-"):
            continue
        sec=float(test[1]) if test else 60*int(val[1] or 0)+float(val[2])
        costs.append(dict(stage="test" if test else "cargo",run=f.stem,elapsed_s=sec,
                          workers_or_loads=None,within_elapsed_ready_or_load_s=None))
    write(out,costs)


if __name__=="__main__":
    total(*map(Path,sys.argv[1:]))

"""Report matched host/event pairs without pooling repeated controls."""
import csv
import json
from pathlib import Path
import sys

from stats import summarize, save

EXPERIMENTS = {"check":"prior", "fp-d":"stream", "pipe-b":"stream",
               "pair-b":"compact", "issue-c":"linked"}


def component(path, baseline):
    plan = json.loads((path/"plan.json").read_bytes())
    if not plan.get("ok", plan.get("completed")):
        raise ValueError(path)
    pairs = {}
    with (path/"times.csv").open() as file:
        for row in csv.DictReader(file):
            key = (row.get("case", row.get("role","pair")), row.get("t","1"),
                   row.get("misses","0"), row.get("stage", row.get("cost","full")),
                   row.get("variant",row.get("mode")))
            side = row.get("side",row.get("arm"))
            sample = pairs.setdefault(key, {}).setdefault(row["pair"], {})
            if side in sample:
                raise ValueError("duplicated measurement")
            sample[side] = row
    for key, data in pairs.items():
        role, t, misses, stage, variant = key
        if len(data) != 4 or any(set(pair) != {baseline,variant} for pair in data.values()):
            raise ValueError((path,key,len(data)))
        result = dict(source=path.name, role=role, tokens=t, misses=misses, cost=stage,
                      control=baseline, candidate=variant, pairs=len(data))
        for clock in ("host_us","event_us"):
            a = [float(pair[baseline][clock]) for pair in data.values()]
            b = [float(pair[variant][clock]) for pair in data.values()]
            summarize(result,clock+"_a",a)
            summarize(result,clock+"_b",b)
            summarize(result,clock+"_diff",[y-x for x,y in zip(a,b)])
            summarize(result,clock+"_speedup_pct",[100*(x/y-1) for x,y in zip(a,b)])
        yield result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save(Path(sys.argv[2]),[item for k,v in EXPERIMENTS.items() for item in component(folder/k,v)])

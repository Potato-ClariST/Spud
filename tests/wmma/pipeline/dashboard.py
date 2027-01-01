"""Generate a single, offline HTML view of paired data already published by publish.py."""
import csv
import json
from pathlib import Path
import sys


def collect(directory, stage):
    source = "all" if stage=="sensitivity" else stage
    def read(suffix):
        with (directory/(source+"-"+suffix+".csv")).open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                if stage=="sensitivity" and int(row["pair"])<=2:
                    continue
                yield row
    data=[]
    runs={(r["variant"],r["task"],r["pair"]):r for r in read("runs") if r["task"]!="warm"}
    for p in read("pairs"):
        arm,task,i=p["variant"],p["task"],p["pair"]
        a,b=(runs[v,task,i] for v in ("A",arm))
        if a["input_sha256"]!=b["input_sha256"]:
            raise ValueError("input drift")
        item=dict(arm=arm, task=task, block=int(i), order=p["order"].replace("B",arm),
                  prompt=int(a["prompt"]), valid=p["status"]=="recorded", same=p["same_ids"]=="True")
        for k in ("prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms",
                  "prefill_ple_wait_s","delivered","acceptance","verify_s","draft_s"):
            item[k]=[float(row[k]) if row.get(k) not in (None,"N/A","") else None for row in (a,b)]
        data.append(item)
    return data


def make(root):
    data={stage:collect(root,stage) for stage in ("check","sensitivity","all","q4")
          if (root/(stage+"-summary.csv")).is_file()}
    if not data:
        raise ValueError("publish a completed comparison first")
    source=Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    target=root/"index.html"
    target.write_text(source.replace("/*DATA*/{}",json.dumps(data,ensure_ascii=False,separators=(",",":"),
                                                           allow_nan=False).replace("<",r"\u003c")),encoding="utf8")
    print({k:len(v) for k,v in data.items()})


if __name__=="__main__":
    make(Path(sys.argv[1]))

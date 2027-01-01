"""Check alternating cold/primed verification windows against serial results."""
import json
from pathlib import Path
import statistics as st
import sys
from summarize import write


def export(log, out):
    data=[]
    for line in log.read_text(encoding="utf8").splitlines():
        if "cache_window {" not in line:
            continue
        record=json.loads(line.split("cache_window ",1)[1])
        kernels=record.pop("us")
        for op in ("gu","down"):
            times=[(k,v) for k,v in kernels if ("_"+op+"_") in k]
            if len(times)!=1:
                raise ValueError(kernels)
            name,us=times[0]
            if name.startswith("verify_")!=(record["fast"] and record["gate" if op=="gu" else op]=="Q5_K"
                        or record["fast"] and record["gate" if op=="gu" else op]=="Q6_K"):
                raise ValueError((name,record))
            data.append(dict(**record,op=op,name=name,us=us))
    write(out/"windows.csv",data)
    groups={}
    for row in data:
        key=tuple(row[k] for k in ("gate","down","width","warm","op"))
        pair=groups.setdefault(key,{}).setdefault(row["pair"],{})
        if row["fast"] in pair:
            raise ValueError("duplicate")
        pair[row["fast"]]=row["us"]
    summary=[]
    for key,values in groups.items():
        a,b=([v[mode] for v in values.values()] for mode in [False,True])
        changes=[100*(y/x-1) for x,y in zip(a,b)]
        med=st.median(changes)
        summary.append(dict(zip(("gate","down","width","warm","op"),key),
            pairs=len(a),base_us=st.median(a),trial_us=st.median(b),
            median_pct=med,min_pct=min(changes),max_pct=max(changes),
            mad_pct=st.median(abs(x-med) for x in changes)))
    if len(summary)!=24 or any(v["pairs"]!=8 for v in summary):
        raise ValueError("incomplete")
    write(out/"window-summary.csv",summary)


if __name__=="__main__":
    export(*map(Path,sys.argv[1:]))

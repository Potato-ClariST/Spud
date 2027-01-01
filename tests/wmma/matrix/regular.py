"""Compare ordinary HIP against the previous build and the common part of trial coverage."""
import csv
import hashlib
from pathlib import Path
import re
import sys

from stats import save


def validate(old,new,log,output):
    hashes=[]
    for name in ("gqa16","kernels","quants","mmq","vision"):
        def sha(root):
            return hashlib.sha256((root/(name+".hsaco")).read_bytes()).hexdigest()
        hashes.append(dict(module=name,prior=sha(old),current=sha(new)))
    save(output/"regular_modules.csv",hashes)
    if any(a["prior"]!=a["current"] for a in hashes):
        raise ValueError("changed ordinary HIP code, inspect before reusing results")
    text=log.read_text(encoding="utf8")
    if "test result: ok." not in text:
        raise ValueError("incomplete GPU run")
    reference={r["encoding"]:r for r in csv.DictReader((output/"coverage-K.csv").open())}
    seen={}
    for name,dense,dec,pp in re.findall(r"^(\w+) dense=(\S+) decode=(\S+) prompt=(\S+)$",text,re.M):
        tiers=dict(re.findall(rf"^{name} rows=(\d+) relative=(\S+)$",text,re.M))
        [(rel,worst)]=re.findall(rf"^{name} relative=(\S+) worst=(\S+)$",text,re.M)
        result=dict(encoding=name,dense_t1=tiers["1"],dense_t9=tiers["9"],
                    dense_half_relative=rel,dense_half_worst=worst,
                    qwen_dense=dense,qwen_decode=dec,qwen_prompt=pp)
        if name in seen or any(reference[name][k]!=v for k,v in result.items()):
            raise ValueError("inconsistent common operator check "+name)
        # Full Nano tier replay is built only for matrix-trial.
        seen[name]=dict(result,nano="N/A")
    if len(seen)!=25 or set(reference)-set(seen)!={"Q1_0","Q2_0","TQ1_0","TQ2_0"}:
        raise ValueError("unexpected production format list")
    save(output/"coverage-hipK.csv",list(seen.values()))


if __name__=="__main__":
    validate(*map(Path,sys.argv[1:]))

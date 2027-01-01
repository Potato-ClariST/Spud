"""Reconstruct each source tensor's logical byte stream from the engine's trunk views."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from bench import reader
from refresh import gguf, QUANTS
from report import load, write
from weights import checked, scan


PARTS={
    "attn_qkv_gate":("attn_qkv","attn_gate"),
    "ssm_beta_alpha":("ssm_beta","ssm_alpha"),
    "hc_attn_down_inject":("hc_attn_down","hc_attn_inject"),
    "hc_ffn_down_inject":("hc_ffn_down","hc_ffn_inject"),
}


def match(key,source,records,asset,sizes):
    path=Path(asset["path"])
    checked(path,asset["size"],asset["modified_ns"])
    seen=set()
    counts=Counter()
    result=[]
    with path.open("rb") as f:
        for name,(fmt,shape,digest) in source.items():
            if name.startswith("blk.40."):
                counts["mtp"]+=1
                continue
            if name in records:
                if (fmt,list(shape),digest)!=(records[name][0],list(records[name][1]),records[name][2]):
                    raise ValueError(f"direct mismatch {key} {name}")
                counts["direct"]+=1
                seen.add(name)
                continue
            if len(shape)!=2 or not name.endswith(".weight"):
                raise ValueError(f"unsupported split {name}")
            parent,role=name[:-7].rsplit(".",1)
            components=[parent+"."+r+".weight" for r in PARTS[role]]
            total=0
            h=sha256()
            for part in components:
                typ,dim,at=asset["tensors"][part]
                if part in seen or typ!=fmt or len(dim)!=2 or dim[0]!=shape[0]:
                    raise ValueError(f"bad split {part}")
                seen.add(part)
                block,width=sizes[typ]
                if math.prod(dim)%block:
                    raise ValueError("partial block")
                n=math.prod(dim)//block*width
                total+=dim[1]
                f.seek(asset["data_start"]+at)
                while n:
                    data=f.read(min(n,8<<20))
                    if not data:
                        raise EOFError(part)
                    h.update(data)
                    n-=len(data)
            if total!=shape[1] or h.hexdigest()!=digest:
                raise ValueError(f"split changed original bytes {key} {name}")
            counts["split"]+=1
            result.append(dict(model=key,source=name,parts=" + ".join(components),fmt=fmt,cols=shape[0],
                               rows=shape[1],sha256=digest))
    checked(path,asset["size"],asset["modified_ns"])
    if seen!=set(records):
        raise ValueError(f"unaccounted tensors {key}")
    print(key,dict(counts),"total trunk",len(seen),flush=True)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("gguf_py",type=Path)
    ap.add_argument("--new",type=Path)
    args=ap.parse_args()
    root=args.root
    sizes={typ.name:size for typ,size in reader(args.gguf_py).GGML_QUANT_SIZES.items()}
    out=[]
    if args.new is None:
        assets=load(root/"assets.json")
        digests=load(root/"tensor-digests.json")
        for key in ("gs","iq4","q4"):
            out.extend(match(key,digests[key],digests[key+"-trunk"],assets[key+"-trunk"],sizes))
        write(root/"split-check.csv",out)
    else:
        sys.path.insert(0,str(root/"strata-v0.2.44"/"control"/"tools"))
        from gguf_reader import GGUFFile
        folder=root/"unsloth"
        assets=load(folder/"assets.json")
        summary=[]
        for key,q in QUANTS.items():
            model=assets[key]
            src=Path(model["path"])
            checked(src,model["size"],model["modified_ns"])
            original,records=scan(src,model,sizes)
            checked(src,model["size"],model["modified_ns"])
            if original!=model["sha256"]:
                raise ValueError(f"model changed {key}")
            file=args.new/q/"trunk.gguf"
            asset=gguf(file,GGUFFile)
            hashed,views=scan(file,asset,sizes)
            out.extend(match(key,records,views,asset,sizes))
            summary.append(dict(model=key,original_sha256=original,trunk_sha256=hashed,
                                source=len(records),trunk=len(views),trunk_bytes=file.stat().st_size))
            (folder/(key+"-digests.json")).write_text(json.dumps({"source":records,"trunk":views}),encoding="utf8")
        write(folder/"v35-split-check.csv",out)
        write(folder/"v35-trunk.csv",summary)


if __name__=="__main__":
    main()

"""Vary K traversal only. Scale and accumulation order stay fixed. Standalone HIP module."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

from bench import KINDS, SHAPES, SIZES, error, metadata, read, reader
from code_bench import activation_sample, check_split, time_block, weight_sample
from device import Device, N, P
from report import load, write

FORMATS = dict(KINDS, Q5_K=5, Q6_K=6, IQ2_XS=21, IQ1_M=23)
EXTRA = (("iq4", "blk.0.attn_qkv_gate.weight"), ("gs", "output.weight"),
         ("gs", "blk.0.ssm_out.weight"), ("gs", "blk.5.ffn_gate_exps.weight"),
         ("gs", "blk.1.ffn_gate_exps.weight"), ("nano","blk.1.attn_k.weight"),
         ("nano","blk.2.attn_q.weight"))
WIDTHS = (32,64,128,256)


def inspect(folder):
    code = (folder/"codes.isa").read_text()
    rows = []
    for name,m in metadata((folder/"codes.notes").read_text()).items():
        if not name.startswith(("panel_", "window_")):
            continue
        body = code.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        iv = body.count("v_wmma_i32_16x16x16_iu8")
        fv = body.count("v_wmma_f32_16x16x16_fp8_fp8")
        if name.startswith("panel_"):
            _, arm, q, step = name.split("_")
            single = int(q) in (4,5,12,23)
            ops = (int(step)//16) * (1 if arm == "i8" else 2 if single else 3)
            if (iv,fv) != ((ops,0) if arm == "i8" else (0,ops)) or m["wavefront_size"] != 32:
                raise ValueError(f"inspect unroll {name} {iv} {fv}")
        rows.append(dict(kernel=name, wmma_i8=iv, wmma_e4=fv, wave=m["wavefront_size"],
                         vgpr=m["vgpr_count"], sgpr=m["sgpr_count"], private=m["private_segment_fixed_size"],
                         lds=m["group_segment_fixed_size"], spills=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                         load_instructions=len(re.findall(r"(?:global|flat|buffer)_load",body)),
                         scratch_ops=len(re.findall(r"scratch_(?:load|store)",body))))
    if sum(x["kernel"].startswith("panel_") for x in rows) != len(FORMATS)*len(WIDTHS)*2:
        raise ValueError("missing panel specialization")
    write(folder/"panels-isa.csv",rows)
    print("panels",sum(x["kernel"].startswith("panel_") for x in rows),"spills",
          [x["kernel"] for x in rows if x["spills"]],flush=True)
    return {x["kernel"]:x for x in rows}


def shapes(assets):
    # Prioritize the new, separately pinned assets. One representative of
    # each encoding and projection role, selected without looking at timings.
    for key in ("v35-q4","v35-iq3s"):
        if key not in assets:
            continue
        seen = set()
        for name,(fmt,shape,offset) in assets[key]["tensors"].items():
            if (fmt not in FORMATS or len(shape)<2 or shape[0]%256 or shape[1]%64 or
                    name.startswith("blk.40.") or shape[0] < 512):
                continue
            role = next((x for x in ("ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                                    "attn_qkv_gate.weight", "ssm_out.weight", "attn_output.weight")
                         if name.endswith("."+x)), "head" if name=="output.weight" else None)
            if role and (fmt,role) not in seen:
                seen.add((fmt,role))
                yield key,name
    yield from EXTRA
    yield from SHAPES


def run_shape(gpu, weights, decoded, reference, spec, info, t, reverse):
    fmt,k,r = spec["fmt"],spec["k"],spec["r"]
    q = FORMATS[fmt]
    head = spec["tensor"] == "output.weight" and fmt=="Q6_K" and k==2048 and r==248320
    attn = fmt=="Q5_K" and k==2048 and r in (4096,12288)
    x = np.random.default_rng(7799+t).standard_normal((t,k),dtype="f4")
    w,src = gpu.upload(weights),gpu.upload(x)
    packed,y = gpu.buf(36*t*k//32),gpu.buf(4*t*r)
    if head:
        pack = gpu.kernel("pack_reference",((t*k+2047)//2048,1),256,src,packed,k,k,0,0,1,P(),0,t)
    else:
        pack = gpu.kernel("pack_dot",(t*k//256,1),256,src,packed,k)
    pack_time = time_block(gpu,[pack])
    sample = min(t,16)
    ax, exact, _, _ = activation_sample(x[:sample],gpu.download(packed,(sample,k//32,36),np.uint8),head)
    oracle = exact @ decoded.T
    fp = x[:sample].astype("f8") @ reference.T
    controls = {}
    if t<=16 or (t<=128 and k*r<=4*1024**2):
        controls["mmvq"] = gpu.kernel(f"window_{q}",(r//4,(t+3)//4),128,w,packed,y,k,r,t)
    if (head or attn) and t in (3,4):
        kernel = "window_q6_head" if head else "window_q5_attn"
        controls["fixed"] = gpu.kernel(kernel,(r//4,1),128,w,packed,y,r,t)
    jobs = [(name,0,j) for name,j in controls.items()]
    for arm in ("i8","e4"):
        for step in WIDTHS:
            name=f"panel_{arm}_{q}_{step}"
            # Contain private-memory traffic from known spill cases in the short-row screen.
            if info[name]["spills"] and t>16:
                continue
            jobs.append((arm,step,gpu.kernel(name,(r//64,(t+15)//16),128,w,packed,y,k,r,t)))
    rows = []
    for mode,step,job in (reversed(jobs) if reverse else jobs):
        gpu.call("hipMemset",y,255,N(t*r*4))
        solo = time_block(gpu,[job])
        full = time_block(gpu,[pack,job])
        gpu.check()
        values = gpu.download(y,(t,r))
        bad = int(np.count_nonzero(~np.isfinite(values)))
        if bad:
            raise ValueError(f"nonfinite or unwritten {bad} {job.name}")
        y64 = values[:sample,:64]
        ref_error = error(y64,oracle)
        row = dict(spec,**ax,**info[job.name],mode=mode,k_step=step,t=t,
                   input_sha256=hashlib.sha256(x).hexdigest(),output_sha256=hashlib.sha256(values).hexdigest(),
                   packer=pack.name,pack=pack_time,solo=solo,full=full,blocks_per_cu=job.blocks_per_cu,
                   checked_outputs=values.size,checked=ref_error["checked"],nonfinite=bad,
                   scratch_bytes=36*t*k//32,logical_gb_s=(weights.nbytes+4*t*(k+r))/(1000*full["host_us"]),
                   max_abs_q8=ref_error["max_abs"],rel_l2_q8=ref_error["rel_l2"],cosine_q8=ref_error["cosine"],
                   rel_l2_original=error(y64,fp)["rel_l2"],q8_only_l2=error(oracle,fp)["rel_l2"])
        rows.append(row)
    gpu.clear()
    base=next(x for x in rows if x["mode"]=="i8" and x["k_step"]==32)
    for x in rows:
        x["same_as_i8_32"]=x["output_sha256"]==base["output_sha256"]
    return rows


def index(path):
    out={}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            key=tuple(row[k] for k in ("model","tensor","t","mode","k_step"))
            if key in out:
                raise ValueError("duplicate panel measurement")
            out[key]=row
    return out


def summarize(folder,names):
    arms=[index(folder/(name+".jsonl")) for name in names]
    if not arms[0] or any(a.keys()!=arms[0].keys() for a in arms):
        raise ValueError("missing or unmatched observations")
    results=[]
    for key,first in arms[0].items():
        group=key[:3]
        runs=[a[key] for a in arms]
        for a in runs:
            if any(first[k]!=a[k] for k in ("input_sha256","weight_sha256","output_sha256","packer","kernel")):
                raise ValueError(f"drift in {key}")
        out={k:v for k,v in first.items() if k not in ("pack","solo","full","logical_gb_s")}
        out["logical_gb_s"]=statistics.median(row["logical_gb_s"] for row in runs)
        out["measurements"]=len(arms)
        for test in ("solo","full"):
            times=[a[test]["host_us"] for a in runs]
            out[test+"_us"]=statistics.median(times)
            out[test+"_trials_us"]=json.dumps(times)
            for mode,step,code in [("mmvq",0,"mv"),("fixed",0,"fixed"),("i8",32,"i8_32"),
                                   (first["mode"],32,"own_32")]:
                ref=group+(mode,step)
                if ref not in arms[0]:
                    continue
                ratio=[a[ref][test]["host_us"]/t for a,t in zip(arms,times)]
                out[test+"_vs_"+code]=statistics.median(ratio)
                out[test+"_min_vs_"+code]=min(ratio)
                out[test+"_max_vs_"+code]=max(ratio)
        results.append(out)
    write(folder/"panels.csv",results)
    for mode in ("i8","e4","mmvq","fixed"):
        rows=[a for a in results if a["mode"]==mode]
        if rows:
            print(mode,len(rows),"changed vs i8_32",sum(not x["same_as_i8_32"] for x in rows),
                  "max L2",max(x["rel_l2_q8"] for x in rows))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--name")
    ap.add_argument("--gguf-py",type=Path)
    ap.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    ap.add_argument("--reverse",action="store_true")
    ap.add_argument("--summary",nargs="+")
    ap.add_argument("--isa-only",action="store_true")
    ap.add_argument("--list",action="store_true")
    ap.add_argument("--include",nargs="+",type=int)
    args=ap.parse_args()
    folder=args.folder
    if args.summary:
        return summarize(folder,args.summary)
    check_split()
    info=inspect(folder)
    if args.isa_only:
        return
    assets=load(folder.parent/"assets.json")
    extra=folder.parent/"unsloth"/"assets.json"
    if extra.exists():
        assets.update(load(extra))
    cases=list(enumerate(shapes(assets)))
    if args.include:
        cases=[c for c in cases if c[0] in args.include]
    if args.list:
        for i,(key,name) in cases:
            print(i,key,name,assets[key]["tensors"][name][:2])
        return
    oracle=reader(args.gguf_py)
    gpu=Device(folder/"codes.co")
    try:
        with (folder/(args.name+".jsonl")).open("x",encoding="utf8") as out:
            for i,(key,tensor) in (reversed(cases) if args.reverse else cases):
                fmt,r,k,raw,ref=read(assets[key],tensor,oracle)
                print(i,key,tensor,fmt,r,k,flush=True)
                a,decoded,_,_=weight_sample(gpu,i,FORMATS[fmt],raw,ref)
                spec=dict(shape=i,model=key,tensor=tensor,fmt=fmt,r=r,k=k,**a,
                          weight_sha256=hashlib.sha256(raw).hexdigest())
                for t in (reversed(args.sizes) if args.reverse else args.sizes):
                    if t<1 or t>2048:
                        raise ValueError("unsupported token count")
                    if tensor=="output.weight" and t>16:
                        continue
                    for row in run_shape(gpu,raw,decoded,ref,spec,info,t,args.reverse):
                        print(json.dumps(row,allow_nan=False),file=out,flush=True)
    finally:
        gpu.close()


if __name__=="__main__":
    main()

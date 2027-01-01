"""Isolated Wave32 INT8 register/LDS reuse and matching whole-matrix FP16 controls."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from bench import metadata, read, reader, error
from code_bench import activation_sample, time_block, weight_sample
from device import Device, N
from panels import FORMATS, shapes, index
from report import load, write


def isa(folder):
    code=(folder/"reuse.isa").read_text()
    out={}
    for name,m in metadata((folder/"reuse.notes").read_text()).items():
        if not name.startswith(("reuse_", "p16_")):
            continue
        body=code.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        n=body.count("v_wmma_i32_16x16x16_iu8")
        f=body.count("v_wmma_f32_16x16x16_f16")
        if name.startswith(("reuse_ref_", "reuse_r2_", "reuse_r4_", "reuse_lds_")):
            expected=dict(ref=2,r2=4,r4=8,lds=8)[name.split("_")[1]]
            if n!=expected or f or m["wavefront_size"]!=32:
                raise ValueError(f"review ISA for {name} ({n}, {f})")
        elif name.startswith(("reuse_half_","p16_q","p16_iq")) and (not f or n):
            raise ValueError(f"missing FP16 for {name}")
        out[name]=dict(kernel=name,wmma_i8=n,wmma_half=f,wave=m["wavefront_size"],vgpr=m["vgpr_count"],
                       sgpr=m["sgpr_count"],lds=m["group_segment_fixed_size"],
                       private=m["private_segment_fixed_size"],
                       spill=m["vgpr_spill_count"]+m["sgpr_spill_count"])
    if sum(k.startswith("reuse_") and not k.startswith("reuse_half_") for k in out)!=4*len(FORMATS):
        raise ValueError("missing variants")
    write(folder/"reuse-isa.csv",list(out.values()))
    print("spills", [k for k,v in out.items() if v["spill"]],flush=True)
    return out


def half_route(q,k,t):
    if q==3 and 0<t%512<=256:
        return "p16_q8_4",128,256
    name={3:"q8",4:"q4",5:"q5",6:"q6",7:"iq4"}.get(q)
    if name and t%512==0 and k>=1024:
        return f"p16_{name}_full",256,512
    if name and q!=7:
        return "p16_"+name,256,512
    return "reuse_half_"+str(q),256,512


def measure(gpu,info,meta,raw,decoded,original,t,rev):
    k,r,q=meta["k"],meta["r"],FORMATS[meta["fmt"]]
    x=np.random.default_rng(7799+t).standard_normal((t,k),dtype="f4")
    src,w=gpu.upload(x),gpu.upload(raw)
    y,packed,half=gpu.buf(4*t*r),gpu.buf(36*t*k//32),gpu.buf(2*t*k)
    i_pack=gpu.kernel("pack_dot",(t*k//256,1),256,src,packed,k)
    h_pack=gpu.kernel("p16_pack",((t*k+2047)//2048,1),256,src,half,k,k,t)
    pack_times={j.name:time_block(gpu,[j]) for j in (i_pack,h_pack)}
    # Include the very last token when checking masked tiles.
    selected=np.unique(np.r_[0:min(t,16),t//2,t-1])
    chk,exact,_,_=activation_sample(x[selected],gpu.download(packed,(t,k//32,36),np.uint8)[selected])
    ref_i=exact@decoded.T
    ref_f=x[selected].astype("f8")@original.T
    name,threads,rows=half_route(q,k,t)
    jobs=[("half",h_pack,gpu.kernel(name,(r//64,(t+rows-1)//rows),threads,w,half,y,r,k,t,0))]
    for mode,threads,rows in (("ref",128,16),("r2",128,32),("r4",128,64),("lds",256,128)):
        name=f"reuse_{mode}_{q}"
        if info[name]["spill"] and t>128:
            continue
        jobs.append((mode,i_pack,gpu.kernel(name,(r//64,(t+rows-1)//rows),threads,w,packed,y,k,r,t)))
    result={}
    for mode,pack,job in (reversed(jobs) if rev else jobs):
        gpu.call("hipMemset",y,255,N(t*r*4))
        solo=time_block(gpu,[job])
        full=time_block(gpu,[pack,job])
        gpu.check()
        values=gpu.download(y,(t,r))
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite or missing {job.name} T={t}")
        check=values[selected,:64]
        acc=error(check,ref_f if mode=="half" else ref_i)
        result[mode]=dict(meta,**chk,**info[job.name],t=t,mode=mode,k_step=32 if mode!="half" else 0,
                          input_sha256=hashlib.sha256(x).hexdigest(),output_sha256=hashlib.sha256(values).hexdigest(),
                          pack=pack_times[pack.name],packer=pack.name,solo=solo,full=full,
                          scratch_bytes=(2*t*k if mode=="half" else 36*t*k//32),
                          logical_bytes=raw.nbytes+4*t*(k+r),blocks_per_cu=job.blocks_per_cu,
                          checked_outputs=values.size,checked=check.size,nonfinite=0,max_abs=acc["max_abs"],
                          rel_l2=acc["rel_l2"],rel_l2_orig=error(check,ref_f)["rel_l2"])
    gpu.clear()
    for item in result.values():
        item["same_as_ref"]=item["output_sha256"]==result["ref"]["output_sha256"]
    return result.values()


def summarize(folder,names):
    runs=[index(folder/(n+".jsonl")) for n in names]
    if not runs[0] or any(r.keys()!=runs[0].keys() for r in runs):
        raise ValueError("incomplete runs")
    out=[]
    for key,first in runs[0].items():
        group=key[:3]
        obs=[r[key] for r in runs]
        if any(row[k]!=first[k] for row in obs for k in ("kernel","input_sha256","weight_sha256","output_sha256")):
            raise ValueError("check drift "+str(key))
        summary={k:v for k,v in first.items() if k not in ("pack","solo","full")}
        for test in ("pack","solo","full"):
            t=[a[test]["host_us"] for a in obs]
            summary[test+"_us"]=statistics.median(t)
            summary[test+"_trials_us"]=json.dumps(t)
            for mode,step in (("ref",32),("half",0)):
                ratio=[r[group+(mode,step)][test]["host_us"]/u for r,u in zip(runs,t)]
                summary[test+"_vs_"+mode]=statistics.median(ratio)
                summary[test+"_min_vs_"+mode]=min(ratio)
                summary[test+"_max_vs_"+mode]=max(ratio)
        summary["logical_gb_s"]=summary["logical_bytes"]/(1000*summary["full_us"])
        out.append(summary)
    write(folder/"reuse.csv",out)
    for mode in ("ref","r2","r4","lds","half"):
        a=[x for x in out if x["mode"]==mode]
        print(mode,len(a),"different",sum(not x["same_as_ref"] for x in a),
              "max L2",max(x["rel_l2"] for x in a),"vs FP16",statistics.median(x["full_vs_half"] for x in a))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--gguf-py",type=Path)
    ap.add_argument("--name")
    ap.add_argument("--reverse",action="store_true")
    ap.add_argument("--isa-only",action="store_true")
    ap.add_argument("--summary",nargs="+")
    ap.add_argument("--include",type=int,nargs="+")
    ap.add_argument("--sizes",type=int,nargs="+",default=(16,128,512,2048,32,64,129))
    p=ap.parse_args()
    folder=p.folder
    if p.summary:
        return summarize(folder,p.summary)
    info=isa(folder)
    if p.isa_only:
        return
    assets=load(folder.parent/"assets.json")
    assets.update(load(folder.parent/"unsloth"/"assets.json"))
    cases=[(i,key,n) for i,(key,n) in enumerate(shapes(assets)) if n!="output.weight"
           and (not p.include or i in p.include)]
    oracle=reader(p.gguf_py)
    gpu=Device(folder/"reuse.co")
    try:
        with (folder/(p.name+".jsonl")).open("x",encoding="utf8") as f:
            for i,key,tensor in (reversed(cases) if p.reverse else cases):
                fmt,r,k,raw,original=read(assets[key],tensor,oracle)
                print(i,key,tensor,fmt,r,k,flush=True)
                st,decoded,_,_=weight_sample(gpu,i,FORMATS[fmt],raw,original)
                spec=dict(shape=i,model=key,tensor=tensor,fmt=fmt,r=r,k=k,**st,
                          weight_sha256=hashlib.sha256(raw).hexdigest())
                for t in (reversed(p.sizes) if p.reverse else p.sizes):
                    if t<1 or t>2048:
                        raise ValueError("unsupported token count")
                    for entry in measure(gpu,info,spec,raw,decoded,original,t,p.reverse):
                        print(json.dumps(entry,allow_nan=False),file=f,flush=True)
    finally:
        gpu.close()


if __name__=="__main__":
    main()

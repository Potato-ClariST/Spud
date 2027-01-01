"""Compare final INT8 packing and scheduling with corrected FP16 at fixed routing."""
import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import threading

import numpy as np

from fair import (FP, FORMATS, Linked, N, P, attach, bind, cases, check_isa, compare, digest_bytes,
                  load, matrices, metadata, monitor, parse, reader, sha, signatures, time_block, write)

CHALLENGERS=("iq_final","iq_alt","input_fast","input_alt","input_extra")


def paired(gpu,jobs,info,hashes,trace):
    times={k:[] for k in jobs}
    labels=list(jobs)
    for i in range(6):
        cut=i//2
        arms=labels[cut:]+labels[:cut]
        if i%2:
            arms.reverse()
        for pos,k in enumerate(arms):
            block=time_block(gpu,jobs[k])
            gpu.check()
            times[k].append(block["host_us"])
            print(json.dumps(dict(info,mode=k,round=i+1,position=pos,timing=block,output_sha256=hashes[k],
                                  kernels=[op.name for op in jobs[k]]),allow_nan=False),file=trace,flush=True)
    rows=[]
    for k,v in times.items():
        seq=jobs[k]
        row=dict(info,mode=k,us=median(v),trials_us=json.dumps(v),min_us=min(v),max_us=max(v),
                 output_sha256=hashes[k],launches=len(seq),kernel=seq[-1].name,blocks_per_cu=seq[-1].blocks_per_cu)
        for base in ["fp","fixed","iq_rows"]:
            for suffix,x in zip(("","_min","_max","_sd"),compare(v,times[base])):
                row["vs_"+base+suffix]=x
        rows.append(row)
    return rows


def extensions(gpu,path):
    h=sha(path)
    notes=path.with_suffix(".notes").read_text()
    asm=path.with_suffix(".isa").read_text()
    abi=signatures(notes)
    handle=P()
    gpu.call("hipModuleLoad",ct.byref(handle),os.fsencode(path))
    gpu.extra.append(handle)
    rows=[]
    for name,m in metadata(notes).items():
        if not name.startswith(tuple(s+"_" for s in CHALLENGERS)):
            continue
        body=asm.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        i8=body.count("v_wmma_i32_16x16x16_iu8")
        if not i8 or m["wavefront_size"]!=32 or body.count("v_wmma_f32_16x16x16_f16"):
            raise ValueError("review ISA "+name)
        r=dict(name=name,module_sha256=h,wave=m["wavefront_size"],vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],i8=i8,
               shuffle=body.count("ds_bpermute"),converts=body.count("v_cvt_f32_i32"),
               spill=m["sgpr_spill_count"]+m["vgpr_spill_count"],private=m["private_segment_fixed_size"],
               scratch=body.count("scratch_load")+body.count("scratch_store"),lds=m["group_segment_fixed_size"],
               loads=body.count("global_load"),waits=body.count("s_wait_loadcnt"))
        gpu.lookup[name]=(handle,abi[name],r)
        rows.append(r)
    if not all(f"{a}_{q}" in gpu.lookup for a in CHALLENGERS for q in (10,12)):
        raise ValueError("new kernels missing")
    return rows


def run(gpu,gguf,asset,path,layer,trace,split,ref,chosen):
    x,slabs,inv,header=parse(path)
    fmt,raw,_=matrices(gguf,asset,layer,inv,header)
    q=FORMATS[fmt]
    t=len(x)
    if q not in (10,12) or x.shape!=(t,2048) or sum(len(v[1]) for v in slabs)!=8*t:
        raise ValueError((q,x.shape))
    slabs=[(d,p,w) for d,p,w in slabs if len(d)]
    src=gpu.upload(x)
    half=gpu.buf(t*4096)
    compact=gpu.buf(t*2176)
    ordered_size=max(len(p)//16+len(d) for d,p,_ in slabs)*40960
    if ordered_size>t*8*1028*4 or compact.value%128:
        raise ValueError("capacity or alignment")
    order=gpu.buf(ordered_size)
    out=gpu.buf(8*t*1024)
    hp=gpu.kernel("p16_pack_pairs",(t,1),256,src,half,2048,2048,t)
    cp=gpu.kernel("iq3_pack_rows",(8,(t+15)//16),512,src,compact,2048,t)
    jobs={"fp":[hp],"fixed":[hp],"iq_rows":[cp]}
    for mode in CHALLENGERS:
        jobs[mode]=[cp]
    offset=0
    groups=[]
    for d,p,w in slabs:
        g,u=[gpu.upload(np.ascontiguousarray(r[inv[w]])) for r in raw]
        dt,pt=gpu.upload(d),gpu.upload(p)
        n=len(p)
        y=P(out.value+offset)
        offset+=n*1024
        grid=(8,len(d))
        groups.append((g,u,y,dt,pt,n,grid))
        gather=gpu.kernel("order_rows",(16,len(d)),128,compact,order,2048,t,dt,pt)
        for key,seq in jobs.items():
            if key in ("fp","fixed"):
                name=FP[q] if key=="fp" else "fp_"+chosen[fmt]["selected"]+"_"+str(q)
                seq.append(gpu.kernel(name,grid,128,g,u,half,y,2048,512,n,t,dt,pt))
            elif key.startswith("input_"):
                seq.append(gpu.kernel(f"{key}_{q}",grid,128,g,u,compact,y,2048,512,n,t,dt,pt))
            else:
                kind="iq_lut" if key=="iq_rows" else key
                seq.extend([gather,gpu.kernel(f"{kind}_{q}",grid,128,g,u,order,y,2048,512,n,dt,0)])
    if offset!=8*t*1024:
        raise ValueError("wrong number of outputs")
    source=sha(path)
    hashes={}
    for k,seq in jobs.items():
        gpu.call("hipMemset",out,255,N(offset))
        gpu.call("hipMemset",order,255,N(ordered_size))
        gpu.elapsed(seq)
        gpu.check()
        y=gpu.download(out,(8*t,512),np.float16)
        if not np.isfinite(y).all():
            raise ValueError(f"unwritten/non-finite {fmt} {k}")
        hashes[k]=digest_bytes(y)
        expected=ref[source][int(k not in ("fp","fixed"))]
        if hashes[k]!=expected:
            raise ValueError(f"output mismatch {path.name} {k}, {hashes[k]} vs {expected}")
    info=dict(fmt=fmt,t=t,layer=layer,split=split,slabs=len(slabs),capture_sha256=source,checked=y.size)
    rows=paired(gpu,jobs,dict(info,stage="complete"),hashes,trace)

    # Diagnostic only. The whole layer's preordered scratch does not exist in
    # the production scheduler. Allocate separate panels so every slab reads
    # its own input even when the reorder launches are left out of the clock.
    ordered={"iq_rows":"iq_lut","iq_alt":"iq_alt","iq_final":"iq_final"}
    ready={k:[] if k in ordered else v[1:] for k,v in jobs.items()}
    prep=[hp,cp]
    reserved=0
    for g,u,y,dt,pt,n,grid in groups:
        size=(n//16+grid[1])*40960
        reserved+=size
        panel=gpu.buf(size)
        prep.append(gpu.kernel("order_rows",(16,grid[1]),128,compact,panel,2048,t,dt,pt))
        for key,name in ordered.items():
            ready[key].append(gpu.kernel(f"{name}_{q}",grid,128,g,u,panel,y,2048,512,n,dt,0))
    gpu.elapsed(prep)
    gpu.check()
    for name,seq in ready.items():
        gpu.call("hipMemset",out,255,N(offset))
        gpu.elapsed(seq)
        gpu.check()
        if digest_bytes(gpu.download(out,(8*t,512),np.float16))!=hashes[name]:
            raise ValueError("prepacked mismatch "+name)
    info.update(stage="prepacked",all_order_buffers_bytes=reserved)
    rows.extend(paired(gpu,ready,info,hashes,trace))
    gpu.clear()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--module",required=True,type=Path)
    p.add_argument("--gguf-py",required=True,type=Path)
    a=p.parse_args()
    lab=a.root/"iqfix"
    choice=load(lab/"choice.json")
    out=lab/a.name
    out.mkdir()
    with (lab/"fair-linked/fair.csv").open(encoding="utf-8-sig") as f:
        expected={r["capture_sha256"]:(r["fp_sha256"],r["oracle_sha256"]) for r in csv.DictReader(f)}
    gguf=reader(a.gguf_py)
    asset=load(a.root/"unsloth"/"assets.json")["v35-iq3s"]
    gpu=Linked(check_isa(lab/"linked"))
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(a.root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        records=bind(lab/"linked/quants.hsaco",gpu)
        records.extend(attach(gpu,lab/"linked/quants.hsaco","iq_lut_"))
        records.extend(extensions(gpu,a.module))
        write(out/"isa.csv",records)
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            for path,layer,split in cases(a.root):
                rows=run(gpu,gguf,asset,path,layer,trace,split,expected,choice)
                results.extend(rows)
                print(split,path.stem,[(r["mode"],round(r["vs_fixed"],3)) for r in rows if r["stage"]=="complete"],flush=True)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        if results:
            write(out/"challenge.csv",results)


if __name__=="__main__":
    main()

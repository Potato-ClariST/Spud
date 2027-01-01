"""Compare active-tile FP16 and native INT8 using the same preloaded expert slabs."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median, stdev
import threading

import numpy as np

from batches import FP, FORMATS, Linked, N, P, check_isa, digest_bytes, matrices, metadata, panel_layout, parse, reader, signatures
from code_bench import time_block
from next_ops import attach
from replay import load, monitor, sha
from report import write

HALF=("fp","fp_skip","fp_lean","fp_lut","fp_fast")
INT=("iq_both","iq_lut","iq_sparse","iq_rows")
# Six paired blocks. Rotate both arms within blocks, reverse each odd block.
def blocks():
    for i in (0,1,2):
        seq=HALF[i:]+HALF[:i]+INT[i:]+INT[:i]
        yield seq
        yield seq[::-1]


def bind(path,gpu=None):
    notes=path.with_suffix(".notes").read_text()
    text=path.with_suffix(".isa").read_text()
    abi=signatures(notes)
    h=sha(path)
    rows=[]
    handle=P()
    if gpu:
        gpu.call("hipModuleLoad",ct.byref(handle),os.fsencode(path))
        gpu.extra.append(handle)
    wanted={f"{k}_{q}" for k in HALF[1:] for q in (10,12)}|{"pack_rows","order_rows","order_sparse"}
    for symbol,rec in metadata(notes).items():
        name="pack_rows" if symbol=="iq3_pack_rows" else symbol
        if name not in wanted:
            continue
        body=text.split("<"+symbol+">:",1)[1].split("\n\n",1)[0]
        fp=body.count("v_wmma_f32_16x16x16_f16")
        i8=body.count("v_wmma_i32_16x16x16_iu8")
        if i8 or bool(fp)!=name.startswith("fp_") or rec["wavefront_size"]!=32:
            raise ValueError(name)
        row=dict(name=symbol,module_sha256=h,wave=32,fp=fp,i8=i8,vgpr=rec["vgpr_count"],sgpr=rec["sgpr_count"],
                 lds=rec["group_segment_fixed_size"],private=rec["private_segment_fixed_size"],
                 spill=rec["vgpr_spill_count"]+rec["sgpr_spill_count"],scratch=body.count("scratch_load")+body.count("scratch_store"))
        if not name.startswith("fp_") and (row["private"] or row["spill"] or row["scratch"]):
            raise ValueError("packing scratch "+name)
        rows.append(row)
        if gpu:
            gpu.lookup[symbol]=(handle,abi[symbol],row)
    if {r["name"].removeprefix("iq3_") for r in rows}!=wanted:
        raise ValueError("missing kernels")
    return rows


def check_rows(data,panels,t):
    # Source in compact order vs the ordinary tile pack, including both lane halves.
    q=panels[:,:,:512].reshape(64,-1,2,16,16).transpose(1,3,0,2,4).reshape(-1,2048)
    scales=panels[:,:,512:576].copy().view("<f4").transpose(1,2,0).reshape(-1,64)
    if (data.shape!=(t,2176) or not np.array_equal(q[:t],data[:,:2048]) or
        not np.array_equal(scales[:t],data[:,2048:].copy().view("<f2").astype("f4"))):
        raise ValueError("raw Q8 or scale changed")


def check_order(dst,panels,slots):
    used=slots[:,0]>=0
    if not (dst[~used]==165).all() or not (dst[:,:,576:]==165).all():
        raise ValueError("gap or sum touched")
    ids=slots[used].reshape(-1)
    # Compare both lane halves and the exact stored step. Limit temporary copies.
    for j in range(64):
        src=panels[j]
        q=src[:,:512].reshape(-1,2,16,16).transpose(0,2,1,3).reshape(-1,2,16)
        ref=q[ids].reshape(-1,16,2,16).transpose(0,2,1,3).reshape(-1,512)
        d=src[:,512:576].reshape(-1,4)[ids].reshape(-1,64)
        if not (np.array_equal(dst[used,j,:512],ref) and np.array_equal(dst[used,j,512:576],d)):
            raise ValueError(f"order mismatch at group {j}")


def compare(v,a):
    x=[i/j for i,j in zip(a,v,strict=True)]
    return median(x),min(x),max(x),stdev(x)


def run(gpu,gguf,asset,path,layer,trace,split,previous):
    x,slabs,inv,header=parse(path)
    fmt,raw,_=matrices(gguf,asset,layer,inv,header)
    code=FORMATS[fmt]
    t=len(x)
    if code not in (10,12) or x.shape!=(t,2048) or sum(len(v[1]) for v in slabs)!=8*t:
        raise ValueError((code,x.shape))
    slabs=[(d,p,w) for d,p,w in slabs if len(d)]
    active=sum(int(((d[:,2]+15)//16).sum()) for d,_,_ in slabs)
    nominal=4*sum(len(d) for d,_,_ in slabs)
    src=gpu.upload(x)
    half=gpu.buf(t*4096)
    panel=gpu.buf(((t+15)//16)*40960)
    compact=gpu.buf(t*2176)
    ordered_size=max(len(p)//16+len(d) for d,p,_ in slabs)*40960
    if ordered_size>t*8*1028*4 or compact.value%128:
        raise ValueError("capacity or alignment")
    order=gpu.buf(ordered_size)
    out=gpu.buf(8*t*1024)
    hp=gpu.kernel("p16_pack_pairs",(t,1),256,src,half,2048,2048,t)
    tp=gpu.kernel("tile_pack_vec",(8,(t+15)//16),512,src,panel,2048,t)
    cp=gpu.kernel("iq3_pack_rows" if "iq3_pack_rows" in gpu.lookup else "pack_rows",
                  (8,(t+15)//16),512,src,compact,2048,t)
    gpu.elapsed([tp,cp])
    gpu.check()
    panels=gpu.download(panel,(64,(t+15)//16,640),np.uint8)
    check_rows(gpu.download(compact,(t,2176),np.uint8),panels,t)
    jobs={name:[hp] for name in HALF}
    jobs.update(oracle=[tp],iq_both=[hp,tp],iq_lut=[tp],iq_sparse=[tp],iq_rows=[cp])
    offset=0
    for d,p,w in slabs:
        g,u=[gpu.upload(np.ascontiguousarray(r[inv[w]])) for r in raw]
        dt,pt=gpu.upload(d),gpu.upload(p)
        n=len(p)
        y=P(out.value+offset)
        offset+=n*1024
        grid=(8,len(d))
        for name in HALF:
            fn=FP[code] if name=="fp" else f"{name}_{code}"
            jobs[name].append(gpu.kernel(fn,grid,128,g,u,half,y,2048,512,n,t,dt,pt))
        jobs["oracle"].append(gpu.kernel(f"route_i8_{code}",grid,128,g,u,panel,y,2048,512,n,t,dt,pt))
        iq=gpu.kernel(f"iq_lut_{code}",grid,128,g,u,order,y,2048,512,n,dt,0)
        slots=panel_layout(d,p)
        for name,mode,arr in (("iq_lut","order_panels",panel),("iq_sparse","order_sparse",panel),
                              ("iq_rows","order_rows",compact)):
            gather=gpu.kernel(mode,(16,len(d)),128,arr,order,2048,t,dt,pt)
            if name!="iq_lut":
                gpu.call("hipMemset",order,165,N(ordered_size))
                gpu.elapsed([gather])
                gpu.check()
                check_order(gpu.download(order,(len(slots),64,640),np.uint8),panels,slots)
            else:
                jobs["iq_both"].extend([gather,iq])
            jobs[name].extend([gather,iq])
    assert offset==8*t*1024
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
        ref="fp" if k in HALF else "oracle"
        if hashes[k]!=hashes[ref]:
            raise ValueError(f"{k} does not match {ref}")
    input_sha=sha(path)
    if split=="repeat" and previous[input_sha]!=(hashes["fp"],hashes["oracle"]):
        raise ValueError("linked reference drift")
    del jobs["oracle"]
    fields=dict(fmt=fmt,t=t,layer=layer,split=split,slabs=len(slabs),capture_sha256=input_sha,
                checked=y.size,active_16=active,available_16=nominal,skip_fraction=1-active/nominal,
                packed_bytes=((t+15)//16)*40960,compact_bytes=t*2176,ordered_alloc_bytes=ordered_size,
                fp_sha256=hashes["fp"],oracle_sha256=hashes["oracle"])
    times={k:[] for k in jobs}
    for i,order_names in enumerate(blocks()):
        for pos,k in enumerate(order_names):
            seq=jobs[k]
            block=time_block(gpu,seq)
            gpu.check()
            times[k].append(block["host_us"])
            print(json.dumps(dict(fields,mode=k,round=i+1,position=pos,order="AB" if i%2==0 else "BA",
                                   output_sha256=hashes[k],timing=block,kernels=[op.name for op in seq]),
                             allow_nan=False),file=trace,flush=True)
    # Isolated stages are diagnostics. Never add their individually synchronized timings.
    stages={k:[] for k in ("pack_original","pack_compact","order_original","order_sparse","order_rows")}
    for i in range(4):
        for k in (reversed(stages) if i in (1,2) else stages):
            seq={"pack_original":[tp],"pack_compact":[cp],"order_original":jobs["iq_lut"][1::2],
                 "order_sparse":jobs["iq_sparse"][1::2],"order_rows":jobs["iq_rows"][1::2]}[k]
            block=time_block(gpu,seq)
            gpu.check()
            stages[k].append(block["host_us"])
            print(json.dumps(dict(fields,diagnostic=k,round=i+1,timing=block)),file=trace,flush=True)
    rows=[]
    for k,v in {**times,**stages}.items():
        row=dict(fields,mode=k,stage="complete" if k in times else "diagnostic",rounds=len(v),
                 trials_us=json.dumps(v),us=median(v),min_us=min(v),max_us=max(v),sd_us=stdev(v))
        if k in times:
            row.update(output_sha256=hashes[k],launches=len(jobs[k]),blocks_per_cu=jobs[k][-1].blocks_per_cu,
                       reorder_write_bytes=active*64*(576 if k in ("iq_sparse","iq_rows") else 640) if k in INT else 0)
            for base,a in times.items():
                for suffix,z in zip(("","_min","_max","_sd"),compare(v,a)):
                    row["vs_"+base+suffix]=z
        rows.append(row)
    gpu.clear()
    return rows


def cases(root):
    for folder,lengths,rep,extra in [
        ("capture-iq3s",[473,1435,3022,5129],[0,10],[4,37]),
        ("independent-iq3s",[2060,8192],[7,39],[2,14])
    ]:
        for t in lengths:
            for split,indices in (("repeat",rep),("fresh",extra)):
                for layer in indices:
                    yield root/"intpref"/folder/"capture"/f"prefill-{t}-{layer}.bin",layer,split


def main():
    import csv
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--name",required=True)
    ap.add_argument("--module",required=True,type=Path)
    ap.add_argument("--linked",action="store_true")
    ap.add_argument("--gguf-py",type=Path,required=True)
    args=ap.parse_args()
    work=args.root/("iqfix" if args.linked else "overlap")
    if args.linked and args.module.resolve()!=(work/"linked"/"quants.hsaco").resolve():
        raise ValueError("use linked device code")
    out=work/args.name
    out.mkdir()
    with (args.root/"overlap"/"check-linked"/"batches.csv").open(encoding="utf-8-sig") as f:
        previous={r["capture_sha256"]:(r["original_sha256"],r["oracle_sha256"]) for r in csv.DictReader(f)}
    gguf=reader(args.gguf_py)
    asset=load(args.root/"unsloth"/"assets.json")["v35-iq3s"]
    linked=check_isa(work/"linked")
    gpu=Linked(linked)
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(args.root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        report=bind(args.module,gpu)
        report.extend(attach(gpu,work/"linked"/"quants.hsaco","iq_lut_"))
        report.extend(gpu.lookup[k][2] for k in (FP[10],FP[12],"p16_pack_pairs","tile_pack_vec","order_panels"))
        write(out/"isa.csv",report)
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            for path,layer,split in cases(args.root):
                rows=run(gpu,gguf,asset,path,layer,trace,split,previous)
                results.extend(rows)
                print(split,path.stem,[(r["mode"],round(r["vs_fp"],3)) for r in rows if r["stage"]=="complete"],flush=True)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        if results:
            write(out/"fair.csv",results)


if __name__=="__main__":
    main()

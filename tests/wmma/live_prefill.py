"""Replay real activations and expert assignments using the linked HIP code objects."""
import argparse
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import threading

import numpy as np

from bench import error, metadata, reader
from code_bench import activation_sample, time_block
from device import P, N
from panels import FORMATS
from replay import load, sha, monitor
from report import write
from routed import RoutedDevice, get_weights, reference, signatures
from schedule import account, panel_layout, validate_panels, digest_bytes
from tiles import verify_pack

FP = {4:"p16_gate_up_q4",5:"p16_gate_up_q5",7:"p16_gate_up_iq4",
      10:"p16_gate_up_any_10",12:"p16_gate_up_any_12"}


def parse(path):
    lines=path.with_suffix(".txt").read_text().splitlines()
    t,pos,first,n,nt=map(int,lines[0].split())
    b=path.read_bytes()
    off=0
    def take(count,dtype):
        nonlocal off
        arr=np.frombuffer(b,dtype,count,off)
        off+=arr.nbytes
        return arr
    x=take(t*2048,"<f4").reshape(t,2048)
    ids=take(t*8,"<u4")
    desc=take(nt*3,"<u4").reshape(nt,3)
    header=take(2*128 if first else 0,"u1")
    slabs=[(desc,ids[:n],np.arange(first))]
    for entry in lines[1:]:
        start,rows,blocks,slots=entry.split(" ",3)
        start,rows,blocks=int(start),int(rows),int(blocks)
        if start!=sum(len(item[1]) for item in slabs):
            raise ValueError("unexpected slab offset")
        d=take(blocks*3,"<u4").reshape(blocks,3)
        slabs.append((d,ids[start:start+rows],first+np.array(json.loads(slots),dtype=int)))
    slots=take(256,"u1")
    if off!=len(b) or pos or not np.isfinite(x).all() or len(set(slots))!=256:
        raise ValueError(f"unexpected capture {path}")
    if sum(len(s[1]) for s in slabs)!=t*8 or np.any(np.bincount(ids>>8,minlength=t)!=8):
        raise ValueError("route count")
    if np.unique(ids).size!=len(ids):
        raise ValueError("repeated token/expert")
    for d,rows,order in slabs:
        panel_layout(d,rows)
        if not np.array_equal(np.repeat(order[d[:,0]],d[:,2].astype(int)),rows&255):
            raise ValueError("row mapping")
    return x,slabs,np.argsort(slots),header


def matrices(gguf,asset,layer,inv,header):
    a=[get_weights(gguf,asset,f"blk.{layer}.ffn_{role}_exps.weight") for role in ("gate","up")]
    if a[0][0]!=a[1][0]:
        raise ValueError("mismatched formats")
    raw=[z[1] for z in a]
    if header.size and not np.array_equal(np.concatenate([w[inv[0],0,:128] for w in raw]),header):
        raise ValueError(f"check raw weights and actual logical ID L{layer}")
    return a[0][0],raw,a[0][2]


def check_isa(folder):
    mods={}
    for path in [folder/"kernels.hsaco",folder/"quants.hsaco",folder/"group_cost.co"]:
        name=path.stem
        code=path.with_suffix(".isa").read_text()
        text=path.with_suffix(".notes").read_text()
        abi=signatures(text)
        items={}
        hexid=sha(path)
        for k,v in metadata(text).items():
            if k not in (*FP.values(),"tile_pack_vec","order_panels","p16_pack_pairs","pack_dot") and not (
                    k.startswith(("cost_","plan_header_","plan_ahead_","route_i8_"))):
                continue
            body=code.split("<"+k+">:",1)[1].split("\n\n",1)[0]
            i8=body.count("v_wmma_i32_16x16x16_iu8")
            fp=body.count("v_wmma_f32_16x16x16_f16")
            if v["wavefront_size"]!=32 or (k in FP.values() and (not fp or i8)) or (
                    k.startswith(("cost_","plan_","route_i8_")) and (not i8 or fp)):
                raise ValueError(f"review {k}")
            items[k]=dict(module=name,module_sha256=hexid,name=k,i8=i8,fp=fp,wave=32,
                          vgpr=v["vgpr_count"],sgpr=v["sgpr_count"],lds=v["group_segment_fixed_size"],
                          private=v["private_segment_fixed_size"],spill=v["sgpr_spill_count"]+v["vgpr_spill_count"],
                          loads=body.count("global_load"),scratch=body.count("scratch_load")+body.count("scratch_store"),
                          waits=body.count("s_wait_loadcnt"),convert=body.count("v_cvt_f32_i32"))
        mods[name]=(path,items,abi)
    engine=set(mods["kernels"][1])|set(mods["quants"][1])
    expected={*FP.values(),"tile_pack_vec","order_panels","p16_pack_pairs","plan_header_7_0",
              "plan_ahead_7_0","plan_ahead_10_0","plan_ahead_12_0"}
    if not expected<=engine:
        raise ValueError(f"missing production comparison {expected-engine}")
    write(folder/"linked-isa.csv",[v for _,z,_ in mods.values() for v in z.values()])
    return mods


class Linked(RoutedDevice):
    def __init__(self,mods):
        super().__init__(mods["group_cost"][0])
        self.lookup={}
        self.extra=[]
        for name in ("group_cost","quants","kernels"):
            path,table,abi=mods[name]
            handle=self.module
            if name!="group_cost":
                handle=P()
                self.call("hipModuleLoad",ct.byref(handle),os.fsencode(path))
                self.extra.append(handle)
            for k,item in table.items():
                self.lookup[k]=(handle,abi[k],item)

    def kernel(self,name,*args):
        orig=self.module
        self.module,self.abi[name],rec=self.lookup[name]
        try:
            job=super().kernel(name,*args)
            job.record=rec
            return job
        finally:
            self.module=orig

    def close(self):
        self.check()
        for m in self.extra:
            self.call("hipModuleUnload",m)
        super().close()

def execute(gpu, gguf, asset, path, layer, slab, trace, extra=None):
    x,slabs,inv,header=parse(path)
    fmt,raw,tp=matrices(gguf,asset,layer,inv,header)
    key=FORMATS[fmt]
    if slab<0:
        slab=max((i for i in range(1,len(slabs))),key=lambda j:len(slabs[j][1]))
    desc,pairs,order=slabs[slab]
    weights=[np.ascontiguousarray(w[inv[order]]) for w in raw]
    n,t=len(pairs),len(x)
    grid=(8,len(desc))
    if n==0 or not len(desc):
        raise ValueError("empty replay")
    cost=account(desc,pairs,2048,512,sum(w.nbytes for w in weights)//len(order))
    s=dict(model=path.parents[1].name,layer=layer,fmt=fmt,slab=slab,source_sha256=digest_bytes(x),
           descriptor_sha256=digest_bytes(desc),pairs_sha256=digest_bytes(pairs),
           capture_sha256=sha(path),gate_sha256=digest_bytes(weights[0]),
           up_sha256=digest_bytes(weights[1]),t=t,slots_in_slab=len(order),
           rows_per_desc=n/len(desc),**cost)
    w1,w2=map(gpu.upload,weights)
    src,d,p=map(gpu.upload,(x,desc,pairs))
    original=gpu.buf(4096*t)
    packed=gpu.buf(640*64*((t+15)//16))
    dst=gpu.buf(n*1024)
    ordered=gpu.buf(cost["slots_bytes"])
    fp=gpu.kernel("p16_pack_pairs",(t,1),256,src,original,2048,2048,t)
    q8=gpu.kernel("tile_pack_vec",(8,(t+15)//16),512,src,packed,2048,t)
    reorder=gpu.kernel("order_panels",(16,len(desc)),128,packed,ordered,2048,t,d,p)
    gpu.elapsed([gpu.kernel("pack_dot",(8*t,1),256,src,packed,2048)])
    blocks=gpu.download(packed,(t,64,36),np.uint8)
    stats,exact,_,_=activation_sample(x,blocks)
    gpu.elapsed([q8,reorder])
    verify_pack(gpu.download(packed,(64,(t+15)//16,640),np.uint8),blocks,False)
    validate_panels(gpu.download(ordered,(cost["slots"],64,640),np.uint8),blocks,panel_layout(desc,pairs))
    idx,ref=reference(gguf,weights,tp,desc,pairs,x)
    other,qref=reference(gguf,weights,tp,desc,pairs,exact)
    if not np.array_equal(idx,other):
        raise ValueError("reference sampling mismatch")
    classic=[w1,w2,packed,dst,2048,512,n,t,d,p]
    args=[w1,w2,ordered,dst,2048,512,n,d,0]
    def product(name):
        return gpu.kernel(name,grid,128,*args)
    # The engine keeps the FP16 pack for its smaller staged slabs. Compare
    # both standalone costs and this conservative schedule including both packs.
    control=gpu.kernel(FP[key],grid,128,w1,w2,original,dst,2048,512,n,t,d,p)
    oracle=gpu.kernel(f"route_i8_{key}",grid,128,*classic)
    gpu.elapsed([q8,oracle])
    gpu.check()
    expected=digest_bytes(gpu.download(dst,(8,n,64),np.float16))
    if extra is None:
        methods={"fp":([fp],control)}
        for mode in ("header","ahead"):
            methods[mode]=([q8,reorder],product(f"plan_{mode}_{key}_0"))
        for mode in (("hcv","hraw") if key==7 else ("cv","raw")):
            methods[mode]=([q8,reorder],product(f"cost_{mode}_{key}"))
    else:
        methods=extra(gpu,key,control,fp,q8,reorder,product,src,packed,ordered,d,p,t,desc)
    valid={}
    no_scale=None
    for mode,(pre,job) in methods.items():
        gpu.call("hipMemset",dst,255,N(n*1024))
        gpu.elapsed([*pre,job])
        gpu.check()
        result=gpu.download(dst,(8,n,64),np.float16)
        value=digest_bytes(result)
        if not np.isfinite(result).all():
            raise ValueError("invalid result "+mode)
        diagnostic=mode in ("cv","raw","hcv","hraw")
        if diagnostic:
            if no_scale is not None and no_scale!=value:
                raise ValueError("diagnostic integer sum mismatch")
            no_scale=value
        elif mode!="fp" and value!=expected:
            raise ValueError(f"unexpected change {fmt} {mode} {value} vs {expected}")
        if len(pre)>1:
            verify_pack(gpu.download(packed,(64,(t+15)//16,640),np.uint8),blocks,False)
            validate_panels(gpu.download(ordered,(cost["slots"],64,640),np.uint8),blocks,panel_layout(desc,pairs))
        valid[mode]=dict(mode=mode,diagnostic=diagnostic,checked=n*512,output_sha256=value,
                         kernel=job.name,object_sha256=job.record["module_sha256"],
                         spills=job.record["spill"],vgpr=job.record["vgpr"],blocks_per_cu=job.blocks_per_cu,
                         q8_l2=stats["activation_q8_rel_l2"])
        if not diagnostic:
            for tag,target in (("original",ref),("q8",qref)):
                e=error(result[0,idx,:],target)
                valid[mode].update({f"vs_{tag}_{k}":v for k,v in e.items()})
    collected={m:[] for m in methods}
    for i,reverse in enumerate((False,True,True,False)):
        for m in (reversed(methods) if reverse else methods):
            pre,job=methods[m]
            phases={"pack":pre[:1],"reorder":pre[1:],"solo":[job],"full":[*pre,job]}
            if m!="fp":
                phases["mixed"]=[fp,*pre,job]
            times={a:time_block(gpu,jobs) for a,jobs in phases.items() if jobs}
            if m=="fp":
                times["mixed"]=times["full"]
            gpu.check()
            print(json.dumps(dict(s,**valid[m],pair=i+1,reverse=reverse,times=times),
                             allow_nan=False),file=trace,flush=True)
            collected[m].append(times)
    gpu.clear()
    return list(summarize(s,valid,collected))


def summarize(s,valid,collected):
    def values(m,phase):
        a=collected[m]
        if len(a)!=4:
            raise ValueError("incomplete measurement")
        return [v[phase]["host_us"] for v in a]
    for m in collected:
        a=dict(s,**valid[m])
        for key in ("pack","reorder","solo","full","mixed"):
            if key=="reorder" and m=="fp":
                a["reorder_us"]=None
                continue
            v=values(m,key)
            a[key+"_trials_us"]=json.dumps(v)
            a[key+"_us"]=median(v)
            if key in ("reorder","pack"):
                continue
            for control in collected:
                if control==m or control not in ("fp","header","ahead","cv","hcv","best"):
                    continue
                b=values(control,key)
                ratio=[x/y for x,y in zip(b,v)]
                field=key+"_vs_"+control
                a[field]=median(ratio)
                a[field+"_min"]=min(ratio)
                a[field+"_max"]=max(ratio)
                a[field+"_delta_us"]=median(y-x for x,y in zip(b,v))
        yield a

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--gguf-py",type=Path,required=True)
    parser.add_argument("--slabs",type=int,nargs="+",default=[0,-1])
    parser.add_argument("--lengths",type=int,nargs="+",default=[473,1435,3022,5129])
    parser.add_argument("--models",nargs="+",default=["iq3s","q4"])
    args=parser.parse_args()
    root=args.root
    lab=root/"intpref"
    out=lab/args.name
    out.mkdir()
    mods=check_isa(lab/"linked")
    gguf=reader(args.gguf_py)
    assets=load(root/"unsloth"/"assets.json")
    gpu=Linked(mods)
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        with (out/"results.jsonl").open("x",encoding="utf8") as trace:
            for model in args.models:
                for t in args.lengths:
                    for layer in ((0,10,16) if model=="iq3s" else (0,24)):
                        path=lab/("capture-"+model)/"capture"/f"prefill-{t}-{layer}.bin"
                        for slab in args.slabs:
                            rows=execute(gpu,gguf,assets["v35-"+model],path,layer,slab,trace)
                            results.extend(rows)
                            print(model,t,layer,slab,rows[0]["pairs"],
                                  [(r["mode"],round(r["mixed_vs_fp"],3)) for r in rows[1:]],flush=True)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        write(out/"live.csv",results)


if __name__=="__main__":
    main()

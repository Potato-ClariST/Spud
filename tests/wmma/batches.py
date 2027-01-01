"""Replay each gate/up in production slab order, with preloaded native weights."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import threading

import numpy as np

from code_bench import time_block
from composite import bind
from device import N,P
from live_prefill import FP, Linked, check_isa, matrices, parse
from panels import FORMATS
from replay import load,monitor,sha
from report import write
from routed import metadata, reader, signatures
from schedule import digest_bytes, panel_layout

def bind_low(gpu,binary):
    notes=binary.with_suffix(".notes").read_text()
    asm=binary.with_suffix(".isa").read_text()
    handle=P()
    indices=signatures(notes)
    gpu.call("hipModuleLoad",ct.byref(handle),os.fsencode(binary))
    gpu.extra.append(handle)
    for name,m in metadata(notes).items():
        if not name.startswith("weight_trial_"):
            continue
        body=asm.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        if (not body.count("v_wmma_i32_16x16x16_iu8") or m["group_segment_fixed_size"] or
                m["wavefront_size"]!=32 or m["vgpr_spill_count"] or m["private_segment_fixed_size"]):
            raise ValueError("unexpected low register variant")
        record=dict(name=name,module_sha256=sha(binary),vgpr=m["vgpr_count"],spill=0)
        gpu.lookup[name]=(handle,indices[name],record)


def programs(key):
    # A fixed list of variants. No selection based on prompt text or tokens.
    best="header" if key==7 else "ahead" if key in (10,12) else "weight"
    yield "fp","fp",0,"base"
    yield "resident",best,-1,"base"
    yield "repack",best,2048,"repeat"
    yield "reuse",best,2048,"base"
    yield "lower",best,512,"base"
    yield "all",best,0,"base"
    yield "all_fast_pack",best,0,"pack"
    yield "all_fast_order",best,0,"order"
    yield "all_fast",best,0,"both"
    yield "sole",best,0,"sole"
    if key in (10,12):
        yield "header","header",0,"base"
        yield "low","weight",0,"base"
    if key in (4,5):
        yield "native","ahead",0,"base"


def probe(gpu,gguf,path,asset,layer,trace,validation=False,extended=None):
    x,groups,inv,header=parse(path)
    groups=[(d,p,w) for d,p,w in groups if len(d)]
    fmt,raw,tp=matrices(gguf,asset,layer,inv,header)
    code=FORMATS[fmt]
    t=len(x)
    assert sum(len(v[1]) for v in groups)==8*t
    src=gpu.upload(x)
    a=gpu.buf(t*4096)
    b=gpu.buf(((t+15)//16)*40960)
    sizes=[(len(p)//16+len(d))*40960 for d,p,_ in groups]
    ordered=gpu.buf(max(sizes))
    outputs=gpu.buf(8*t*1024)
    half=gpu.kernel("p16_pack_pairs",(t,1),256,src,a,2048,2048,t)
    def q8(name):
        return gpu.kernel(name,(8,(t+15)//16),512,src,b,2048,t)
    packers=[q8("tile_pack_vec"),q8("pack_trial_vec")]
    jobs=[]
    off=0
    for i,(desc,pairs,order) in enumerate(groups):
        w1,w2=[gpu.upload(np.ascontiguousarray(w[inv[order]])) for w in raw]
        d,p=map(gpu.upload,(desc,pairs))
        n=len(pairs)
        y=P(outputs.value+off)
        off+=n*1024
        grid=(8,len(desc))
        q={}
        q["fp"]=gpu.kernel(FP[code],grid,128,w1,w2,a,y,2048,512,n,t,d,p)
        q["oracle"]=gpu.kernel(f"route_i8_{code}",grid,128,w1,w2,b,y,2048,512,n,t,d,p)
        for mode in ("header","ahead","weight"):
            if code==7 and mode=="weight":
                continue
            name=f"weight_trial_{code}" if mode=="weight" else f"plan_{mode}_{code}_0"
            q[mode]=gpu.kernel(name,grid,128,w1,w2,ordered,y,2048,512,n,d,0)
        if extended:
            for mode in extended(code):
                q[mode]=gpu.kernel(f"{mode}_{code}",grid,128,w1,w2,ordered,y,2048,512,n,d,0)
        for name in ("order_panels","order_trial_panels"):
            q[name]=gpu.kernel(name,(16,len(desc)),128,b,ordered,2048,t,d,p)
        q["rows"]=n
        q["descriptors"]=len(desc)
        q["max_slots"]=len(order)
        q["logical_bytes"]=int((panel_layout(desc,pairs)[:,0]>=0).sum())*40960
        jobs.append(q)

    def download(sequence):
        gpu.call("hipMemset",outputs,255,N(off))
        gpu.elapsed(sequence)
        gpu.check()
        y=gpu.download(outputs,(8*t,512),np.float16)
        if not np.isfinite(y).all():
            raise ValueError("invalid or unwritten output")
        return y
    baseline=download([half]+[j["fp"]for j in jobs])
    oracle=download([packers[0]]+[j["oracle"]for j in jobs])
    meta=dict(fmt=fmt,layer=layer,t=t,model=path.parents[1].name,capture_sha256=sha(path),
              act_sha256=digest_bytes(x),partials=len(jobs),descriptors=sum(len(k[0]) for k in groups),
              checked=baseline.size,ordered_bytes=max(sizes),budget_bytes=t*8*1028*4,
              slab_pairs=[len(z[1]) for z in groups],original_sha256=digest_bytes(baseline),
              oracle_sha256=digest_bytes(oracle),activation_bytes=((t+15)//16)*40960)
    plans={}
    variants=programs(code)
    if extended:
        controls=["fp","header"] if code in (10,12) else ["fp","weight"]
        variants=((v,v,0,"base") for v in controls+extended(code))
    for label,kind,minimum,opt in variants:
        if validation and label not in ("fp","resident","all","sole","header","low"):
            continue
        sequence=[] if opt=="sole" else [half]
        desired=[]
        packed=used=bytes_out=0
        for i,j in enumerate(jobs):
            n=j["rows"]
            ok=kind!="fp" and (i==0 if minimum<0 else n>=minimum) and sizes[i]<=meta["budget_bytes"]
            if ok:
                if not packed or opt=="repeat":
                    sequence.append(packers[int(opt in ("pack","both"))])
                    packed+=1
                order="order_trial_panels" if opt in ("order","both") else "order_panels"
                sequence.extend([j[order],j[kind]])
                desired.append(True)
                bytes_out+=j["logical_bytes"]
                used+=n
            else:
                if opt=="sole":
                    raise ValueError("cannot drop FP16 pack with fallback")
                sequence.append(j["fp"])
                desired.append(False)
        if not used and label!="fp":
            continue
        addresses=np.repeat(desired,meta["slab_pairs"])
        target=np.where(addresses[:,None],oracle,baseline)
        expected=digest_bytes(target)
        y=download(sequence)
        actual=digest_bytes(y)
        error={}
        if kind.startswith("affine_"):
            # A different accumulation order. Compare every FP16 SwiGLU element
            # against the ordinary integer and original FP16 controls separately.
            for ref,tag in ((oracle,"int8"),(baseline,"fp")):
                delta=y.astype(np.float32)-ref
                error[tag+"_changed"]=int((y!=ref).sum())
                error[tag+"_max_abs"]=float(np.max(np.abs(delta)))
                error[tag+"_rel_l2"]=float(np.sqrt((delta*delta).sum(dtype=np.float64) /
                    np.maximum(np.square(ref,dtype=np.float32).sum(dtype=np.float64),1e-30)))
        elif actual!=expected:
            raise ValueError(f"bitwise mismatch {fmt} {label} {int((y!=target).sum())}")
        names=[j.name for j in sequence]
        key=tuple(names)
        if key in plans:
            plans[key][1]["aliases"].append(label)
            continue
        plans[key]=(sequence,dict(meta,mode=label,kind=kind,aliases=[label],packs=packed,
                                 launches=len(sequence),reordered_bytes=bytes_out,
                                 covered=used,selected_slabs=sum(desired),output_sha256=actual,**error,
                                 live=bool(kind=="fp" or kind=="header" and code==7 or kind=="ahead" and code in (10,12))))
    times={k:[] for k in plans}
    for i,rev in enumerate((False,True,True,False)):
        for k in (reversed(plans) if rev else plans):
            sequence,row=plans[k]
            block=time_block(gpu,sequence)
            gpu.check()
            times[k].append(block["host_us"])
            print(json.dumps(dict(row,pair=i+1,reverse=rev,kernels=k,timing=block),
                             allow_nan=False),file=trace,flush=True)
    gpu.clear()
    return summarize(plans,times)


def summarize(plans,times):
    controls={name:times[k] for k,(_,row) in plans.items() for name in row["aliases"]}
    result=[]
    for k,(_,row) in plans.items():
        v=times[k]
        s=dict(row,aliases=" + ".join(row["aliases"]),slab_pairs=json.dumps(row["slab_pairs"]),
               trials_us=json.dumps(v),us=median(v),min_us=min(v),max_us=max(v))
        for label in ("fp","repack","reuse","all","sole","header","weight","affine_raw","iq_wide"):
            if label not in controls:
                continue
            a=controls[label]
            ratios=[i/j for i,j in zip(a,v)]
            s.update({"vs_"+label:median(ratios),"min_vs_"+label:min(ratios),
                      "max_vs_"+label:max(ratios),"delta_us_vs_"+label:median(j-i for i,j in zip(a,v))})
        result.append(s)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--gguf-py",type=Path,required=True)
    parser.add_argument("--validation",action="store_true")
    args=parser.parse_args()
    root=args.root
    lab=root/"intpref"
    out=lab/args.name
    out.mkdir()
    gpu=Linked(check_isa(lab/"linked"))
    gguf=reader(args.gguf_py)
    assets=load(root/"unsloth"/"assets.json")
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        bind(lab/"composite",gpu)
        bind_low(gpu,lab/"low"/"p9.co")
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            for model in ("iq3s","q4"):
                data=assets["v35-"+model]
                layers=[0,10,16] if model=="iq3s" else [0,24]
                folder=lab/("capture-"+model)/"capture"
                lengths=[473,1435,3022,5129]
                if args.validation:
                    folder=lab/("independent-"+model)/"capture"
                    lengths=sorted(int(v.stem.split("-")[1]) for v in folder.glob("prefill-*-0.bin"))
                    if len(lengths)<2:
                        raise ValueError("missing validation inputs")
                    for i,layer in enumerate(layers):
                        fmt=lambda z:data["tensors"][f"blk.{z}.ffn_gate_exps.weight"][0]
                        layers[i]=next(z for z in reversed(range(40)) if z!=layer and fmt(z)==fmt(layer))
                for t in lengths:
                    for layer in layers:
                        path=folder/f"prefill-{t}-{layer}.bin"
                        r=probe(gpu,gguf,path,data,layer,trace,args.validation)
                        print(model,t,layer,[(j["mode"],round(j["vs_fp"],3)) for j in r],flush=True)
                        results.extend(r)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        write(out/"batches.csv",results)


if __name__=="__main__":
    main()

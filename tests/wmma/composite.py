"""Compare one change at a time with the same real prompt and kernel controls."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import threading

import numpy as np

from device import P
from live_prefill import Linked, check_isa, execute
from replay import load, monitor, sha
from report import write
from routed import metadata, signatures, reader
from tiles import verify_pack


def bind(directory, gpu=None):
    name="composite"
    code=(directory/(name+".isa")).read_text()
    notes=(directory/(name+".notes")).read_text()
    abi=signatures(notes)
    binary=directory/(name+".co")
    digest=sha(binary)
    handle=P()
    if gpu:
        gpu.call("hipModuleLoad",ct.byref(handle),os.fsencode(binary))
        gpu.extra.append(handle)
    rows=[]
    for k,rec in metadata(notes).items():
        if k not in ("pack_trial_vec","order_trial_panels") and not k.startswith("weight_trial_"):
            continue
        body=code.split("<"+k+">:",1)[1].split("\n\n",1)[0]
        i8=body.count("v_wmma_i32_16x16x16_iu8")
        v=dict(name=k,module=name,module_sha256=digest,vgpr=rec["vgpr_count"],sgpr=rec["sgpr_count"],
               lds=rec["group_segment_fixed_size"],wave=rec["wavefront_size"],i8=i8,
               loads=body.count("global_load"),waits=body.count("s_wait_loadcnt"),
               spill=rec["vgpr_spill_count"]+rec["sgpr_spill_count"],
               private=rec["private_segment_fixed_size"],
               scratch=body.count("scratch_load")+body.count("scratch_store"))
        if v["wave"]!=32 or v["spill"] or v["scratch"] or (k.startswith("weight") and not i8):
            raise ValueError("review "+str(v))
        if gpu:
            gpu.lookup[k]=(handle,abi[k],v)
        rows.append(v)
    if len(rows)!=6:
        raise ValueError("missing variants")
    write(directory/"composite-isa.csv",rows)


def methods(gpu,key,control,fp,q8,reorder,product,src,packed,ordered,d,p,t,desc):
    fresh=gpu.kernel("pack_trial_vec",(8,(t+15)//16),512,src,packed,2048,t)
    group=gpu.kernel("order_trial_panels",(16,len(desc)),128,packed,ordered,2048,t,d,p)
    ref=product(f"plan_header_{key}_0" if key==7 else f"plan_ahead_{key}_0")
    jobs={"fp":([fp],control),"best":([q8,reorder],ref),"pack":([fresh,reorder],ref),
          "gather":([q8,group],ref),"together":([fresh,group],ref)}
    if key!=7:
        trial=product(f"weight_trial_{key}")
        jobs["decode"]=([q8,reorder],trial)
        jobs["all"]=([fresh,group],trial)
    return jobs


def boundary(gpu):
    # Test both signs around half-way values. Tails are required to be zero.
    rng=np.random.default_rng(180204)
    k=2048
    t=513
    rows=(t+15)//16
    a=rng.standard_normal((t,k//32,32),dtype="f4")
    a[0]=0
    for i in range(1,t):
        peak=np.float32(2.**((i%24)-12)*(.5+rng.random()))
        step=peak/np.float32(127)
        a[i]=rng.integers(-126,127,size=a[i].shape).astype("f4")*step+np.float32(.5)*step
        a[i,:,::3]=np.nextafter(a[i,:,::3],np.float32(np.inf))
        a[i,:,1::3]=np.nextafter(a[i,:,1::3],np.float32(-np.inf))
        a[i,:,0]=peak
    x=gpu.upload(a)
    dst=gpu.buf(rows*640*64)
    gpu.elapsed([gpu.kernel("pack_dot",(t*8,1),256,x,dst,k)])
    ref=gpu.download(dst,(t,64,36),np.uint8)
    for fn in ("tile_pack_vec","pack_trial_vec"):
        gpu.elapsed([gpu.kernel(fn,(8,rows),512,x,dst,k,t)])
        verify_pack(gpu.download(dst,(64,rows,640),np.uint8),ref,False)
        gpu.check()
    gpu.clear()
    print("checked tie-neighbourhood",a.size,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--gguf-py",type=Path,required=True)
    p.add_argument("--isa-only",action="store_true")
    p.add_argument("--slabs",nargs="+",type=int,default=[0,-1])
    p.add_argument("--lengths",nargs="+",type=int,default=[473,1435,3022,5129])
    args=p.parse_args()
    lab=args.root/"intpref"
    if args.isa_only:
        return bind(lab/"composite")
    out=lab/args.name
    out.mkdir()
    gpu=Linked(check_isa(lab/"linked"))
    gguf=reader(args.gguf_py)
    assets=load(args.root/"unsloth"/"assets.json")
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(args.root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        bind(lab/"composite",gpu)
        boundary(gpu)
        with (out/"results.jsonl").open("x",encoding="utf8") as trace:
            for model in ("iq3s","q4"):
                for t in args.lengths:
                    for layer in ((0,10,16) if model=="iq3s" else (0,24)):
                        path=lab/("capture-"+model)/"capture"/f"prefill-{t}-{layer}.bin"
                        for slab in args.slabs:
                            rows=execute(gpu,gguf,assets["v35-"+model],path,layer,slab,trace,methods)
                            results.extend(rows)
                            print(model,t,layer,slab,rows[0]["pairs"],
                                  [(r["mode"],round(r["mixed_vs_fp"],3)) for r in rows[1:]],flush=True)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        write(out/"composite.csv",results)


if __name__=="__main__":
    main()

"""Two complete FFN paths up to the exact FP16 operand of Down."""
from pathlib import Path
import ctypes as ct
import sys
import os
import hashlib
import time
from statistics import median
import threading
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from device import Device,P,N
from replay import load,save,sha,monitor
from bench import metadata
from report import write

root,base,folder,out=map(Path,sys.argv[1:5])
pairs=int(sys.argv[5])
lengths=list(map(int,sys.argv[6].split(",")))
out.mkdir(parents=True)
paths={"core":base/"objects-cliA/kernels.hsaco","q":base/"objects-cliA/quants.hsaco",
       "trial":folder/"compact.hsaco"}
model=load(root/"assets.json")["muse"]
path=Path(model["path"])
if path.stat().st_size!=model["size"] or path.stat().st_mtime_ns!=model["modified_ns"]:
    raise ValueError("changed GGUF")
info=dict(argv=sys.argv,start=time.time(),images={k:sha(v) for k,v in paths.items()},weights={},
          primary="full host time after down input packing, includes input packing")
save(out/"plan.json",info)
raw,checks,isa=[],[],[]
asm=paths["trial"].with_suffix(".isa").read_text()
for key,m in metadata(paths["trial"].with_suffix(".notes").read_text()).items():
    if not key.startswith(("p","a")) or not key[1:].isnumeric():
        continue
    block=asm.split("<"+key+">:",1)[1].split("\n\n",1)[0]
    r=dict(kernel=key,wave=m["wavefront_size"],vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],
           lds=m["group_segment_fixed_size"],private=m["private_segment_fixed_size"],
           spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],scratch=block.count("scratch_"),
           wmma=block.count("v_wmma_f32_16x16x16_f16"),loads=block.count("global_load"),
           stores=block.count("global_store"))
    if r["wave"]!=32 or not r["wmma"]:
        raise ValueError(r)
    isa.append(r)
write(out/"isa.csv",isa)
g=Device(paths["core"])
mods={"core":g.module}
for key in ("q","trial"):
    mods[key]=P()
    g.call("hipModuleLoad",ct.byref(mods[key]),os.fsencode(paths[key]))
k,r=6656,19968
weights=[]
for role in ("gate","up"):
    key=f"blk.17.ffn_{role}.weight"
    enc,shape,off=model["tensors"][key]
    if enc!="IQ3_XXS" or shape!=[k,r,1,1]:
        raise ValueError("shape")
    w=np.memmap(path,"u1",mode="r",offset=model["data_start"]+off,shape=(r,k//256,98))
    info["weights"][key]=hashlib.sha256(w).hexdigest()
    weights.append(g.upload(w))
buffers=len(g.buffers)
stop=threading.Event()
watch=threading.Thread(target=monitor,args=(stop,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
watch.start()


def measure(n):
    x=g.upload(np.random.default_rng(934+n).standard_normal((n,k),dtype="f")*.25)
    pack=g.buf(n*k*2)
    gate,up=g.buf(n*r*4),g.buf(n*r*4)
    dest=g.buf(n*r*2)
    g.module=mods["core"]
    first=g.kernel("p16_pack",((k*n+2047)//2048,1),256,x,pack,k,k,n)
    g.module=mods["q"]
    last=g.kernel("p16_glu_pack",((r*n+2047)//2048,1),256,gate,up,dest,r,n,0)
    def width(t):
        return next(i for i in (128,192,256,384,512) if t<=i)
    def grid(key,offset,panels):
        span=int(key[1:])
        return g.kernel(key,(r//32,panels),128 if span<384 else 256,*weights,pack,dest,r,k,n,offset)
    def jobs(mode):
        g.module=mods["q"] if mode in ("stream","compact") else mods["trial"]
        tail=n%512
        split=mode in ("compact","split") and tail and tail<=384
        bulk=n//512 if split else (n+511)//512
        ops=[first]
        if mode in ("stream","compact"):
            for w,buf in zip(weights,(gate,up)):
                if bulk:
                    ops.append(g.kernel("iqd_stream_10",(r//64,bulk),256,w,pack,buf,r,k,n,0))
                if split:
                    size=width(tail)
                    ops.append(g.kernel(f"iqd_c{size}_10",(r//64,1),128 if size<384 else 256,
                                        w,pack,buf,r,k,n,bulk*512))
            ops.append(last)
        elif mode=="split":
            if bulk:
                ops.append(grid("p512",0,bulk))
            if split:
                ops.append(grid(f"p{width(tail)}",bulk*512,1))
        else:
            ops.append(grid(mode,0,(n+int(mode[1:])-1)//int(mode[1:])))
        return ops
    variants=["stream","split","a512"]
    if n>=384:
        variants.append("p384")
    if n%512 and n%512<=384:
        variants.append("p512")
    runs={v:jobs(v) for v in ["compact",*variants]}
    for mode,ops in runs.items():
        g.call("hipMemset",dest,255,N(n*r*2))
        for op in ops:
            op()
        g.check()
        values=g.download(dest,n*r,np.uint16)
        if mode=="compact":
            ref=values.copy()
        row=dict(t=n,variant=mode,changes=int(np.count_nonzero(values!=ref)),
                 finite=bool(np.isfinite(values.view(np.float16)).all()),digest=hashlib.sha256(values).hexdigest())
        checks.append(row)
        if row["changes"] or not row["finite"]:
            raise ValueError(row)
        g.elapsed(ops)
    for pair in range(pairs):
        for variant in variants if pair%2==0 else reversed(variants):
            arms=["compact",variant]
            for side in arms if pair%2==0 else reversed(arms):
                times=g.elapsed(runs[side],min(4,max(1,1024//n)))
                raw.append(dict(t=n,variant=variant,pair=pair+1,order="AB" if pair%2==0 else "BA",
                                side=side,**times))
    print(n,[(a,round(median(z["host_us"] for z in raw if z["side"]==a and z["t"]==n)))for a in runs],flush=True)
    g.check()
    while len(g.buffers)>buffers:
        p,_=g.buffers.pop()
        g.call("hipFree",p)


try:
    for n in lengths:
        measure(n)
    info["completed"]=True
finally:
    stop.set()
    watch.join()
    g.module=mods["core"]
    for name in ("q","trial"):
        g.call("hipModuleUnload",mods[name])
    g.close()
    save(out/"plan.json",dict(info,end=time.time()))
    if raw:
        write(out/"times.csv",raw)
    if checks:
        write(out/"checks.csv",checks)

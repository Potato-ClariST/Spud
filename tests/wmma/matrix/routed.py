"""Interleave real GGUF weights from different layers. Exclude selection and intermediate activation."""
from pathlib import Path
import sys
import os
import ctypes as ct
import time
import hashlib
import numpy as np
from statistics import median
import threading

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from device import Device,P,N,U
from replay import load,save,sha,monitor
from report import write
from bench import metadata

root,base,folder,out=map(Path,sys.argv[1:5])
pairs=int(sys.argv[5])
variants=sys.argv[6:]
out.mkdir(parents=True)
trial=folder/"routed.hsaco"
current=base/"objects-cliA/quants.hsaco"
if (base/"cliA.exe").read_bytes().count(current.read_bytes())!=1:
    raise ValueError("linked baseline")
model=load(root/"assets.json")["iq4"]
path=Path(model["path"])
if path.stat().st_size!=model["size"] or path.stat().st_mtime_ns!=model["modified_ns"]:
    raise ValueError("changed GGUF")
plan=dict(start=time.time(),argv=sys.argv,images=[sha(current),sha(trial)],
          primary="HIP event, six layers, excludes selection and packing",weights={})
save(out/"plan.json",plan)
layers=(2,7,11,15,21,29)
checks,raw,isa=[],[],[]
for obj in (current,trial):
    asm=obj.with_suffix(".isa").read_text()
    for name,m in metadata(obj.with_suffix(".notes").read_text()).items():
        if obj==current and name not in ("routed_gu_iq4","routed_down_q4"):
            continue
        block=asm.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        r=dict(kernel=name,wave=m["wavefront_size"],vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],
               lds=m["group_segment_fixed_size"],private=m["private_segment_fixed_size"],
               spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],scratch=block.count("scratch_"),
               dot=block.count("dot4"),loads=block.count("global_load"),perm=block.count("v_perm_b32"))
        if r["wave"]!=32 or not r["dot"]:
            raise ValueError(r)
        isa.append(r)
write(out/"isa.csv",isa)
g=Device(current)
main=g.module
probe=P()
g.call("hipModuleLoad",ct.byref(probe),os.fsencode(trial))
rng=np.random.default_rng(9901)
pinned=[]
blocks=[]
for layer in layers:
    native=[]
    for j,role in enumerate(("gate","up","down")):
        for shared in (True,False):
            key=f"blk.{layer}.ffn_{role}_{'shexp' if shared else 'exps'}.weight"
            enc,shape,offset=model["tensors"][key]
            block=34*8 if shared else 144 if j==2 else 136
            if enc!=("Q8_0" if shared else "Q4_K" if j==2 else "IQ4_XS"):
                raise ValueError(enc)
            raw_w=np.memmap(path,"u1",mode="r",offset=model["data_start"]+offset,
                            shape=(1 if shared else 8,block*4096))
            plan["weights"][key]=hashlib.sha256(raw_w).hexdigest()
            if shared:
                common=g.upload(raw_w)
            else:
                host=P()
                g.call("hipHostMalloc",ct.byref(host),N(raw_w.nbytes),U(2))
                ct.memmove(host,P(raw_w.ctypes.data),raw_w.nbytes)
                far=P()
                g.call("hipHostGetDevicePointer",ct.byref(far),host,0)
                pinned.append(host)
                native.append((common,g.upload(raw_w),far,raw_w.strides[0]))
    blocks.append(native)
ids=np.array([2,4,1,0,7,5,6,3],dtype=np.uint32)
order=g.upload(ids)
x=rng.integers(0,256,size=(9*16,36),dtype=np.uint8)
x[:,:2]=np.float16(.03125).reshape(1).view("u1")
x[:,2:4]=(x[:,4:].view("i1").sum(axis=1)*.03125).astype("f2").reshape(-1,1).view("u1")
operand=g.upload(x)
stop=threading.Event()
watch=threading.Thread(target=monitor,args=(stop,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
watch.start()
try:
    for misses in (0,1,3):
        for role,rows in (("gu",9216),("down",18432)):
            jobs={v:[] for v in ("linked",*variants)}
            for i,native in enumerate(blocks):
                dest=g.buf(rows*4)
                shared=[w[0] for w in native]
                ptr=np.array([[ (host if slot in ids[:misses] else dev).value+int(slot)*stride
                                for slot in range(8)] for _,dev,host,stride in native],dtype="u8")
                tables=[g.upload(vec) for vec in ptr]
                def upload(v):
                    return g.upload(np.array([p.value for p in shared]+list(v.flat),dtype="u8"))
                indexed=upload(ptr)
                direct=upload(ptr[:,ids])
                grid=(18,128) if role=="gu" else (9,512)
                for v,launches in jobs.items():
                    g.module=main if v=="linked" else probe
                    if v=="linked":
                        if role=="gu":
                            fn=g.kernel("routed_gu_iq4",grid,128,*shared[:2],*tables[:2],P(),P(),0xffffffff,
                                        order,operand,dest,0)
                        else:
                            fn=g.kernel("routed_down_q4",grid,128,shared[2],tables[2],P(),0xffffffff,
                                        order,operand,dest)
                    else:
                        fn=g.kernel(role+"_"+v,grid if v=="old" else (rows//4,1),128,
                                    direct if v.startswith("d") else indexed,order,operand,dest)
                    launches.append(fn)
                    g.call("hipMemset",dest,255,N(rows*4))
                    fn()
                    g.check()
                    y=g.download(dest,rows)
                    if v=="linked":
                        reference=y.copy()
                    changed=int(np.count_nonzero(y.view("u4")!=reference.view("u4")))
                    check=dict(role=role,misses=misses,layer=layers[i],variant=v,changed=changed,
                               finite=bool(np.isfinite(y).all()),blocks_per_cu=fn.blocks_per_cu,
                               digest=hashlib.sha256(y).hexdigest())
                    checks.append(check)
                    if changed or not check["finite"]:
                        raise ValueError(check)
            for launches in jobs.values():
                g.elapsed(launches,3)
            for i in range(pairs):
                for v in variants if i%2==0 else reversed(variants):
                    arms=["linked",v]
                    for side in arms if i%2==0 else reversed(arms):
                        usec=g.elapsed(jobs[side],8)
                        raw.append(dict(role=role,misses=misses,pair=i+1,order="AB" if i%2==0 else "BA",
                                        variant=v,side=side,**{k:t/len(layers) for k,t in usec.items()}))
            print(role,misses,[(v,round(median(r["event_us"] for r in raw if r["role"]==role
                    and r["misses"]==misses and r["side"]==v),2)) for v in jobs],flush=True)
    plan["completed"]=True
finally:
    stop.set()
    watch.join()
    if raw:
        write(out/"times.csv",raw)
    if checks:
        write(out/"checks.csv",checks)
    save(out/"plan.json",dict(plan,end=time.time()))
    g.check()
    for p in pinned:
        g.call("hipHostFree",p)
    g.module=main
    g.call("hipModuleUnload",probe)
    g.close()

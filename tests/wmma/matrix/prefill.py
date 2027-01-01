"""FP16 operands, FP32 WMMA accumulators. One process, guarded real GGUF buffers."""
from pathlib import Path
import sys
import ctypes as ct
import threading
import os
import time
import hashlib
from statistics import median
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import metadata
from routed import signatures
from device import Device,N,P
from replay import load,save,sha,monitor
from report import write

root,base,folder=map(Path,sys.argv[1:4])
out=base/sys.argv[4]
pairs=int(sys.argv[5])
ts=[int(s) for s in sys.argv[6].split(",")]
variants=sys.argv[7:]
tiles={"c192":(64,192,128),"c384":(64,384,256),"c256w":(64,256,256),"stream":(64,512,256),"main":(64,512,256),"c64":(64,64,128),"c128":(64,128,128),
       "c256":(64,256,128),"c256q":(64,256,128),"c256h":(32,256,128),
       "c256f":(64,256,128),"c512":(64,512,256)}
weights={"gate":("blk.17.ffn_gate.weight",10),"down":("blk.17.ffn_down.weight",10),
         "out":("blk.17.attn_output.weight",12)}
if "craw" in variants:
    weights["query"]=("blk.17.attn_q.weight",11)
tiles.update({name:(64,512,256) for name in ("c1","c2","c3","c4","craw")})
out.mkdir(parents=True)
paths={"core":base/"objects-cliMain/kernels.hsaco","quants":base/"objects-cliMain/quants.hsaco",
       "trial":folder/("quants.hsaco" if "split" in variants else "compact.hsaco")}
isa=[]
for name,p in paths.items():
    if name!="trial" and (base/"cliMain.exe").read_bytes().count(p.read_bytes())!=1:
        raise ValueError("linked baseline")
    text=p.with_suffix(".notes").read_text()
    sig,resources=signatures(text),metadata(text)
    asm=p.with_suffix(".isa").read_text()
    for key,m in resources.items():
        if name!="trial" and key not in ("p16_any_10","p16_any_11","p16_any_12","p16_pack"):
            continue
        if name=="trial" and not key.startswith(("iqd_c","iqd_stream_")):
            continue
        pack=key=="p16_pack"
        if sig[key]!=[(8,"global_buffer")]*(2 if pack else 3)+[(4,"by_value")]*(3 if pack else 4):
            raise ValueError(key+" signature")
        block=asm.split("<"+key+">:",1)[1].split("\n\n",1)[0]
        r=dict(kernel=key,wave=m["wavefront_size"],vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],
               lds=m["group_segment_fixed_size"],private=m["private_segment_fixed_size"],
               spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],scratch=block.count("scratch_"),
               wmma=block.count("v_wmma_f32_16x16x16_f16"),loads=block.count("global_load"),
               lds_read=block.count("ds_load"),barriers=block.count("s_barrier"))
        if r["wave"]!=32 or (not pack and not r["wmma"]):
            raise ValueError(r)
        isa.append(r)
write(out/"isa.csv",isa)
asset=load(root/"assets.json")["muse"]
model=Path(asset["path"])
if model.stat().st_size!=asset["size"] or model.stat().st_mtime_ns!=asset["modified_ns"]:
    raise ValueError("changed weights")
plan=dict(start=time.time(),argv=sys.argv,images={k:sha(v) for k,v in paths.items()},
          weights={},primary="synchronized full host time (pack + matrix)")
save(out/"plan.json",plan)
g=Device(paths["core"])
mods={"core":g.module}
for name in ("quants","trial"):
    mods[name]=P()
    g.call("hipModuleLoad",ct.byref(mods[name]),os.fsencode(paths[name]))
checks,raw=[],[]


def case(role,count):
    key,q=weights[role]
    enc,(k,rows,d1,d2),off=asset["tensors"][key]
    if (enc,d1,d2)!=({10:"IQ3_XXS",11:"IQ2_S",12:"IQ3_S"}[q],1,1) or k%256 or rows%64 or count<64:
        raise ValueError("shape")
    w=np.memmap(model,"u1",mode="r",offset=asset["data_start"]+off,
                shape=(rows,k//256,{10:98,11:82,12:110}[q]))
    plan["weights"][key]=hashlib.sha256(w).hexdigest()
    v=np.random.default_rng(4101+count).standard_normal((count,k),dtype="f")*.25
    src,data=g.upload(v),g.upload(w)
    dest,buf=g.buf(rows*count*4),g.buf(k*count*2)
    g.module=mods["core"]
    pack=g.kernel("p16_pack",((k*count+2047)//2048,1),256,src,buf,k,k,count)
    pack()
    g.check()
    jobs={}
    options=[v for v in variants if v!="craw" or q==11]
    for mode in ("main","stream",*options):
        g.module=mods["quants" if mode=="main" else "trial"]
        tail=count%512
        split=mode=="split" and 0<tail<=384
        panel="c"+str(next(t for t in (128,192,256,384) if t>=tail)) if split else mode
        if panel=="split":
            panel="stream"
        h,t,threads=tiles[panel]
        sym=f"p16_any_{q}" if mode=="main" else f"iqd_{panel}_{q}"
        first=count-tail if split else 0
        fn=g.kernel(sym,(rows//h,(count-first+t-1)//t),threads,data,buf,dest,rows,k,count,first)
        jobs[mode]=[fn]
        if first:
            jobs[mode].insert(0,g.kernel(f"iqd_stream_{q}",(rows//64,first//512),256,
                                         data,buf,dest,rows,k,count,0))
        g.call("hipMemset",dest,255,N(rows*count*4))
        for part in jobs[mode]:
            part()
        g.check()
        y=g.download(dest,count*rows)
        if mode=="main":
            ref=y.copy()
        changed=np.count_nonzero(y.view("u4")!=ref.view("u4"))
        row=dict(case=role,t=count,k=k,n=rows,variant=mode,symbol=sym,blocks_per_cu=fn.blocks_per_cu,
                 changed=int(changed),finite=bool(np.isfinite(y).all()),max_abs=float(np.max(abs(y-ref))),
                 digest=hashlib.sha256(y).hexdigest())
        checks.append(row)
        if changed or not row["finite"]:
            raise ValueError(row)
    repeats=max(1,min(8,2048//count))
    for stage in ("full","matrix"):
        group={name:[pack,*fn] if stage=="full" else fn for name,fn in jobs.items()}
        for v in group.values():
            g.elapsed(v,2)
        for i in range(pairs):
            order=["main",*options]
            for mode in order if i%2==0 else order[::-1]:
                arms=["stream",mode]
                for side in arms if i%2==0 else reversed(arms):
                    times=g.elapsed(group[side],repeats)
                    raw.append(dict(case=role,t=count,stage=stage,variant=mode,pair=i+1,
                                    order="AB" if i%2==0 else "BA",side=side,repeat=repeats,**times))
        if stage=="full":
            print(role,count,[(m,round(median(r["host_us"] for r in raw if r["case"]==role and r["t"]==count
                         and r["stage"]==stage and r["side"]==m),1)) for m in jobs],flush=True)
    g.check()
    g.clear()


stop=threading.Event()
watch=threading.Thread(target=monitor,args=(stop,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
watch.start()
try:
    for role in os.getenv("MATRIX_CASES",",".join(weights)).split(","):
        for count in ts:
            case(role,count)
    plan["ok"]=True
finally:
    stop.set()
    watch.join()
    g.module=mods["core"]
    for name in ("quants","trial"):
        g.call("hipModuleUnload",mods[name])
    g.close()
    if raw:
        write(out/"times.csv",raw)
    if checks:
        write(out/"checks.csv",checks)
    save(out/"plan.json",dict(plan,end=time.time()))

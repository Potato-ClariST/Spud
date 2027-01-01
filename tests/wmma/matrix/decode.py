"""Compare IQ3 native GGUF and alternative temporary activation layouts."""
import ctypes as ct
from pathlib import Path
import os
import sys
import time
import threading
from statistics import median
import numpy as np
import iq_reference

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import metadata
from routed import signatures
from device import Device,N,P
from replay import save,load,sha,monitor
from report import write

root,base=map(Path,sys.argv[1:3])
out=base/sys.argv[3]
count=int(sys.argv[4])
modes=sys.argv[5:]
out.mkdir(parents=True)
images={"A":base/"objects-cliMain/kernels.hsaco","B":base/"lanes/stream.hsaco"}
abi={}
isa=[]
for which,path in images.items():
    notes=path.with_suffix(".notes").read_text()
    code=path.with_suffix(".isa").read_text()
    m=metadata(notes)
    abi[which]=signatures(notes)
    if which=="A" and (base/"cliMain.exe").read_bytes().count(path.read_bytes())!=1:
        raise ValueError("not linked control")
    for key,r in m.items():
        if which=="A" and key not in ("pack_rows","mmvq_iq3xxs","pair_iq3xxs"):
            continue
        lines=code.split("<"+key+">:",1)[1].split("\n\n",1)[0]
        item=dict(kernel=key,wave=r["wavefront_size"],vgpr=r["vgpr_count"],sgpr=r["sgpr_count"],
                  lds=r["group_segment_fixed_size"],private=r["private_segment_fixed_size"],
                  spill=r["vgpr_spill_count"]+r["sgpr_spill_count"],scratch=lines.count("scratch_"),
                  dot4=lines.count("v_dot4"),perm=lines.count("v_perm"),ds=lines.count("ds_load"),
                  loads=lines.count("global_load"),barriers=lines.count("s_barrier"))
        isa.append(item)
        if item["wave"]!=32 or key not in ("pack_rows","matrix_planes") and not item["dot4"]:
            raise ValueError(item)
write(out/"isa.csv",isa)

asset=load(root/"assets.json")["muse"]
tables=iq_reference.check_tables()
model=Path(asset["path"])
if model.stat().st_size!=asset["size"] or model.stat().st_mtime_ns!=asset["modified_ns"]:
    raise ValueError("model changed")
plan=dict(argv=sys.argv,images={k:sha(v) for k,v in images.items()},start=time.time(),layers=[0,17,34,51],
          primary="synchronized host microseconds, rotate four layers, full chain",tensors={})
save(out/"plan.json",plan)
checks,measurements=[],[]
gpu=Device(images["A"])
mods={"A":gpu.module,"B":P()}
gpu.call("hipModuleLoad",ct.byref(mods["B"]),os.fsencode(images["B"]))


def launch(module,sym,blocks,threads,*args):
    expected=[(8,"global_buffer") if isinstance(a,P) else (4,"by_value") for a in args]
    if sym=="mmvq_iq3xxs":
        expected[5]=(8,"by_value")
    if expected!=abi[module][sym]:
        raise ValueError((sym,expected,abi[module][sym]))
    gpu.module=mods[module]
    return gpu.kernel(sym,(blocks,1),threads,*args)


def build(tag,k,n,roles,layer):
    tensors=[]
    for role in roles:
        key=f"blk.{layer}.ffn_{role}.weight"
        enc,dims,offset=asset["tensors"][key]
        if enc!="IQ3_XXS" or dims!=[k,n,1,1]:
            raise ValueError(key)
        data=np.memmap(model,"u1",mode="r",offset=asset["data_start"]+offset,shape=(n,k//256,98))
        import hashlib
        plan["tensors"][key]=hashlib.sha256(data).hexdigest()
        tensors.append(data)
    pair=len(roles)==2
    w=[gpu.upload(t) for t in tensors]
    src=gpu.buf(k*4)
    buf=gpu.buf(k//32*36)
    plane=gpu.buf(k//32*36)
    dst=gpu.buf(n*4)
    pack=launch("A","pack_rows",k//128,128,src,buf,k,k,0,P(),65,0)
    pack_alt=launch("B","matrix_planes",k//128,128,src,plane,k)
    jobs={}
    if pair:
        jobs["main"]=[pack,launch("A","pair_iq3xxs",n,32,*w,buf,dst,k)]
    else:
        jobs["main"]=[pack,launch("A","mmvq_iq3xxs",n//4,128,w[0],buf,dst,k,n,P(),0)]
    for mode in ("prior",*modes):
        alt="plane" in mode
        name=("native" if pair else "spread_single") if mode=="prior" else mode+("_pair" if pair else "_single")
        threads=512 if mode in ("fix16","stash16") else 256 if mode in ("fix8","stash") else 128
        nrow=8 if mode in ("tworow","doubleplane") else threads//32
        op=launch("B","sp_iq3_decode_"+name,n//nrow,threads,w[0],w[1] if pair else P(),
                  plane if alt else buf,dst,k,98)
        jobs[mode]=[pack_alt if alt else pack,op]
    rng=np.random.default_rng(1234+k+layer)
    for i,v in enumerate((np.zeros(k,dtype="f"),np.resize(np.array([127.,-127.,0.,.5,-.5],dtype="f"),k),
                          rng.standard_normal(k,dtype="f")*.25)):
        gpu.call("hipMemcpy",src,P(v.ctypes.data),N(k*4),1)
        pack()
        pack_alt()
        gpu.check()
        raw=gpu.download(buf,(k//32,9),"<u4")
        transpose=gpu.download(plane,(9,k//32),"<u4")
        if not np.array_equal(raw.T,transpose):
            raise ValueError("packed input changed")
        idx=np.linspace(0,n-1,64,dtype=int)
        cpu=iq_reference.oracle(tensors,raw.view("u1"),tables,idx)
        for mode,(_,kernel) in jobs.items():
            gpu.call("hipMemset",dst,255,N(n*4))
            kernel()
            gpu.check()
            result=gpu.download(dst,n)
            if mode=="main":
                ref=result.copy()
            mismatch=np.count_nonzero(ref.view("u4")!=result.view("u4"))
            cpu_diff=np.count_nonzero(result[idx].view("u4")!=cpu.view("u4"))
            row=dict(layer=layer,case=tag,input=i,mode=mode,rows=n,mismatch=int(mismatch),
                     cpu_checked=len(idx),cpu_diff=int(cpu_diff),blocks_per_cu=kernel.blocks_per_cu,
                     finite=bool(np.isfinite(result).all()),guards=256)
            checks.append(row)
            if mismatch or cpu_diff or not row["finite"]:
                raise ValueError(row)
    return jobs


def run(tag,k,n,roles):
    cases=[build(tag,k,n,roles,i) for i in plan["layers"]]
    for cost in ("full","matrix"):
        ops={key:[job for case in cases for job in case[key][int(cost=="matrix"):]] for key in cases[0]}
        for group in ops.values():
            gpu.elapsed(group,3)
        for i in range(count):
            for key in (["main",*modes] if i%2==0 else ["main",*modes][::-1]):
                times={}
                order=("prior",key) if i%2==0 else (key,"prior")
                for arm in order:
                    result=gpu.elapsed(ops[arm],10)
                    times[arm]=result["host_us"]/len(cases)
                    measurements.append(dict(case=tag,mode=key,cost=cost,arm=arm,pair=i+1,
                                        order="AB" if i%2==0 else "BA",repeat=10,layers=len(cases),
                                        host_us=times[arm],event_us=result["event_us"]/len(cases),
                                        implied_GBs=n*k//256*98*len(roles)/times[arm]/1000))
        for mode in ("main",*modes):
            print(tag,cost,mode,*[round(median(t["host_us"] for t in measurements if t["mode"]==mode
                  and t["cost"]==cost and t["case"]==tag and t["arm"]==arm),3) for arm in ("prior",mode)])
    gpu.check()
    gpu.clear()


stop=threading.Event()
sensor=threading.Thread(target=monitor,args=(stop,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
sensor.start()
try:
    run("gate",6656,19968,("gate","up"))
    run("down",19968,6656,("down",))
    plan["ok"]=True
finally:
    stop.set()
    sensor.join()
    gpu.module=mods["A"]
    gpu.call("hipModuleUnload",mods["B"])
    gpu.close()
    if checks:
        write(out/"checks.csv",checks)
    if measurements:
        write(out/"times.csv",measurements)
    save(out/"plan.json",dict(plan,end=time.time()))

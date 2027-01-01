"""L0 native INT8 D4 comparisons against unmodified P3 linked modules.

--dry-run reads real GGUF tensors and ISA without opening a GPU.
The two-projection reference already shares its pack. Timing it twice would
overstate any gain from the paired kernel. HC up receives a real D4 produced
by P3 norm_pack_prompt -> hcxd_next -> hc_code_prompt before timing.
"""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from bench import metadata
from device import Device, I, N, P, U
from pipeline.q5_bench import check_output, emit, orders, raw_table, vector
from replay import load, monitor, sha
from report import write
from routed import signatures
from shared.int8.spec import (ABI, CODE, DENSE, DOWN, LINKED, MIX, NORM, PAIR, REF,
                              ROWS, UP, abi, digest, geometry, index, shape, tensors)


def assembly(module, names, reference=False):
    notes,isa=(module.with_suffix(ext) for ext in (".notes",".isa"))
    text=notes.read_text(encoding="utf8")
    asm=isa.read_text(encoding="utf8")
    fields=metadata(text)
    sig=signatures(text)
    hashes=dict(module=str(module),module_sha256=sha(module),notes_sha256=sha(notes),isa_sha256=sha(isa))
    rows={}
    for name in names:
        marker="<"+name+">:"
        signature="".join("p" if attr=="global_buffer" and size==8 else str(size)
                          for size,attr in sig.get(name,[]))
        if signature!=abi(name) or asm.count(marker)!=1:
            raise ValueError(f"unexpected ABI or symbol {name} {signature}")
        m=fields[name]
        body=asm.split(marker,1)[1].split("\n\n",1)[0]
        k,r=(256,8192) if name in MIX or name==UP else (8192,260) if name==DOWN else (2048,512)
        _,block,dynamic=geometry(name,k,r,768)
        record=dict(hashes,kernel=name,signature=signature,reference=reference,
                    block_x=block[0],block_y=block[1],wave=m["wavefront_size"],
                    vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],
                    static_lds=m["group_segment_fixed_size"],dynamic_lds=dynamic,
                    spills=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                    private=m["private_segment_fixed_size"],scratch=body.count("scratch_"),
                    i8_wmma=body.count("v_wmma_i32_16x16x16_iu8"),fmac=body.count("fmac_f32"),
                    waits=body.count("s_wait_loadcnt"),barriers=body.count("s_barrier_signal"),
                    global_loads=body.count("global_load"))
        if (record["wave"]!=32 or m["max_flat_workgroup_size"]<math.prod(block)
                or record["static_lds"]+dynamic>65536
                or (name not in ABI and not record["i8_wmma"])):
            raise ValueError(f"review code generation {record}")
        record["excluded"]="private memory or spill" if any(record[k] for k in
                                                            ("spills","private","scratch")) else ""
        if reference and record["excluded"]:
            raise ValueError(f"unexpected P3 code generation {record}")
        rows[name]=record
    return rows


def prepare(args):
    assets=index(args.root)
    specs=[shape(k,args.model,args.layer,args.sub) for k in vector(args.cases)]
    tokens=vector(args.tokens,int)
    module=args.module.resolve()
    linked=(args.linked or module.parent/"linked").resolve()
    modules={"trial":module}
    isa={}
    for unit,names in LINKED.items():
        path=linked/(unit+".hsaco")
        if sha(path)!=sha(args.root/"pipeline/p3/linked"/path.name):
            raise ValueError("not the P3 module "+unit)
        modules[unit]=path
        isa.update(assembly(path,names,True))
    groups={}
    for kind,prefix,all_names in (("dense","si8d_",DENSE),("mix","si8u_",MIX),("pair","si8p_",PAIR)):
        if not any(s.group==kind for s in specs):
            continue
        choice=getattr(args,kind)
        names=list(all_names) if choice=="all" else vector(choice,lambda x:prefix+x.removeprefix(prefix))
        if any(k not in all_names for k in names):
            raise ValueError("unknown "+kind+" variant")
        isa.update(assembly(module,names))
        names=[k for k in names if not isa[k]["excluded"]]
        if not names:
            raise ValueError("no eligible "+kind+" variants")
        groups[kind]=names
    runs=[]
    for s in specs:
        asset=assets[s.model]
        data=tensors(asset,s)
        info=dict(case=s.key,model=s.model,layer=s.layer,tensor="|".join(s.names),
                  file=asset["path"],header_sha256=asset["header_sha256"],k=s.k,rows=s.rows,
                  outputs=s.outputs,fmt="Q8_0",activation="D4",seed=args.seed,
                  weight_sha256="|".join(digest(data[name]) for name in s.names),
                  gain_sha256=digest(data[s.gain]) if s.gain else None,
                  down_sha256=digest(data[s.down]) if s.down else None)
        for n in tokens:
            ref,scope=s.reference(n,args.q8_only)
            names=[ref]+groups[s.group]
            address={name:geometry(name,s.k,s.rows,n) for name in names}
            runs.append((s,dict(info,t=n,scope=scope,control=ref,
                               control_sha256=isa[ref]["module_sha256"]),names,address))
    plan=dict(argv=sys.argv,driver_sha256=sha(Path(__file__)),
              spec_sha256=sha(Path(__file__).with_name("spec.py")),rounds=args.rounds,repeat=args.repeat,
              timing="paired median host_us per sequence, 3 subsamples, fixed launches, separate warmup",
              source="independent PCG64 streams, real GGUF weights and original P3 packers",
              cases=[dict(info,geometry=address) for _,info,_,address in runs],
              excluded=[dict(kernel=k,reason=r["excluded"]) for k,r in isa.items() if r["excluded"]])
    return assets,runs,modules,isa,plan


def job(gpu, modules, name, k, rows, n, *args):
    grid,block,lds=geometry(name,k,rows,n)
    if "".join("p" if isinstance(a,P) else "4" for a in args)!=abi(name):
        raise ValueError("wrong launch arguments "+name)
    fn,blocks=P(),I()
    gpu.call("hipModuleGetFunction",ct.byref(fn),modules[name],name.encode())
    gpu.call("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",ct.byref(blocks),fn,math.prod(block),N(lds))
    params=[x if isinstance(x,P) else U(x) for x in args]
    raw=(P*len(params))(*(ct.addressof(x) for x in params))
    def launch():
        if len(params)!=len(raw):
            raise RuntimeError("invalid parameters")
        gpu.call("hipModuleLaunchKernel",fn,*grid,1,*block,1,lds,gpu.stream,raw,P())
    launch.blocks_per_cu=blocks.value
    launch.kernel=name
    return launch


def packed(gpu, ptr, n, k):
    q=gpu.download(ptr,(k//128,n+64,144),np.uint8)
    d=q[:,:n,:16].view("f4")
    if (not np.isfinite(d).all() or (d<0).any() or (q[:,:n,16:]==128).any()
            or not (q[:,n:]==0xa5).all()):
        raise ValueError("invalid D4 group or padding overwritten")
    return q


def sampled_reference(w, q, n):
    # CPU oracle recovers the original signed codes and reproduces 32-code
    # integer groups, FP32 weight multiplication and one native FMA per group.
    tok=np.unique([0,n//2,n-1])
    rows=np.unique([0,7,8,15,16,len(w)//2,len(w)-4,len(w)-3,len(w)-2,len(w)-1])
    g=w.shape[1]
    a=w[rows,:,2:].view("i1").astype("i4")
    b=q[:,tok,16:].transpose(1,0,2).reshape(len(tok),g,32).view("i1").astype("i4")
    da=w[rows,:,:2].view("<f2").reshape(-1,g).astype("f4")
    db=q[:,tok,:16].transpose(1,0,2).reshape(len(tok),g*4).view("<f4")
    scaled=(a[None]*b[:,None]).sum(axis=-1,dtype="i4").astype("f4")*da[None]
    fma=ct.CDLL("ucrtbase" if os.name=="nt" else "libm.so.6").fmaf
    fma.argtypes,fma.restype=[ct.c_float]*3,ct.c_float
    y=np.zeros((len(tok),len(rows)),dtype="f4")
    for t,r in np.ndindex(y.shape):
        value=0.
        for u,v in zip(scaled[t,r],db[t],strict=True):
            value=fma(float(u),float(v),value)
        y[t,r]=value
    return np.ix_(tok,rows),y.view("u4")


def build(gpu,modules,s,info,data,names,args,trace):
    n,k,rows=info["t"],s.k,s.rows
    rng=np.random.Generator(np.random.PCG64([args.seed,s.layer,n,8192 if s.gain else k]))
    x=rng.standard_normal((n,8192 if s.gain else k),dtype=np.float32)
    x[0,:32]=0
    x[0,32:64]=-0.
    x[1,-32:]*=0.0001
    inp=gpu.upload(x)
    weights={name:gpu.upload(a) for name,a in data.items()}
    y=[gpu.buf(4*n*s.outputs) for _ in s.names]
    injected=bool(s.gain and not args.no_inject)
    info.update(input_sha256=digest(x),gpu=gpu.name,injected=injected,checked=n*len(y)*s.outputs,
                guard_bytes_each_side=256)
    ptrs=[]
    if s.gain:
        gain=weights[s.gain]
        scales,qd=gpu.buf(16*n),gpu.buf((n+64)*64*144)
        code=values=P()
        if injected:
            a=rng.standard_normal((n,260),dtype=np.float32)
            b=rng.standard_normal((n,2048),dtype=np.float32)
            code,values=gpu.upload(a),gpu.upload(b)
            info.update(inject_code_sha256=digest(a),inject_values_sha256=digest(b))
        prep=[job(gpu,modules,NORM,8192,260,n,inp,code,values,gain,scales,qd,2048,1,n+64)]
        q=qd
        if s.key=="up":
            hidden=gpu.buf(n*260*4)
            q=gpu.buf((n+64)*2*144)
            prep.append(job(gpu,modules,DOWN,8192,260,n,weights[s.down],qd,hidden,8192,260,n,n+64,P()))
            prep.append(job(gpu,modules,CODE,256,8192,n,hidden,1,q,n+64))
        ptrs.extend([(inp,x.shape),(scales,(n,4))])
    else:
        q=gpu.buf((n+64)*(k//128)*144)
        if s.pack==ROWS:
            prep=[job(gpu,modules,ROWS,k,rows,n,inp,q,k,k,1,P(),n+64,0)]
        elif s.pack==REF:
            prep=[job(gpu,modules,REF,k,rows,n,inp,q,k,k,1,n+64,0,P(),0,n)]
        else:
            raise ValueError("missing producer "+s.pack)
    first=gpu.elapsed(prep)
    gpu.check()
    if s.key=="up":
        packed(gpu,qd,n,8192)
        check_output(gpu.download(hidden,(n,260),np.uint32))
    q_cpu=packed(gpu,q,n,k)
    snapshots=[(p,shape,digest(gpu.download(p,shape))) for p,shape in ptrs]
    info.update(packed_sha256=digest(q_cpu),producers="|".join(j.kernel for j in prep))
    emit(trace,**info,phase="prepare",timing=first)
    jobs={}
    for name in names:
        if s.key=="up":
            jobs[name]=[job(gpu,modules,name,k,rows,n,weights[s.names[0]],q,inp,gain,scales,y[0],n)]
        elif name in PAIR:
            a,b=s.names
            jobs[name]=[job(gpu,modules,name,k,rows,n,weights[a],weights[b],q,*y,k,rows,n,n+64)]
        else:
            jobs[name]=[job(gpu,modules,name,k,rows,n,weights[a],q,d,k,rows,n,n+64,P())
                        for a,d in zip(s.names,y,strict=True)]
    oracle=[] if s.key=="up" else [sampled_reference(data[a],q_cpu,n) for a in s.names]
    info.update(cpu_samples=sum(v.size for _,v in oracle))
    def immutable():
        if digest(packed(gpu,q,n,k))!=info["packed_sha256"]:
            raise ValueError("packed activation changed")
        for p,shape,expected in snapshots:
            if digest(gpu.download(p,shape))!=expected:
                raise ValueError("HC input modified by projection")
        for key,p in weights.items():
            a=data[key]
            if digest(gpu.download(p,a.shape,a.dtype))!=digest(a):
                raise ValueError("weight modified "+key)
    return prep,jobs,y,oracle,immutable


def timed(gpu, seq, repeat):
    warm=gpu.elapsed(seq)
    times=[gpu.elapsed(seq,repeat) for _ in range(3)]
    if not all(0<s["host_us"]<math.inf for s in [warm]+times):
        raise ValueError("invalid timing")
    return dict(warm=warm,repeat=repeat,times=times,host_us=median(s["host_us"] for s in times))


def measure(gpu,modules,isa,s,info,data,names,args,trace):
    prep,jobs,y,oracle,check=build(gpu,modules,s,info,data,names,args,trace)
    n=info["t"]
    ref=None
    def execute(name,stage,**more):
        nonlocal ref
        seq=(prep if stage=="pack_matrix" else [])+jobs[name]
        rec=dict(info,kernel=name,stage=stage,launches=len(seq),
                 module_sha256=isa[name]["module_sha256"],**more)
        try:
            for p in y:
                gpu.call("hipMemset",p,255,N(4*n*s.outputs))
            rec["start_unix"]=time.time()
            timing=gpu.elapsed(seq) if stage=="validation" else timed(gpu,seq,args.repeat)
            rec.update(end_unix=time.time(),timing=timing)
            gpu.check()
            got=[gpu.download(p,(n,s.outputs),np.uint32) for p in y]
            rec["output_sha256"]="|".join(digest(a) for a in got)
            for i,a in enumerate(got):
                if ref is not None:
                    rec["changed"]=int(np.count_nonzero(a!=ref[i]))
                check_output(a,None if ref is None else ref[i])
                if ref is None and oracle:
                    ind,expect=oracle[i]
                    check_output(a[ind],expect)
            if ref is None:
                ref=got
            emit(trace,**rec,guard_ok=True,bitwise=True,status="recorded")
            return timing["host_us"]
        except Exception as exc:
            emit(trace,**rec,status="failed",error=str(exc))
            raise
    for name in names:
        execute(name,"validation",phase="first_use")
    check()
    hashes="|".join(digest(v) for v in ref)
    # The HC normalization can inject residuals in-place. Never replay that
    # mutable producer in a timed block. Both paired matrices share one pack.
    stages=["matrix","pack_matrix"] if args.include_pack and not s.gain else ["matrix"]
    series={stage:{name:[] for name in names} for stage in stages}
    schedules=list(orders(names,args.rounds))
    base=names[0]
    for i,seq in enumerate(schedules):
        for stage in (stages if i%2==0 else stages[::-1]):
            for j,name in enumerate(seq):
                t=execute(name,stage,phase="paired",trial=i+1,position=j+1,
                          order=None if name==base else "AB" if seq.index(base)<j else "BA")
                series[stage][name].append(t)
    check()
    result=[]
    for stage,timings in series.items():
        for name,values in timings.items():
            ratios=[a/b for a,b in zip(timings[base],values,strict=True)]
            deltas=[b-a for a,b in zip(timings[base],values,strict=True)]
            row=dict(info,kernel=name,stage=stage,module_sha256=isa[name]["module_sha256"],
                     grid=json.dumps(geometry(name,s.k,s.rows,n)[0]),blocks_per_cu=jobs[name][0].blocks_per_cu,
                     packs=int(stage=="pack_matrix"),matrix_launches=len(jobs[name]),rounds=len(values),
                     exploratory=len(values)==1,us=median(values),min_us=min(values),max_us=max(values),
                     sd_us=stdev(values) if len(values)>1 else None,trials_us=json.dumps(values),
                     vs_control=median(ratios),vs_control_min=min(ratios),vs_control_max=max(ratios),
                     paired_ratios=json.dumps(ratios),delta_us=median(deltas),paired_delta_us=json.dumps(deltas),
                     guard_ok=True,bitwise=True,changed=0,nonfinite=0,output_sha256=hashes)
            for direction,ab in (("AB",True),("BA",False)):
                group=[v for seq,v in zip(schedules,ratios,strict=True)
                       if (seq.index(base)<seq.index(name))==ab]
                row[direction+"_ratio"]=median(group) if group and name!=base else None
            result.append(row)
    return result


def run(args):
    assets,cases,paths,isa,plan=prepare(args)
    out=args.out.resolve()
    out.mkdir(parents=True)
    (out/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf8")
    write(out/"isa.csv",list(isa.values()))
    print(len(cases),"shapes,",args.rounds,"rounds, excluded",plan["excluded"],flush=True)
    if args.dry_run:
        return
    telemetry=Path(load(args.root/"v35.json")["telemetry"])
    gpu=Device(paths["trial"])
    modules={k:gpu.module for k in isa if not isa[k]["reference"]}
    stop=threading.Event()
    mon=threading.Thread(target=monitor,args=(stop,telemetry,out),daemon=True)
    mon.start()
    extra=[]
    rows=[]
    try:
        for unit,names in LINKED.items():
            h=P()
            gpu.call("hipModuleLoad",ct.byref(h),os.fsencode(paths[unit]))
            extra.append(h)
            modules.update(dict.fromkeys(names,h))
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            last=None
            for s,info,names,_ in cases:
                if last!=s:
                    data=tensors(assets[s.model],s)
                    last=s
                try:
                    result=measure(gpu,modules,isa,s,dict(info),data,names,args,trace)
                    rows.extend(result)
                    print(s.key,info["t"],[(d["kernel"],round(d["vs_control"],4))
                                           for d in result if d["stage"]=="matrix"],flush=True)
                finally:
                    gpu.clear()
    finally:
        stop.set()
        mon.join(5)
        try:
            write(out/"summary.csv",rows)
            if (out/"runs.jsonl").is_file():
                write(out/"raw.csv",list(raw_table(out/"runs.jsonl")))
        finally:
            for handle in extra:
                gpu.call("hipModuleUnload",handle)
            gpu.close()


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--module",type=Path,required=True)
    p.add_argument("--linked",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default="v35-iq3s")
    p.add_argument("--layer",type=int)
    p.add_argument("--sub",choices=("attn","ffn"),default="attn")
    p.add_argument("--cases",default="down,up",help="down,up,beta,nano_down,nano_up,draft_kv,draft_ffn,shared_pair")
    p.add_argument("--tokens",default="768,512,473,667")
    p.add_argument("--dense",default="all")
    p.add_argument("--mix",default="all")
    p.add_argument("--pair",default="all")
    p.add_argument("--seed",type=int,default=194201)
    p.add_argument("--no-inject",action="store_true")
    p.add_argument("--include-pack",action="store_true",help="also time one shared pack outside HC")
    p.add_argument("--q8-only",action="store_true",help="explicit forced D4 isolation when normal path is FP16")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--repeat",type=int,default=12)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--rounds",type=int,default=6)
    group.add_argument("--screen",action="store_const",dest="rounds",const=1)
    a=p.parse_args(argv)
    if a.rounds<1 or (a.rounds>1 and a.rounds%2) or a.repeat<1:
        p.error("choose one or an even number of paired rounds and positive repeats")
    return a


if __name__=="__main__":
    run(arguments())
